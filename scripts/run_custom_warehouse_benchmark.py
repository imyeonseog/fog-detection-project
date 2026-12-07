#!/usr/bin/env python3
"""Train custom YOLOv8n on manually reviewed warehouse GT (Train scenes only)
and evaluate all 4 defog conditions (identity, clahe, dcp, learned) x 3 repeats
on completely held-out Test scenes (scene_03 meat moving, scene_06 icebox moving, scene_10 person).

Prerequisites:
1. Run `python scripts/prepare_labeling_subset.py`
2. Review labels with `python scripts/label_reviewer.py` and click "Export COCO + YOLO"
3. Run this script:
   `.venv/bin/python scripts/run_custom_warehouse_benchmark.py`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from fogdet.defog import build_defog
from fogdet.detector import YoloDetector, detections_to_coco_records, draw_detections, save_coco_detections
from fogdet.evaluate import compute_psnr_ssim, evaluate_coco_map
from fogdet.utils import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolo-yaml", type=Path, default=Path("data/yolo_warehouse/dataset.yaml"))
    parser.add_argument("--test-coco", type=Path, default=Path("data/labels/manual_gt_test_coco.json"))
    parser.add_argument("--subset-dir", type=Path, default=Path("data/labeling_subset"))
    parser.add_argument("--dataset-root", type=Path, default=Path("/home/lys/Desktop/robotvision&ai_perception_dataset"))
    parser.add_argument("--learned-ckpt", type=Path, default=Path("runs/train_learned_local/ckpt_best.pt"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--weights", type=Path, default=None, help="Skip training if custom weights already exist.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmark_warehouse_manual"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset", choices=["v1", "v2"], default="v1",
                        help="v2 = train on data/yolo_warehouse_v2 (v1 train + v2 frames + web); same held-out test.")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--train-only", action="store_true", help="Train and stop (smoke test).")
    args = parser.parse_args()
    if args.dataset == "v2":
        if args.yolo_yaml == Path("data/yolo_warehouse/dataset.yaml"):
            args.yolo_yaml = Path("data/yolo_warehouse_v2/dataset.yaml")
        if args.out_dir == Path("runs/benchmark_warehouse_manual"):
            args.out_dir = Path("runs/benchmark_warehouse_v2")
    run_name = args.run_name or f"warehouse_{args.dataset}"

    if not args.test_coco.is_file() or not args.yolo_yaml.is_file():
        raise FileNotFoundError(
            "Manual GT files not found. Run scripts/label_reviewer.py and click 'Export COCO + YOLO' first."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train custom YOLOv8n ONCE on Train scenes only (fixed weights across all 4 defog conditions!)
    if args.weights and args.weights.is_file():
        best_weights = args.weights
        print(f"[1/3] Using existing custom weights: {best_weights}")
    else:
        print(f"[1/3] Training custom YOLOv8n on Train scenes ({args.yolo_yaml}, epochs={args.epochs})...")
        model = YOLO("yolov8n.pt")
        train_res = model.train(
            data=str(args.yolo_yaml),
            epochs=args.epochs,
            imgsz=640,
            batch=16,
            seed=42,
            device=0 if args.device == "cuda" else "cpu",
            project=str(args.out_dir / "yolo_train"),
            name=run_name,
            exist_ok=True,
            verbose=True,
        )
        best_weights = Path(train_res.save_dir) / "weights" / "best.pt"
        print(f"Trained custom weights: {best_weights}")
        if args.train_only:
            return

    # 2. Load held-out Test images (both Heavy Fog from dataset_root and Clear from labeling_subset)
    gt_data = json.loads(args.test_coco.read_text(encoding="utf-8"))
    cat_ids = [int(c["id"]) for c in gt_data["categories"]]
    cat_names = {int(c["id"]): c["name"] for c in gt_data["categories"]}

    hazy_frames: dict[int, np.ndarray] = {}
    clear_frames: dict[int, np.ndarray] = {}
    img_ids: list[int] = []
    for im in gt_data["images"]:
        iid = int(im["id"])
        scene = im["scene"]
        fid = im["frame_id"]
        hp = args.dataset_root / scene / "rgb" / f"{fid}.png"
        cp = args.subset_dir / "images" / im["file_name"]
        h_img = cv2.imread(str(hp), cv2.IMREAD_COLOR)
        c_img = cv2.imread(str(cp), cv2.IMREAD_COLOR)
        if h_img is not None and c_img is not None:
            hazy_frames[iid] = h_img
            clear_frames[iid] = c_img
            img_ids.append(iid)

    print(f"[2/3] Loaded {len(img_ids)} held-out Test frames with manual GT (classes={cat_names})")

    conditions = {
        "identity": {},
        "clahe": {"clip": 2.0, "grid": 8},
        "dcp": {"patch": 15, "omega": 0.95, "t0": 0.1, "use_guided_filter": True},
        "learned": {"checkpoint": str(args.learned_ckpt), "device": args.device},
    }

    detector = YoloDetector(weights=str(best_weights), conf=args.conf, device=args.device, classes=cat_ids, imgsz=640)
    results = {"heavy": {}, "clear": {}, "weights": str(best_weights), "conf": args.conf, "num_test_frames": len(img_ids)}

    # 3. Evaluate 4 conditions x 3 repeats on Heavy Fog and Clear inputs
    for domain_name, frames_map in [("heavy", hazy_frames), ("clear", clear_frames)]:
        for cond_name, kwargs in conditions.items():
            defog = build_defog(cond_name, **kwargs)
            _ = detector(defog(frames_map[img_ids[0]]))  # warmup

            rep_m50, rep_m5095, rep_fps = [], [], []
            psnrs, ssims = [], []
            for r_idx, seed in enumerate((42, 43, 44)):
                set_seed(seed)
                records = []
                t_list = []
                for iid in img_ids:
                    t0 = time.perf_counter()
                    restored = defog(frames_map[iid])
                    dets = detector(restored)
                    t_list.append((time.perf_counter() - t0) * 1000.0)
                    records.extend(detections_to_coco_records(iid, dets))
                    if r_idx == 0 and domain_name == "heavy":
                        m = compute_psnr_ssim(restored, clear_frames[iid])
                        psnrs.append(m["psnr"])
                        ssims.append(m["ssim"])

                det_p = args.out_dir / domain_name / cond_name / f"detections_seed{seed}.json"
                save_coco_detections(records, det_p)
                if r_idx == 0:
                    save_coco_detections(records, args.out_dir / domain_name / cond_name / "detections.json")
                ev = evaluate_coco_map(args.test_coco, det_p, cat_ids=cat_ids, img_ids=img_ids)
                rep_m50.append(ev["mAP@50"] * 100.0)
                rep_m5095.append(ev["mAP@50-95"] * 100.0)
                rep_fps.append(1000.0 / float(np.mean(t_list)))

            results[domain_name][cond_name] = {
                "mAP@50_mean": round(float(np.mean(rep_m50)), 2),
                "mAP@50_std": round(float(np.std(rep_m50)), 2),
                "mAP@50-95_mean": round(float(np.mean(rep_m5095)), 2),
                "mAP@50-95_std": round(float(np.std(rep_m5095)), 2),
                "psnr": round(float(np.mean(psnrs)), 2) if psnrs else None,
                "ssim": round(float(np.mean(ssims)), 4) if ssims else None,
                "fps_mean": round(float(np.mean(rep_fps)), 1),
            }

    out_json = args.out_dir / "warehouse_benchmark_summary.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[3/3] Done! Saved -> {out_json}")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
