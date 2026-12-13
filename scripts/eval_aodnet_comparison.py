#!/usr/bin/env python3
"""Head-to-head 3-repeat (seeds 42, 43, 44) evaluation of AOD-Net vs ResidualDehazeNet
on identical Track A (scene_10 COCO + ByteTrack) and Track B (scene_03+06 v1 & v2_orig).
Saves results/aodnet_vs_resdehaze.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from fogdet.dataset import SceneDataset, extract_video_frames
from fogdet.defog import LearnedDefog
from fogdet.detector import YoloDetector, detections_to_coco_records
from fogdet.evaluate import compute_psnr_ssim, evaluate_mot_metrics
from fogdet.tracker import ByteTracker, save_mot_tracks
from fogdet.utils import set_seed

ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = Path("/home/lys/Desktop/robotvision&ai_perception_dataset")
NO_FOG_ROOT = Path("/home/lys/Desktop/robotvision&ai_perception_original_rgb_no_fog")


def eval_coco_subset(gt_path: Path, dets: list[dict], cat_ids: list[int]) -> tuple[float, float]:
    coco_gt = COCO(str(gt_path))
    if not dets:
        return 0.0, 0.0
    coco_dt = coco_gt.loadRes(dets)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.catIds = cat_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return round(float(ev.stats[1]) * 100, 2), round(float(ev.stats[0]) * 100, 2)


def main() -> None:
    ckpt = ROOT / "runs" / "train_aodnet_local" / "ckpt_best.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"AOD-Net checkpoint not found: {ckpt}")

    train_aod = json.loads((ROOT / "runs" / "train_aodnet_local" / "train_summary.json").read_text())
    train_res = json.loads((ROOT / "results" / "train_learned_summary.json").read_text())

    defog = LearnedDefog(checkpoint=str(ckpt), device="cuda", arch="aodnet")

    # -------------------------------------------------------------------------
    # 1. Track A: scene_10 (215 frames, stride=4) — 3 repeats (seeds 42, 43, 44)
    # -------------------------------------------------------------------------
    ds_a = SceneDataset(DATASET_ROOT / "scene_10")
    recs_a = ds_a.records[::4]
    clean_a = extract_video_frames(NO_FOG_ROOT / "S07_warehouse_entry_30s" / "original_rgb_no_fog.mp4", [r.frame_idx - 1 for r in recs_a])
    gt_a_path = ROOT / "runs" / "benchmark" / "ref_gt" / "ref_gt_coco.json"
    gt_a = json.loads(gt_a_path.read_text())
    gt_id_by_fname = {im["file_name"]: im["id"] for im in gt_a["images"]}

    det_a = YoloDetector(weights="yolov8n.pt", conf=0.25, classes=[0, 56, 63], device="cuda")

    a_repeats = []
    psnrs_a, ssims_a, lumas_a = [], [], []
    last_dets_a = []
    pred_mot_rows: list[tuple[int, int, float, float, float, float, float]] = []
    tracker = ByteTracker()

    for r_idx, seed in enumerate((42, 43, 44)):
        set_seed(seed)
        recs_coco = []
        t0 = time.perf_counter()
        defog_ms_list = []
        for frame_pos, rec in enumerate(recs_a, start=1):
            img = cv2.imread(str(rec.rgb_path))
            td0 = time.perf_counter()
            out = defog(img)
            defog_ms_list.append((time.perf_counter() - td0) * 1000.0)

            iid = gt_id_by_fname.get(f"{rec.frame_id}.png")
            if iid is None:
                continue
            if r_idx == 0:
                cl = clean_a.get(rec.frame_idx - 1)
                if cl is not None:
                    qm = compute_psnr_ssim(out, cl)
                    psnrs_a.append(qm["psnr"])
                    ssims_a.append(qm["ssim"])
                lumas_a.append(float(cv2.cvtColor(out, cv2.COLOR_BGR2LAB)[:, :, 0].mean()))

            boxes = det_a(out)
            recs_coco.extend(detections_to_coco_records(iid, boxes))

            if r_idx == 0:
                pboxes = [b for b in boxes if int(b[5]) == 0]
                tracks = tracker.update(pboxes)
                for tr in tracks:
                    pred_mot_rows.append((iid, tr.track_id, tr.x, tr.y, tr.w, tr.h, tr.score))

        total_s = time.perf_counter() - t0
        fps = len(recs_a) / max(total_s, 1e-6)
        m50, m50_95 = eval_coco_subset(gt_a_path, recs_coco, [0, 56, 63])
        p50, _ = eval_coco_subset(gt_a_path, recs_coco, [0])
        a_repeats.append({
            "seed": seed,
            "mAP@50": m50,
            "mAP@50-95": m50_95,
            "person@50": p50,
            "num_detections": len(recs_coco),
            "defog_ms": round(float(np.mean(defog_ms_list)), 2),
            "fps": round(fps, 1),
        })
        last_dets_a = recs_coco

    pred_mot_path = ROOT / "runs" / "train_aodnet_local" / "aodnet_bytetrack.txt"
    pred_mot_path.write_text(
        "\n".join(f"{fr},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{sc:.4f},-1,-1,-1" for fr, tid, x, y, w, h, sc in pred_mot_rows) + "\n",
        encoding="utf-8",
    )
    gt_mot_path = ROOT / "runs" / "benchmark" / "tracking" / "gt_person.txt"
    mot_a = evaluate_mot_metrics(gt_mot_path, pred_mot_path) if gt_mot_path.is_file() else {}

    # -------------------------------------------------------------------------
    # 2. Track B: scene_03 + scene_06 (100-frame held-out Test) — v1 & v2_orig
    # -------------------------------------------------------------------------
    gt_b_path = ROOT / "data" / "labels" / "manual_gt_test_coco.json"
    gt_b = json.loads(gt_b_path.read_text())
    subset_dir = ROOT / "data" / "labeling_subset"

    # Preload heavy fog + clear test images
    b_imgs_heavy, b_imgs_clear = {}, {}
    for im in gt_b["images"]:
        sc, fid = im["scene"], im["frame_id"]
        hp = DATASET_ROOT / sc / "rgb" / f"{fid}.png"
        cp = subset_dir / "images" / im["file_name"]
        if hp.is_file():
            b_imgs_heavy[im["id"]] = cv2.imread(str(hp))
        if cp.is_file():
            b_imgs_clear[im["id"]] = cv2.imread(str(cp))

    # Defog once for PSNR/SSIM & Luma
    psnrs_b, ssims_b, lumas_b = [], [], []
    defogged_b = {}
    t_b0 = time.perf_counter()
    for iid, img in b_imgs_heavy.items():
        out = defog(img)
        defogged_b[iid] = out
        if iid in b_imgs_clear:
            qm = compute_psnr_ssim(out, b_imgs_clear[iid])
            psnrs_b.append(qm["psnr"])
            ssims_b.append(qm["ssim"])
        lumas_b.append(float(cv2.cvtColor(out, cv2.COLOR_BGR2LAB)[:, :, 0].mean()))
    defog_b_s = time.perf_counter() - t_b0

    track_b_res = {}
    for tag, wpath in [
        ("v1_120", ROOT / "runs/detect/runs/benchmark_warehouse_manual/yolo_train/warehouse_v1/weights/best.pt"),
        ("v2_orig_302", ROOT / "runs/detect/runs/benchmark_warehouse_v2_orig/yolo_train/warehouse_v2_orig/weights/best.pt"),
    ]:
        det_b = YoloDetector(weights=str(wpath), conf=0.25, device="cuda")
        b_reps = []
        for seed in (42, 43, 44):
            set_seed(seed)
            t0 = time.perf_counter()
            recs = []
            for iid, out in defogged_b.items():
                boxes = det_b(out)
                recs.extend(detections_to_coco_records(iid, boxes))
            det_s = time.perf_counter() - t0
            fps_b = len(defogged_b) / max(defog_b_s + det_s, 1e-6)
            m50, m50_95 = eval_coco_subset(gt_b_path, recs, [0, 1])
            meat50, _ = eval_coco_subset(gt_b_path, recs, [0])
            ice50, _ = eval_coco_subset(gt_b_path, recs, [1])
            b_reps.append({
                "seed": seed,
                "mAP@50": m50,
                "mAP@50-95": m50_95,
                "meat@50": meat50,
                "icebox@50": ice50,
                "fps": round(fps_b, 1),
            })
        track_b_res[tag] = {
            "mAP@50_mean": round(float(np.mean([r["mAP@50"] for r in b_reps])), 2),
            "mAP@50_std": round(float(np.std([r["mAP@50"] for r in b_reps])), 2),
            "mAP@50-95_mean": round(float(np.mean([r["mAP@50-95"] for r in b_reps])), 2),
            "meat@50": b_reps[0]["meat@50"],
            "icebox@50": b_reps[0]["icebox@50"],
            "fps_mean": round(float(np.mean([r["fps"] for r in b_reps])), 1),
            "repeats": b_reps,
        }

    # Build clean comparison payload
    payload = {
        "training": {
            "aodnet": {
                "params": int(sum(p.numel() for p in defog.model.parameters())),
                "best_val_psnr": round(float(train_aod["best_val_psnr"]), 2),
                "epochs": train_aod.get("epochs_completed", 20),
            },
            "resdehaze": {
                "params": 85000,
                "best_val_psnr": round(float(train_res["best_val_psnr"]), 2),
                "epochs": train_res.get("epochs_completed", 20),
            },
        },
        "aodnet_track_a_heavy": {
            "mAP@50_mean": round(float(np.mean([r["mAP@50"] for r in a_repeats])), 2),
            "mAP@50_std": round(float(np.std([r["mAP@50"] for r in a_repeats])), 2),
            "mAP@50-95_mean": round(float(np.mean([r["mAP@50-95"] for r in a_repeats])), 2),
            "person@50": a_repeats[0]["person@50"],
            "psnr": round(float(np.mean(psnrs_a)), 2),
            "ssim": round(float(np.mean(ssims_a)), 4),
            "mean_luma": round(float(np.mean(lumas_a)), 1),
            "fps_mean": round(float(np.mean([r["fps"] for r in a_repeats])), 1),
            "fps_std": round(float(np.std([r["fps"] for r in a_repeats])), 1),
            "bytetrack_mot": mot_a,
            "repeats": a_repeats,
        },
        "aodnet_track_b_heavy": {
            "psnr": round(float(np.mean(psnrs_b)), 2),
            "ssim": round(float(np.mean(ssims_b)), 4),
            "mean_luma": round(float(np.mean(lumas_b)), 1),
            **track_b_res,
        },
    }

    out_p = ROOT / "results" / "aodnet_vs_resdehaze.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== AOD-Net vs ResidualDehazeNet SUMMARY ===")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
