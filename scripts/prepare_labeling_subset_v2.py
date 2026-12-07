#!/usr/bin/env python3
"""Labeling expansion v2 (Direction 1): extra frames from TRAIN scenes only.

- Samples additional clear (no_fog) frames from scene_01/02/04/05 (train scenes listed in
  configs/labeling_manifest.yaml). Test scenes (scene_03, scene_06, scene_10) are NEVER touched.
- Excludes frame_ids already in docs/labeling_manifest.csv and keeps a minimum frame gap to
  them (and between new picks) to avoid near-duplicates.
- Pre-labels with the current fine-tuned meat/icebox YOLOv8n on the time-aligned clear frame
  (high conf), restricted to the scene's target classes.
- Writes data/labeling_subset_v2/{images,annotations.json,manifest.csv} + docs/labeling_manifest_v2.csv
  in the same format as v1, so `scripts/label_reviewer.py --subset-dir data/labeling_subset_v2` works.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from fogdet.dataset import SceneDataset, extract_video_frames
from fogdet.utils import load_yaml

TEST_SCENES = {"scene_03", "scene_06", "scene_10"}
DEFAULT_WEIGHTS = Path("runs/detect/runs/benchmark_warehouse_manual/yolo_train/warehouse_v1/weights/best.pt")


def pick_new_indices(total: int, frame_idx_of: list[int], labeled_idx: set[int], n: int, gap: int) -> list[int]:
    """Return up to n dataset indices, evenly spread, >= gap frames from labeled and from each other."""
    start_i, end_i = min(5, total - 1), max(0, total - 6)
    cands = [i for i in range(start_i, end_i + 1) if all(abs(frame_idx_of[i] - l) >= gap for l in labeled_idx)]
    if not cands:
        return []
    picks: list[int] = []
    for pos in np.linspace(0, len(cands) - 1, min(n * 3, len(cands))):
        i = cands[int(round(pos))]
        if all(abs(frame_idx_of[i] - frame_idx_of[p]) >= gap for p in picks):
            picks.append(i)
    # thin evenly to n
    if len(picks) > n:
        picks = [picks[int(round(k))] for k in np.linspace(0, len(picks) - 1, n)]
    return sorted(set(picks))


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare v2 extra train-scene frames with fine-tuned pre-labels.")
    ap.add_argument("--config", type=Path, default=Path("configs/labeling_manifest.yaml"))
    ap.add_argument("--v1-manifest", type=Path, default=Path("docs/labeling_manifest.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/labeling_subset_v2"))
    ap.add_argument("--manifest-out", type=Path, default=Path("docs/labeling_manifest_v2.csv"))
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--per-scene", type=int, default=50, help="New frames per train scene (4 scenes -> ~200).")
    ap.add_argument("--gap", type=int, default=6, help="Min frame-index distance to labeled/new frames.")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="Overwrite existing v2 annotations.json")
    args = ap.parse_args()

    ann_path = args.out_dir / "annotations.json"
    if ann_path.is_file() and not args.force:
        raise SystemExit(f"{ann_path} exists (may contain human review). Use --force to regenerate.")

    cfg = load_yaml(args.config)
    dataset_root, no_fog_root = Path(cfg["dataset_root"]), Path(cfg["no_fog_root"])
    v1 = json.loads(Path("data/labeling_subset/annotations.json").read_text(encoding="utf-8"))
    categories = v1["categories"]

    labeled: dict[str, set[int]] = {}
    with args.v1_manifest.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labeled.setdefault(row["scene"], set()).add(int(row["frame_id"]))

    import torch
    from ultralytics import YOLO

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    model = YOLO(str(args.weights))

    img_dir = args.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    images, anns, rows = [], [], []
    img_id, ann_id = 1, 1
    for entry in cfg["subsets"]["train"]:
        scene = entry["scene"]
        assert scene not in TEST_SCENES, f"Refusing to touch test scene {scene}"
        target = set(int(c) for c in entry.get("target_classes", [0, 1]))
        ds = SceneDataset(dataset_root / scene)
        fidx = [r.frame_idx for r in ds.records]
        lab = {int(x) for x in labeled.get(scene, set())}
        # frame_id in manifest is zero-padded frame index; map via records for safety
        lab_idx = {r.frame_idx for r in ds.records if int(r.frame_id) in lab}
        picks = pick_new_indices(len(ds), fidx, lab_idx, args.per_scene, args.gap)
        recs = [ds.records[i] for i in picks]
        clean_map = extract_video_frames(no_fog_root / entry["no_fog_dir"] / "original_rgb_no_fog.mp4", [r.frame_idx - 1 for r in recs])
        for rec in tqdm(recs, desc=f"v2 {scene}"):
            img = clean_map.get(rec.frame_idx - 1)
            if img is None or int(rec.frame_id) in lab:
                continue
            fname = f"train_v2_{scene}_{rec.frame_id}.jpg"
            cv2.imwrite(str(img_dir / fname), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            h, w = img.shape[:2]
            images.append({"id": img_id, "file_name": fname, "width": w, "height": h, "split": "train", "scene": scene,
                           "frame_id": rec.frame_id, "frame_idx": rec.frame_idx, "hazy_path": str(rec.rgb_path),
                           "source": "train_scene_v2", "reviewed": False})
            rows.append({"image_id": img_id, "split": "train", "scene": scene, "frame_id": rec.frame_id,
                         "file_name": fname, "target_classes": ",".join(map(str, sorted(target)))})
            res = model.predict(img, conf=args.conf, device=device, verbose=False, imgsz=640)[0]
            for b in res.boxes or []:
                cid = int(b.cls)
                if cid not in target:
                    continue
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                bw, bh = x2 - x1, y2 - y1
                if bw < 8 or bh < 8:
                    continue
                anns.append({"id": ann_id, "image_id": img_id, "category_id": cid,
                             "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)],
                             "area": round(bw * bh, 1), "iscrowd": 0, "score": round(float(b.conf), 3),
                             "source": "finetuned_v1_draft"})
                ann_id += 1
            img_id += 1

    ann_path.write_text(json.dumps({"info": {"description": "FogDet labeling v2: extra TRAIN-scene frames",
                                             "status": "draft_pending_human_review", "prelabel_weights": str(args.weights),
                                             "prelabel_conf": args.conf},
                                    "images": images, "annotations": anns, "categories": categories},
                                   indent=2, ensure_ascii=False), encoding="utf-8")
    for p in (args.out_dir / "manifest.csv", args.manifest_out):
        with p.open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["image_id", "split", "scene", "frame_id", "file_name", "target_classes"])
            wr.writeheader()
            wr.writerows(rows)
    print(f"Prepared {len(images)} images, {len(anns)} draft boxes -> {ann_path}")


if __name__ == "__main__":
    main()
