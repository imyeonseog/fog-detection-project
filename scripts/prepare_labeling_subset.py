#!/usr/bin/env python3
"""Prepare the Stage 1-2 Option 1 subset for manual labeling & review.

1. Extracts evenly spaced clean (no_fog) + paired hazy frames defined in configs/labeling_manifest.yaml.
2. Records the exact scene & frame_id manifest to docs/labeling_manifest.csv (tracked in Git).
3. Runs open-vocabulary YOLO-World pre-annotation on clean frames to produce draft bounding boxes
   in COCO JSON format (`data/labeling_subset/annotations.json`) ready for CVAT or scripts/label_reviewer.py.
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


def build_preannotator(classes_cfg: list[dict], conf: float = 0.12, device: str = "cuda"):
    """Load YOLO-World model and map text prompts -> canonical class_id."""
    from ultralytics import YOLOWorld
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    prompt_list: list[str] = []
    prompt_to_cid: dict[int, int] = {}
    for cls in classes_cfg:
        cid = int(cls["id"])
        for p in cls.get("prompts", [cls["name"]]):
            prompt_to_cid[len(prompt_list)] = cid
            prompt_list.append(p)

    model = YOLOWorld("yolov8s-worldv2.pt")
    model.set_classes(prompt_list)
    return model, prompt_to_cid, conf, device


def nms_boxes(boxes: list[dict], iou_thresh: float = 0.45) -> list[dict]:
    """Simple class-wise NMS on list of {category_id, bbox:[x,y,w,h], score}."""
    if not boxes:
        return []
    kept = []
    for cid in sorted({b["category_id"] for b in boxes}):
        sub = sorted([b for b in boxes if b["category_id"] == cid], key=lambda d: d["score"], reverse=True)
        while sub:
            best = sub.pop(0)
            kept.append(best)
            bx1, by1, bw, bh = best["bbox"]
            bx2, by2 = bx1 + bw, by1 + bh
            rem = []
            for other in sub:
                ox1, oy1, ow, oh = other["bbox"]
                ox2, oy2 = ox1 + ow, oy1 + oh
                ix1, iy1 = max(bx1, ox1), max(by1, oy1)
                ix2, iy2 = min(bx2, ox2), min(by2, oy2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = bw * bh + ow * oh - inter + 1e-6
                if inter / union < iou_thresh:
                    rem.append(other)
            sub = rem
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract subset frames and generate pre-annotation drafts.")
    parser.add_argument("--config", type=Path, default=Path("configs/labeling_manifest.yaml"))
    parser.add_argument("--conf", type=float, default=0.12, help="Pre-annotation confidence threshold.")
    parser.add_argument("--no-preannotate", action="store_true", help="Skip YOLO-World and create empty draft.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    dataset_root = Path(cfg["dataset_root"])
    no_fog_root = Path(cfg["no_fog_root"])
    out_dir = Path(cfg["output_dir"])
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    classes_cfg = cfg["classes"]
    categories = [{"id": int(c["id"]), "name": c["name"], "korean": c.get("korean", c["name"]), "color": c.get("color", "#22c55e")} for c in classes_cfg]

    pre_model = None
    prompt_to_cid: dict[int, int] = {}
    if not args.no_preannotate:
        print("Loading YOLO-World pre-annotator...")
        pre_model, prompt_to_cid, pre_conf, pre_dev = build_preannotator(classes_cfg, conf=args.conf, device=args.device)

    manifest_rows = []
    coco_images = []
    coco_annotations = []
    img_id = 1
    ann_id = 1

    for split_name in ("train", "test"):
        for entry in cfg["subsets"][split_name]:
            scene = entry["scene"]
            no_fog_dir = entry["no_fog_dir"]
            n_frames = int(entry["num_frames"])
            target_cids = set(int(c) for c in entry.get("target_classes", [0, 1, 2]))

            scene_dir = dataset_root / scene
            video_path = no_fog_root / no_fog_dir / "original_rgb_no_fog.mp4"
            ds = SceneDataset(scene_dir)
            total = len(ds)
            # Evenly spaced indices across the scene (skip first/last 5 frames for stability)
            start_i = min(5, total - 1)
            end_i = max(start_i, total - 6)
            pick_indices = np.linspace(start_i, end_i, min(n_frames, total), dtype=int).tolist()
            pick_indices = sorted(set(pick_indices))

            records = [ds.records[i] for i in pick_indices]
            vid_indices_0 = [r.frame_idx - 1 for r in records]
            clean_map = extract_video_frames(video_path, vid_indices_0)

            for rec in tqdm(records, desc=f"Prepare[{split_name}] {scene}"):
                clean_bgr = clean_map.get(rec.frame_idx - 1)
                if clean_bgr is None:
                    continue
                fname = f"{split_name}_{scene}_{rec.frame_id}.jpg"
                out_img_p = img_dir / fname
                cv2.imwrite(str(out_img_p), clean_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                h, w = clean_bgr.shape[:2]

                coco_images.append(
                    {
                        "id": img_id,
                        "file_name": fname,
                        "width": w,
                        "height": h,
                        "split": split_name,
                        "scene": scene,
                        "frame_id": rec.frame_id,
                        "frame_idx": rec.frame_idx,
                        "hazy_path": str(rec.rgb_path),
                        "reviewed": False,
                    }
                )
                manifest_rows.append(
                    {
                        "image_id": img_id,
                        "split": split_name,
                        "scene": scene,
                        "frame_id": rec.frame_id,
                        "file_name": fname,
                        "target_classes": ",".join(str(c) for c in sorted(target_cids)),
                    }
                )

                if pre_model is not None:
                    res = pre_model.predict(clean_bgr, conf=pre_conf, device=pre_dev, verbose=False)[0]
                    raw_boxes = []
                    if res.boxes is not None:
                        for box in res.boxes:
                            cid = prompt_to_cid[int(box.cls)]
                            if cid not in target_cids:
                                continue
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            bw, bh = x2 - x1, y2 - y1
                            if bw < 12 or bh < 12:
                                continue
                            raw_boxes.append(
                                {
                                    "category_id": cid,
                                    "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)],
                                    "score": float(box.conf),
                                }
                            )
                    for b in nms_boxes(raw_boxes, iou_thresh=0.45):
                        bw, bh = b["bbox"][2], b["bbox"][3]
                        coco_annotations.append(
                            {
                                "id": ann_id,
                                "image_id": img_id,
                                "category_id": b["category_id"],
                                "bbox": b["bbox"],
                                "area": round(bw * bh, 1),
                                "iscrowd": 0,
                                "source": "yolo_world_draft",
                            }
                        )
                        ann_id += 1

                img_id += 1

    coco_payload = {
        "info": {
            "description": "FogDet Stage 1-2 Option 1 subset labeling dataset (meat, icebox, person)",
            "status": "draft_pending_human_review",
        },
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": categories,
    }
    ann_path = out_dir / "annotations.json"
    ann_path.write_text(json.dumps(coco_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save manifest CSV both in data/ and docs/ (Git tracked record of labeled frames)
    for csv_p in (out_dir / "manifest.csv", Path("docs/labeling_manifest.csv")):
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        with csv_p.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image_id", "split", "scene", "frame_id", "file_name", "target_classes"])
            writer.writeheader()
            writer.writerows(manifest_rows)

    print(f"Prepared {len(coco_images)} images and {len(coco_annotations)} draft boxes -> {ann_path}")
    print("Manifest recorded -> docs/labeling_manifest.csv")
    print("Next step: run `.venv/bin/python scripts/label_reviewer.py` to review & export final GT.")


if __name__ == "__main__":
    main()
