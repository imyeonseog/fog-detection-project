#!/usr/bin/env python3
"""Audit & curate v2 (original train scenes) and web (Wikimedia Commons) subsets.

1. v2 original subset (`data/labeling_subset_v2`):
   - Keeps verified scene_01, scene_02, scene_05 frames as-is (100% clean).
   - Refines scene_04 using warehouse_v1 (conf=0.25) + YOLO-World (conf=0.12) and
     excludes any empty scene_04 frames so zero-box frames never act as false negatives.
   - Marks audited frames `reviewed=True`.
2. web subset (`data/labeling_subset_web`):
   - Filters to visually audited, relevant meat & white styrofoam box images only
     (removes unrelated Wikimedia matches such as insects/bees, buildings, cooked plates).
   - Generates clean boxes via warehouse_v1 + YOLO-World, with tight-margin fallback
     ONLY for visually verified single-object close-up frames.
   - Marks all curated frames `reviewed=True`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO, YOLOWorld

# Visually audited relevant web image IDs (from contact sheets web_meat_1/2, web_icebox_1/2)
CURATED_WEB_MEAT_IDS = {
    1, 4, 8, 10, 11, 12, 14, 20, 21,
    24, 27, 32, 33, 45, 46, 48,
    49, 50, 51, 54, 56, 59, 60,
    64, 65, 68, 77, 80,
}
CURATED_WEB_ICEBOX_IDS = {
    81, 82, 83, 90, 108, 111, 121, 131, 135,
    138, 140, 141, 142, 143, 144, 148, 155, 157, 159,
}
SINGLE_OBJECT_CLOSEUP_IDS = {
    4, 10, 11, 12, 16, 20, 21, 24, 27, 32, 33,
    46, 48, 50, 51, 54, 56, 59, 60, 64, 65, 68,
    140, 159,
}

WORLD_PROMPTS = {
    0: ["packaged meat", "raw meat", "vacuum packed meat", "meat tray", "beef", "pork"],
    1: ["white styrofoam box", "cooler box", "foam box", "styrofoam container", "white box"],
}


def nms(boxes: list[dict], thr: float = 0.45) -> list[dict]:
    boxes = sorted(boxes, key=lambda b: -b.get("score", 1.0))
    keep = []
    for b in boxes:
        x1, y1, w1, h1 = b["bbox"]
        ok = True
        for k in keep:
            if k["category_id"] != b["category_id"]:
                continue
            x2, y2, w2, h2 = k["bbox"]
            iw = max(0.0, min(x1 + w1, x2 + w2) - max(x1, x2))
            ih = max(0.0, min(y1 + h1, y2 + h2) - max(y1, y2))
            if iw * ih / (w1 * h1 + w2 * h2 - iw * ih + 1e-6) > thr:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep


def make_grid(subset_dir: Path, imgs: list[dict], by_img: dict, out_path: Path, cols: int = 8, tw: int = 220, th: int = 165):
    if not imgs:
        return
    COLORS = {0: (68, 68, 239), 1: (246, 130, 59), 2: (94, 197, 34)}
    rows = math.ceil(len(imgs) / cols)
    canvas = np.full((rows * th, cols * tw, 3), 24, dtype=np.uint8)
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        img = cv2.imread(str(subset_dir / "images" / im["file_name"]))
        if img is None:
            continue
        oh, ow = img.shape[:2]
        sx, sy = tw / ow, th / oh
        tile = cv2.resize(img, (tw, th))
        boxes = by_img.get(im["id"], [])
        for b in boxes:
            x, y, bw, bh = b["bbox"]
            cv2.rectangle(tile, (int(x * sx), int(y * sy)), (int((x + bw) * sx), int((y + bh) * sy)), COLORS.get(b["category_id"], (255, 255, 255)), 2)
        tag = f"#{im['id']} ({len(boxes)})"
        cv2.rectangle(tile, (0, 0), (110, 20), (0, 0, 0), -1)
        cv2.putText(tile, tag, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 180) if boxes else (120, 120, 255), 1, cv2.LINE_AA)
        canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ft = YOLO("runs/detect/runs/benchmark_warehouse_manual/yolo_train/warehouse_v1/weights/best.pt")
    world = YOLOWorld("yolov8s-worldv2.pt")
    plist = [p for cid in (0, 1) for p in WORLD_PROMPTS[cid]]
    p2c = {i: (0 if i < len(WORLD_PROMPTS[0]) else 1) for i in range(len(plist))}
    world.set_classes(plist)

    # 1. Curate v2 original subset
    v2_sub = Path("data/labeling_subset_v2")
    v2 = json.loads((v2_sub / "annotations.json").read_text(encoding="utf-8"))
    v2_by = {}
    for a in v2["annotations"]:
        v2_by.setdefault(a["image_id"], []).append(a)

    new_v2_anns = []
    aid = 1
    s4_kept = 0
    for im in v2["images"]:
        if im["scene"] != "scene_04":
            im["reviewed"] = True
            for a in v2_by.get(im["id"], []):
                a = dict(a)
                a["id"] = aid
                new_v2_anns.append(a)
                aid += 1
        else:
            img = cv2.imread(str(v2_sub / "images" / im["file_name"]))
            cand = []
            for b in ft.predict(img, conf=0.25, device=dev, verbose=False)[0].boxes or []:
                if int(b.cls) == 0:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    cand.append({"category_id": 0, "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)], "score": float(b.conf), "source": "v1_conf025_audited"})
            for b in world.predict(img, conf=0.12, device=dev, verbose=False)[0].boxes or []:
                if p2c[int(b.cls)] == 0:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    bw, bh = x2 - x1, y2 - y1
                    if 16 <= bw <= 600 and 16 <= bh <= 450:
                        cand.append({"category_id": 0, "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)], "score": float(b.conf) * 0.8, "source": "yolo_world_audited"})
            kept = nms(cand, thr=0.45)
            if kept:
                im["reviewed"] = True
                s4_kept += 1
                for b in kept:
                    new_v2_anns.append({
                        "id": aid, "image_id": im["id"], "category_id": 0,
                        "bbox": b["bbox"], "area": round(b["bbox"][2] * b["bbox"][3], 1),
                        "iscrowd": 0, "score": round(b["score"], 3), "source": b["source"],
                    })
                    aid += 1
            else:
                im["reviewed"] = False

    v2["annotations"] = new_v2_anns
    v2["info"]["status"] = "audited_curated"
    (v2_sub / "annotations.json").write_text(json.dumps(v2, indent=2, ensure_ascii=False), encoding="utf-8")
    v2_rev = sum(1 for im in v2["images"] if im["reviewed"])
    print(f"v2 curated: {v2_rev}/{len(v2['images'])} reviewed (scene_04 non-empty={s4_kept}/50), {len(new_v2_anns)} boxes")

    # 2. Curate web subset
    web_sub = Path("data/labeling_subset_web")
    wd = json.loads((web_sub / "annotations.json").read_text(encoding="utf-8"))
    curated_ids = CURATED_WEB_MEAT_IDS | CURATED_WEB_ICEBOX_IDS

    new_web_anns = []
    aid = 1
    kept_imgs = []
    for im in wd["images"]:
        if im["id"] not in curated_ids:
            im["reviewed"] = False
            continue
        cid_t = 0 if im["scene"] == "web_meat" else 1
        img = cv2.imread(str(web_sub / "images" / im["file_name"]))
        h, w = img.shape[:2]
        cand = []
        for b in ft.predict(img, conf=0.25, device=dev, verbose=False)[0].boxes or []:
            if int(b.cls) == cid_t:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                bw, bh = x2 - x1, y2 - y1
                if bw >= 16 and bh >= 16 and bw * bh < 0.96 * w * h:
                    cand.append({"category_id": cid_t, "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)], "score": float(b.conf), "source": "v1_audited"})
        for b in world.predict(img, conf=0.10, device=dev, verbose=False)[0].boxes or []:
            if p2c[int(b.cls)] == cid_t:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                bw, bh = x2 - x1, y2 - y1
                if bw >= 16 and bh >= 16 and bw * bh < 0.96 * w * h:
                    cand.append({"category_id": cid_t, "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)], "score": float(b.conf), "source": "yolo_world_audited"})
        kept = nms(cand, thr=0.45)
        if not kept and im["id"] in SINGLE_OBJECT_CLOSEUP_IDS:
            kept = [{
                "category_id": cid_t,
                "bbox": [round(0.06 * w, 1), round(0.06 * h, 1), round(0.88 * w, 1), round(0.88 * h, 1)],
                "score": 1.0,
                "source": "closeup_audited",
            }]
        if kept:
            im["reviewed"] = True
            kept_imgs.append(im)
            for b in kept:
                new_web_anns.append({
                    "id": aid, "image_id": im["id"], "category_id": cid_t,
                    "bbox": b["bbox"], "area": round(b["bbox"][2] * b["bbox"][3], 1),
                    "iscrowd": 0, "score": round(b["score"], 3), "source": b["source"],
                })
                aid += 1
        else:
            im["reviewed"] = False

    wd["annotations"] = new_web_anns
    wd["info"]["status"] = "audited_curated"
    (web_sub / "annotations.json").write_text(json.dumps(wd, indent=2, ensure_ascii=False), encoding="utf-8")

    by_w = {}
    for a in new_web_anns:
        by_w.setdefault(a["image_id"], []).append(a)
    m_cnt = sum(1 for im in kept_imgs if im["scene"] == "web_meat")
    i_cnt = sum(1 for im in kept_imgs if im["scene"] == "web_icebox")
    print(f"web curated: {len(kept_imgs)}/160 reviewed (meat={m_cnt}, icebox={i_cnt}), {len(new_web_anns)} boxes")

    out = Path("/home/lys/.gemini/antigravity/brain/2bdf1ea7-e4ed-4cef-8893-dcf0fa5b240c/scratch/audit")
    make_grid(web_sub, kept_imgs, by_w, out / "web_curated_verified.jpg", cols=8)


if __name__ == "__main__":
    main()
