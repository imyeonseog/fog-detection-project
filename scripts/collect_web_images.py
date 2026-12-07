#!/usr/bin/env python3
"""Direction 2: reproducible collector of OPENLY LICENSED web images (meat / white styrofoam icebox).

Source: Wikimedia Commons MediaWiki API (public, documented API; per-file license metadata).
- Only keeps files whose license is CC0 / Public domain / CC BY / CC BY-SA (no NC/ND, no unknown).
- Polite: descriptive User-Agent, 1 request/sec (configurable), uses thumbnails (<=1024px), no scraping.
- Saves data/web_images/{meat,icebox}/*.jpg and data/web_images/attribution.csv
  (file, class, query, title, page url, image url, license, license url, artist, credit).
- --prelabel builds a reviewable subset data/labeling_subset_web (same format as v1, split "train_web")
  using the fine-tuned meat/icebox model + local YOLO-World (yolov8s-worldv2.pt) zero-shot, class-restricted.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/collect_web_images.py --per-class 80
  PYTHONPATH=. .venv/bin/python scripts/collect_web_images.py --skip-download --prelabel
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import requests

API = "https://commons.wikimedia.org/w/api.php"
UA = "FogDet-research-dataset-collector/0.1 (academic project; https://commons.wikimedia.org/wiki/Commons:API)"
QUERIES = {
    "meat": ["vacuum packed meat", "packaged meat tray", "raw meat package supermarket", "meat in plastic wrap",
             "vacuum sealed beef", "raw pork meat", "frozen meat package", "meat counter packaged"],
    "icebox": ["styrofoam cooler", "polystyrene box", "styrofoam box", "expanded polystyrene box",
               "foam cooler box", "polystyrene fish box", "white cooler box", "styrofoam container"],
}
OK_LICENSE = re.compile(r"^(cc0|public domain|pd|cc[- ]by(-sa)?[- ]?\d|cc[- ]by(-sa)?$)", re.I)
BAD_LICENSE = re.compile(r"(nc|nd|fair use|non-free)", re.I)
CATS = [{"id": 0, "name": "meat", "korean": "진공포장 고기", "color": "#ef4444"},
        {"id": 1, "name": "icebox", "korean": "스티로폼 아이스박스", "color": "#3b82f6"},
        {"id": 2, "name": "person", "korean": "사람", "color": "#22c55e"}]
CLS_ID = {"meat": 0, "icebox": 1}
WORLD_PROMPTS = {0: ["packaged meat", "raw meat", "vacuum packed meat", "meat tray"],
                 1: ["white styrofoam box", "cooler box", "foam box", "polystyrene box"]}


def strip_html(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def license_ok(short: str) -> bool:
    s = (short or "").strip()
    return bool(s) and not BAD_LICENSE.search(s.replace("CC BY", "").replace("cc-by", "")) and bool(OK_LICENSE.search(s))


def search(sess: requests.Session, query: str, limit: int, delay: float) -> list[dict]:
    params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": f"{query} filetype:bitmap",
              "gsrnamespace": 6, "gsrlimit": limit, "prop": "imageinfo",
              "iiprop": "url|extmetadata|mime|size", "iiurlwidth": 1024}
    r = sess.get(API, params=params, timeout=30)
    time.sleep(delay)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    return sorted(pages.values(), key=lambda p: p.get("index", 0))


def download(args) -> None:
    out_root = args.out_dir
    sess = requests.Session()
    sess.headers["User-Agent"] = UA
    att_p = out_root / "attribution.csv"
    rows: list[dict] = []
    if att_p.is_file():
        rows = list(csv.DictReader(att_p.open(encoding="utf-8")))
    seen = {r["title"] for r in rows}
    blocked = []
    for cls, queries in QUERIES.items():
        (out_root / cls).mkdir(parents=True, exist_ok=True)
        have = sum(1 for r in rows if r["class"] == cls)
        for q in queries:
            if have >= args.per_class:
                break
            try:
                pages = search(sess, q, 50, args.delay)
            except Exception as e:  # noqa: BLE001
                blocked.append(f"{q}: {e}")
                continue
            for p in pages:
                if have >= args.per_class:
                    break
                title = p.get("title", "")
                ii = (p.get("imageinfo") or [{}])[0]
                if title in seen or ii.get("mime") not in ("image/jpeg", "image/png"):
                    continue
                if min(ii.get("width", 0), ii.get("height", 0)) < 300:
                    continue
                md = ii.get("extmetadata", {})
                lic = md.get("LicenseShortName", {}).get("value", "")
                if not license_ok(lic):
                    continue
                url = ii.get("thumburl") or ii.get("url")
                try:
                    r = sess.get(url, timeout=60)
                    time.sleep(args.delay)
                    r.raise_for_status()
                except Exception as e:  # noqa: BLE001
                    blocked.append(f"{url}: {e}")
                    continue
                img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                fname = f"web_{cls}_{hashlib.sha1(title.encode()).hexdigest()[:10]}.jpg"
                cv2.imwrite(str(out_root / cls / fname), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                seen.add(title)
                have += 1
                rows.append({"file": f"{cls}/{fname}", "class": cls, "query": q, "title": title,
                             "page_url": ii.get("descriptionurl", ""), "image_url": url, "license": lic,
                             "license_url": md.get("LicenseUrl", {}).get("value", ""),
                             "artist": strip_html(md.get("Artist", {}).get("value", "")),
                             "credit": strip_html(md.get("Credit", {}).get("value", ""))[:200]})
                print(f"[{cls} {have}/{args.per_class}] {title} ({lic})")
    att_p.parent.mkdir(parents=True, exist_ok=True)
    with att_p.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["file"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved {len(rows)} images, attribution -> {att_p}")
    if blocked:
        print("Errors/blocked:", *blocked[:20], sep="\n  ")


def nms(boxes: list[dict], thr: float = 0.5) -> list[dict]:
    boxes = sorted(boxes, key=lambda b: -b["score"])
    keep = []
    for b in boxes:
        x1, y1, w1, h1 = b["bbox"]
        ok = True
        for k in keep:
            if k["category_id"] != b["category_id"]:
                continue
            x2, y2, w2, h2 = k["bbox"]
            iw = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            ih = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
            if iw * ih / (w1 * h1 + w2 * h2 - iw * ih + 1e-6) > thr:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep


def prelabel(args) -> None:
    import shutil
    import torch
    from ultralytics import YOLO, YOLOWorld

    dev = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    ft = YOLO(str(args.weights))
    world = None
    if Path(args.world_weights).is_file():
        world = YOLOWorld(args.world_weights)
        plist = [p for cid in (0, 1) for p in WORLD_PROMPTS[cid]]
        p2c = {i: (0 if i < len(WORLD_PROMPTS[0]) else 1) for i in range(len(plist))}
        world.set_classes(plist)
    rows = list(csv.DictReader((args.out_dir / "attribution.csv").open(encoding="utf-8")))
    sub = args.subset_dir
    ann_path = sub / "annotations.json"
    if ann_path.is_file() and not args.force:
        raise SystemExit(f"{ann_path} exists (may contain human review). Use --force to regenerate.")
    (sub / "images").mkdir(parents=True, exist_ok=True)
    images, anns, aid = [], [], 1
    for iid, r in enumerate(rows, start=1):
        src = args.out_dir / r["file"]
        img = cv2.imread(str(src))
        if img is None:
            continue
        fname = Path(r["file"]).name
        shutil.copy2(src, sub / "images" / fname)
        h, w = img.shape[:2]
        cid_t = CLS_ID[r["class"]]
        images.append({"id": iid, "file_name": fname, "width": w, "height": h, "split": "train_web",
                       "scene": f"web_{r['class']}", "frame_id": fname, "frame_idx": -1, "source": "wikimedia_commons",
                       "license": r["license"], "page_url": r["page_url"], "reviewed": False})
        cand = []
        for b in ft.predict(img, conf=args.conf_ft, device=dev, verbose=False)[0].boxes or []:
            if int(b.cls) == cid_t:
                cand.append((b.xyxy[0].tolist(), float(b.conf), "finetuned_v1_draft"))
        if world is not None:
            for b in world.predict(img, conf=args.conf_world, device=dev, verbose=False)[0].boxes or []:
                if p2c[int(b.cls)] == cid_t:
                    cand.append((b.xyxy[0].tolist(), float(b.conf), "yolo_world_draft"))
        bl = []
        for (x1, y1, x2, y2), s, srcn in cand:
            bw, bh = x2 - x1, y2 - y1
            if bw < 12 or bh < 12 or bw * bh > 0.97 * w * h:
                continue
            bl.append({"category_id": cid_t, "bbox": [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)],
                       "score": round(s, 3), "source": srcn})
        for b in nms(bl):
            anns.append({"id": aid, "image_id": iid, **b, "area": round(b["bbox"][2] * b["bbox"][3], 1), "iscrowd": 0})
            aid += 1
    ann_path.write_text(json.dumps({"info": {"description": "FogDet web images (Wikimedia Commons, open licenses)",
                                             "status": "draft_pending_human_review"},
                                    "images": images, "annotations": anns, "categories": CATS},
                                   indent=2, ensure_ascii=False), encoding="utf-8")
    with (sub / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "split", "scene", "frame_id", "file_name", "target_classes"])
        for im in images:
            wr.writerow([im["id"], "train_web", im["scene"], im["frame_id"], im["file_name"], CLS_ID[im["scene"][4:]]])
    print(f"Pre-labeled {len(images)} web images, {len(anns)} draft boxes -> {ann_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/web_images"))
    ap.add_argument("--subset-dir", type=Path, default=Path("data/labeling_subset_web"))
    ap.add_argument("--per-class", type=int, default=80)
    ap.add_argument("--delay", type=float, default=1.0, help="Seconds between HTTP requests (rate limit).")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--prelabel", action="store_true")
    ap.add_argument("--weights", default="runs/detect/runs/benchmark_warehouse_manual/yolo_train/warehouse_v1/weights/best.pt")
    ap.add_argument("--world-weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf-ft", type=float, default=0.4)
    ap.add_argument("--conf-world", type=float, default=0.15)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if not args.skip_download:
        download(args)
    if args.prelabel:
        prelabel(args)


if __name__ == "__main__":
    main()
