#!/usr/bin/env python3
"""Build data/yolo_warehouse_v2 = original train (v1) + v2 train-scene frames + web images (train only).

Validation set is IDENTICAL to v1 (data/yolo_warehouse/images/val = held-out test scenes), so
evaluation with data/labels/manual_gt_test_coco.json stays comparable.

Label source per subset: prefers reviewed export (data/yolo_<name>/labels/train), otherwise converts the
subset annotations.json directly (drafts!). Use --reviewed-only to include only frames marked reviewed.
Files are symlinked (no duplication).

  PYTHONPATH=. .venv/bin/python scripts/build_yolo_warehouse_v2.py [--no-web] [--no-v2] [--reviewed-only]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

TEST_SCENES = {"scene_03", "scene_06", "scene_10"}


def link(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def from_subset(subset: Path, out: Path, reviewed_only: bool) -> tuple[int, int, dict]:
    data = json.loads((subset / "annotations.json").read_text(encoding="utf-8"))
    by = {}
    for a in data["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    n_img = n_box = 0
    per = {}
    for im in data["images"]:
        if not str(im["split"]).startswith("train"):
            continue
        assert im.get("scene") not in TEST_SCENES, f"test-scene frame leaked: {im['file_name']}"
        if reviewed_only and not im.get("reviewed"):
            continue
        if im["split"] == "train_web" and not im.get("reviewed") and not by.get(im["id"]):
            continue  # unreviewed web image without draft box -> would be a false negative
        w, h = float(im["width"]), float(im["height"])
        lines = []
        for a in by.get(im["id"], []):
            x, y, bw, bh = map(float, a["bbox"])
            cid = int(a["category_id"])
            per[cid] = per.get(cid, 0) + 1
            lines.append(f"{cid} {min(1,max(0,(x+bw/2)/w)):.6f} {min(1,max(0,(y+bh/2)/h)):.6f} "
                         f"{min(1,bw/w):.6f} {min(1,bh/h):.6f}\n")
        link(subset / "images" / im["file_name"], out / "images/train" / im["file_name"])
        (out / "labels/train" / (Path(im["file_name"]).stem + ".txt")).write_text("".join(lines))
        n_img += 1
        n_box += len(lines)
    return n_img, n_box, per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", type=Path, default=Path("data/yolo_warehouse"))
    ap.add_argument("--out", type=Path, default=Path("data/yolo_warehouse_v2"))
    ap.add_argument("--no-v2", action="store_true")
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--reviewed-only", action="store_true")
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    for s in ("train", "val"):
        (args.out / "images" / s).mkdir(parents=True)
        (args.out / "labels" / s).mkdir(parents=True)
    stats = {}
    for s in ("train", "val"):
        imgs = sorted((args.v1 / "images" / s).glob("*.jpg"))
        for p in imgs:
            link(p, args.out / "images" / s / p.name)
            shutil.copy2(args.v1 / "labels" / s / (p.stem + ".txt"), args.out / "labels" / s / (p.stem + ".txt"))
        stats[f"v1_{s}_images"] = len(imgs)
    for name, flag in (("v2", args.no_v2), ("web", args.no_web)):
        if flag:
            continue
        subset = Path(f"data/labeling_subset_{name}")
        if not (subset / "annotations.json").is_file():
            print(f"skip {name}: {subset}/annotations.json missing")
            continue
        n_img, n_box, per = from_subset(subset, args.out, args.reviewed_only)
        stats[name] = {"images": n_img, "boxes": n_box, "boxes_per_class": per}
    names = json.loads(Path("data/labeling_subset/annotations.json").read_text())["categories"]
    names_yaml = "\n".join(f"  {c['id']}: {c['name']}" for c in names)
    (args.out / "dataset.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names_yaml}\n")
    (args.out / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"-> {args.out / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
