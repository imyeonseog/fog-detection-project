"""Stage 2-1 & Extension entrypoint: Defog -> Detection (-> Optional Tracking) -> COCO JSON / MOT txt.

Usage:
    python -m fogdet.run --config configs/dcp_yolo.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .dataset import SceneDataset
from .defog import build_defog
from .detector import YoloDetector, detections_to_coco_records, draw_detections, save_coco_detections
from .tracker import build_tracker, save_mot_tracks
from .utils import load_yaml, set_seed


def run_pipeline(cfg: dict) -> dict:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    scene_dir = Path(cfg["scene_dir"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    stride = int(cfg.get("stride", 1))
    max_frames = cfg.get("max_frames")
    ds = SceneDataset(scene_dir, stride=stride, max_frames=max_frames)

    defog_cfg = cfg["defog"]
    defog = build_defog(defog_cfg["name"], **defog_cfg.get("kwargs", {}))

    det_cfg = cfg["detector"]
    detector = YoloDetector(
        weights=det_cfg.get("weights", "yolov8n.pt"),
        conf=float(det_cfg.get("conf", 0.25)),
        device=det_cfg.get("device", "cuda"),
        classes=det_cfg.get("classes"),
        imgsz=int(det_cfg.get("imgsz", 640)),
    )

    tracker_cfg = cfg.get("tracker")
    tracker = build_tracker(tracker_cfg["name"], **tracker_cfg.get("kwargs", {})) if tracker_cfg else None

    save_restored = bool(cfg.get("save_restored", False))
    save_vis = bool(cfg.get("save_vis", False))
    if save_restored:
        (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    if save_vis:
        (out_dir / "vis").mkdir(parents=True, exist_ok=True)

    # Warmup
    if len(ds) > 0:
        _, sample_bgr, _ = ds[0]
        _ = detector(defog(sample_bgr))

    coco_records: list[dict] = []
    frame_tracks: dict[int, list] = {}
    defog_ms_list: list[float] = []
    det_ms_list: list[float] = []
    trk_ms_list: list[float] = []
    total_dets = 0

    for rec, bgr, _ in tqdm(ds, desc=f"Run[{defog.name}] {scene_dir.name}"):
        t0 = time.perf_counter()
        restored = defog(bgr)
        t1 = time.perf_counter()
        dets = detector(restored)
        t2 = time.perf_counter()

        defog_ms_list.append((t1 - t0) * 1000.0)
        det_ms_list.append((t2 - t1) * 1000.0)
        total_dets += len(dets)

        coco_records.extend(detections_to_coco_records(rec.frame_idx, dets))

        if tracker is not None:
            t3 = time.perf_counter()
            tracks = tracker.update(dets)
            t4 = time.perf_counter()
            trk_ms_list.append((t4 - t3) * 1000.0)
            frame_tracks[rec.frame_idx] = tracks

        if save_restored:
            cv2.imwrite(str(out_dir / "frames" / f"{rec.frame_id}.png"), restored)
        if save_vis:
            vis = draw_detections(restored, dets, class_names=detector.model.names)
            cv2.imwrite(str(out_dir / "vis" / f"{rec.frame_id}.jpg"), vis)

    save_coco_detections(coco_records, out_dir / "detections.json")
    if tracker is not None:
        save_mot_tracks(frame_tracks, out_dir / "tracks.txt")

    mean_defog = float(np.mean(defog_ms_list)) if defog_ms_list else 0.0
    mean_det = float(np.mean(det_ms_list)) if det_ms_list else 0.0
    mean_trk = float(np.mean(trk_ms_list)) if trk_ms_list else 0.0
    mean_total = mean_defog + mean_det + mean_trk
    fps = 1000.0 / mean_total if mean_total > 0 else 0.0

    summary = {
        "scene_dir": str(scene_dir),
        "out_dir": str(out_dir),
        "seed": seed,
        "defog": defog_cfg,
        "detector": {
            "weights": detector.weights,
            "conf": detector.conf,
            "classes": detector.classes,
            "imgsz": detector.imgsz,
        },
        "tracker": tracker_cfg,
        "num_frames": len(defog_ms_list),
        "total_detections": total_dets,
        "mean_detections_per_frame": round(total_dets / max(len(defog_ms_list), 1), 3),
        "defog_ms": round(mean_defog, 3),
        "detect_ms": round(mean_det, 3),
        "track_ms": round(mean_trk, 3),
        "total_ms": round(mean_total, 3),
        "fps": round(fps, 2),
    }
    (out_dir / "timing.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2-1 Defog + Detection (+ Tracking) pipeline.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    summary = run_pipeline(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
