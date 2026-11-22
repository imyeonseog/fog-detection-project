"""Stage 1-3 entrypoint: run Dehazing on a scene and save restored frames + timing.

Usage:
    python -m fogdet.run_defog --config configs/defog_dcp.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .dataset import SceneDataset, extract_video_frames
from .defog import build_defog
from .evaluate import compute_psnr_ssim
from .utils import load_yaml, set_seed


def run_defog_pipeline(cfg: dict) -> dict:
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    scene_dir = Path(cfg["scene_dir"])
    out_dir = Path(cfg["out_dir"])
    frames_out = out_dir / "frames"
    save_frames = bool(cfg.get("save_frames", True))
    if save_frames:
        frames_out.mkdir(parents=True, exist_ok=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    stride = int(cfg.get("stride", 1))
    max_frames = cfg.get("max_frames")
    ds = SceneDataset(scene_dir, stride=stride, max_frames=max_frames)

    defog_cfg = cfg["defog"]
    defog = build_defog(defog_cfg["name"], **defog_cfg.get("kwargs", {}))

    # Optional clean reference video for PSNR/SSIM evaluation
    clean_frames_map: dict[int, np.ndarray] = {}
    clean_video = cfg.get("clean_video")
    if clean_video and Path(clean_video).is_file():
        # Match 1-based frame_idx -> 0-based video index
        indices_0 = [rec.frame_idx - 1 for rec in ds.records]
        clean_frames_map = extract_video_frames(clean_video, indices_0)

    # Warmup for accurate GPU timing
    if len(ds) > 0:
        _, sample_bgr, _ = ds[0]
        _ = defog(sample_bgr)

    latencies_ms: list[float] = []
    psnrs: list[float] = []
    ssims: list[float] = []

    for rec, bgr, _ in tqdm(ds, desc=f"Defog[{defog.name}] {scene_dir.name}"):
        t0 = time.perf_counter()
        restored = defog(bgr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        if save_frames:
            cv2.imwrite(str(frames_out / f"{rec.frame_id}.png"), restored)

        clean_bgr = clean_frames_map.get(rec.frame_idx - 1)
        if clean_bgr is not None:
            m = compute_psnr_ssim(restored, clean_bgr)
            psnrs.append(m["psnr"])
            ssims.append(m["ssim"])

    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    summary = {
        "scene_dir": str(scene_dir),
        "out_dir": str(out_dir),
        "defog": defog_cfg,
        "num_frames": len(latencies_ms),
        "mean_latency_ms": round(mean_ms, 3),
        "std_latency_ms": round(float(np.std(latencies_ms)) if latencies_ms else 0.0, 3),
        "fps": round(fps, 2),
        "psnr_mean": round(float(np.mean(psnrs)), 4) if psnrs else None,
        "psnr_std": round(float(np.std(psnrs)), 4) if psnrs else None,
        "ssim_mean": round(float(np.mean(ssims)), 4) if ssims else None,
        "ssim_std": round(float(np.std(ssims)), 4) if ssims else None,
    }
    (out_dir / "defog_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1-3 Dehazing pipeline.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    summary = run_defog_pipeline(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
