# FogDet Raw Experimental Evidence (3-Repeat Seeds 42, 43, 44)

Because `runs/` contains large intermediate frames and model weights and is excluded by `.gitignore`, this `results/` directory preserves the exact raw JSON outputs and per-seed (`seed=42, 43, 44`) evidence for audit and reproducibility.

## Files
- `benchmark_summary.json`: Track A (`scene_10` / `S07`) full 3-repeat summary including per-seed `repeats[]` (`mAP@50`, `mAP@50-95`, `FPS`, `PSNR/SSIM`), fog sweep, SORT/ByteTrack MOT, and Depth recall.
- `combo_benchmark_summary.json`: 6-condition `DCP + CLAHE` serial combination (`dcp_clahe`, `clahe_dcp`) metrics across Track A & Track B.
- `warehouse_v1_summary.json`, `warehouse_v2_orig_summary.json`, `warehouse_v2_orig_web_summary.json`: Track B 3-repeat summaries across v1 (120 imgs), v2_orig (302 imgs), and v2_orig+web (341 imgs).
- `labeling_twotrack_comparison.json`: Per-class (`meat`, `icebox`) 2-class comparison across all 3 Track B models.
- `repeat_evidence_per_seed.json`: Consolidated audit log with per-seed timestamps, detection counts, and SHA-256 hashes.
- `raw_seed_detections/`: Raw per-seed (`detections_seed42.json`, `detections_seed43.json`, `detections_seed44.json`) COCO detection outputs for Track A and Track B v1 (heavy fog).

> **Note on `std = 0.00` for mAP:** Fixed-weight YOLOv8n inference on deterministic image inputs produces identical bounding boxes across seeds 42, 43, 44 (verified by matching SHA-256 hashes across `detections_seed{42,43,44}.json`), while runtime `FPS` varies across repeats (`fps_mean ± fps_std` recorded in `benchmark_summary.json`).
