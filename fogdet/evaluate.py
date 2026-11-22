"""Standard evaluation metrics for Detection (COCO mAP), Restoration (PSNR/SSIM),
and Multi-Object Tracking (MOTA, IDF1, HOTA, ID switch).

Uses pycocotools for mAP and scikit-image for PSNR/SSIM as specified in Stage 2-2.
"""

from __future__ import annotations

import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.optimize import linear_sum_assignment
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .tracker import iou_matrix


def compute_psnr_ssim(restored_bgr: np.ndarray, clean_bgr: np.ndarray) -> dict[str, float]:
    """Compute PSNR (dB) and SSIM between restored and clean BGR uint8 frames."""
    if restored_bgr.shape != clean_bgr.shape:
        restored_bgr = cv2.resize(restored_bgr, (clean_bgr.shape[1], clean_bgr.shape[0]))
    psnr = float(peak_signal_noise_ratio(clean_bgr, restored_bgr, data_range=255))
    ssim = float(structural_similarity(clean_bgr, restored_bgr, channel_axis=2, data_range=255))
    return {"psnr": psnr, "ssim": ssim}


def evaluate_coco_map(
    gt_json_path: str | Path,
    det_json_path: str | Path,
    cat_ids: Optional[Sequence[int]] = None,
    img_ids: Optional[Sequence[int]] = None,
) -> dict[str, float]:
    """Evaluate COCO mAP@50 and mAP@50-95 using pycocotools."""
    gt_path = Path(gt_json_path)
    det_path = Path(det_json_path)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))
        det_data = json.loads(det_path.read_text(encoding="utf-8"))
        if not det_data:
            return {
                "mAP@50-95": 0.0,
                "mAP@50": 0.0,
                "mAP@75": 0.0,
                "AR@100": 0.0,
                "num_detections": 0,
            }
        coco_dt = coco_gt.loadRes(det_data)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        if cat_ids is not None:
            coco_eval.params.catIds = list(cat_ids)
        if img_ids is not None:
            coco_eval.params.imgIds = list(img_ids)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    stats = coco_eval.stats
    return {
        "mAP@50-95": float(stats[0]),
        "mAP@50": float(stats[1]),
        "mAP@75": float(stats[2]),
        "AR@100": float(stats[8]),
        "num_detections": len(det_data),
    }


def _load_mot_file(path: str | Path) -> dict[int, list[tuple[int, np.ndarray]]]:
    """Load MOTChallenge txt: frame,id,x,y,w,h,score,... -> {frame: [(id, xywh), ...]}."""
    by_frame: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    p = Path(path)
    if not p.is_file():
        return by_frame
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        frame = int(float(parts[0]))
        obj_id = int(float(parts[1]))
        bbox = np.array([float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])], dtype=np.float32)
        by_frame[frame].append((obj_id, bbox))
    return by_frame


def evaluate_mot_metrics(
    gt_mot_path: str | Path,
    pred_mot_path: str | Path,
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    """Compute MOTA, IDF1, IDSW, and HOTA (19 IoU thresholds 0.05..0.95) on MOTChallenge files.

    Matches TrackEval / CLEAR MOT definitions without requiring external repo checkout,
    while using the exact same MOTChallenge txt format compatible with TrackEval.
    """
    gt_by_frame = _load_mot_file(gt_mot_path)
    pred_by_frame = _load_mot_file(pred_mot_path)
    all_frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))

    # --- 1) CLEAR MOT (MOTA, IDSW) & IDF1 at iou_thresh (default 0.5) ---
    total_gt = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    last_match: dict[int, int] = {}

    # For IDF1: count co-occurrences of (gt_id, pred_id) matched at iou_thresh
    gt_id_counts: dict[int, int] = defaultdict(int)
    pred_id_counts: dict[int, int] = defaultdict(int)
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)

    for fr in all_frames:
        gts = gt_by_frame.get(fr, [])
        preds = pred_by_frame.get(fr, [])
        total_gt += len(gts)
        for gid, _ in gts:
            gt_id_counts[gid] += 1
        for pid, _ in preds:
            pred_id_counts[pid] += 1

        if not gts:
            total_fp += len(preds)
            continue
        if not preds:
            total_fn += len(gts)
            continue

        gt_boxes = np.stack([b for _, b in gts], axis=0)
        pred_boxes = np.stack([b for _, b in preds], axis=0)
        ious = iou_matrix(gt_boxes, pred_boxes)
        cost = 1.0 - ious
        rows, cols = linear_sum_assignment(cost)

        matched_gt = set()
        matched_pred = set()
        for r, c in zip(rows, cols):
            if ious[r, c] >= iou_thresh:
                gid = gts[r][0]
                pid = preds[c][0]
                matched_gt.add(r)
                matched_pred.add(c)
                pair_counts[(gid, pid)] += 1
                if gid in last_match and last_match[gid] != pid:
                    total_idsw += 1
                last_match[gid] = pid

        total_fn += len(gts) - len(matched_gt)
        total_fp += len(preds) - len(matched_pred)

    mota = 1.0 - (total_fn + total_fp + total_idsw) / max(total_gt, 1)

    # Optimal global bijection between gt_ids and pred_ids for IDF1
    gt_ids = sorted(gt_id_counts.keys())
    pred_ids = sorted(pred_id_counts.keys())
    if gt_ids and pred_ids:
        score_mat = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pred_ids):
                score_mat[i, j] = pair_counts.get((gid, pid), 0)
        r_ind, c_ind = linear_sum_assignment(-score_mat)
        idtp = float(sum(score_mat[r, c] for r, c in zip(r_ind, c_ind)))
    else:
        idtp = 0.0
    total_pred_count = sum(pred_id_counts.values())
    idf1 = (2.0 * idtp) / max(total_gt + total_pred_count, 1)

    # --- 2) HOTA (Luiten et al., IJCV 2021) across alpha in [0.05, ..., 0.95] ---
    alphas = np.arange(0.05, 0.99, 0.05)
    hota_vals = []
    deta_vals = []
    assa_vals = []

    for alpha in alphas:
        tp = 0
        fp = 0
        fn = 0
        tpa: dict[tuple[int, int], int] = defaultdict(int)
        gt_occ: dict[int, int] = defaultdict(int)
        pred_occ: dict[int, int] = defaultdict(int)
        matched_pairs: list[tuple[int, int]] = []

        for fr in all_frames:
            gts = gt_by_frame.get(fr, [])
            preds = pred_by_frame.get(fr, [])
            for gid, _ in gts:
                gt_occ[gid] += 1
            for pid, _ in preds:
                pred_occ[pid] += 1
            if not gts:
                fp += len(preds)
                continue
            if not preds:
                fn += len(gts)
                continue
            gt_boxes = np.stack([b for _, b in gts], axis=0)
            pred_boxes = np.stack([b for _, b in preds], axis=0)
            ious = iou_matrix(gt_boxes, pred_boxes)
            rows, cols = linear_sum_assignment(1.0 - ious)
            m_g = 0
            for r, c in zip(rows, cols):
                if ious[r, c] >= alpha:
                    m_g += 1
                    pair = (gts[r][0], preds[c][0])
                    tpa[pair] += 1
                    matched_pairs.append(pair)
            tp += m_g
            fn += len(gts) - m_g
            fp += len(preds) - m_g

        det_a = tp / max(tp + fp + fn, 1)
        if tp > 0:
            ass_sum = 0.0
            for gid, pid in matched_pairs:
                c_tpa = tpa[(gid, pid)]
                fna = gt_occ[gid] - c_tpa
                fpa = pred_occ[pid] - c_tpa
                ass_sum += c_tpa / max(c_tpa + fna + fpa, 1)
            ass_a = ass_sum / tp
        else:
            ass_a = 0.0

        deta_vals.append(det_a)
        assa_vals.append(ass_a)
        hota_vals.append(float(np.sqrt(det_a * ass_a)))

    return {
        "MOTA": float(mota),
        "IDF1": float(idf1),
        "HOTA": float(np.mean(hota_vals)),
        "DetA": float(np.mean(deta_vals)),
        "AssA": float(np.mean(assa_vals)),
        "IDSW": int(total_idsw),
        "FP": int(total_fp),
        "FN": int(total_fn),
        "GT": int(total_gt),
    }
