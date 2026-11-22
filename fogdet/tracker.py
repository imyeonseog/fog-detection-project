"""Tracking-by-detection module (Extension: SORT & ByteTrack).

Uses a constant-velocity Kalman filter per track and Hungarian matching on (1 - IoU).
ByteTrack keeps low-confidence detections (which happen frequently under heavy fog)
for a second-stage association with unmatched tracks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two arrays of [x, y, w, h] boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)

    ax1, ay1 = a[:, 0:1], a[:, 1:2]
    ax2, ay2 = ax1 + a[:, 2:3], ay1 + a[:, 3:4]
    bx1, by1 = b[:, 0:1].T, b[:, 1:2].T
    bx2, by2 = bx1 + b[:, 2:3].T, by1 + b[:, 3:4].T

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2:3]) * np.maximum(0.0, a[:, 3:4])
    area_b = np.maximum(0.0, b[:, 2:3]).T * np.maximum(0.0, b[:, 3:4]).T
    union = area_a + area_b - inter + 1e-6
    return inter / union


def _xywh_to_z(xywh: np.ndarray) -> np.ndarray:
    x, y, w, h = xywh
    cx = x + w / 2.0
    cy = y + h / 2.0
    s = max(w * h, 1.0)
    r = w / max(h, 1e-6)
    return np.array([cx, cy, s, r], dtype=np.float64)


def _x_to_xywh(state: np.ndarray) -> np.ndarray:
    cx, cy, s, r = state[:4]
    s = max(s, 1.0)
    r = max(r, 1e-3)
    w = np.sqrt(s * r)
    h = s / max(w, 1e-6)
    return np.array([cx - w / 2.0, cy - h / 2.0, w, h], dtype=np.float32)


class KalmanBoxTracker:
    """7-state constant-velocity Kalman filter for 2D bounding boxes: [cx, cy, s, r, vx, vy, vs]."""

    _next_id = 1

    def __init__(self, bbox_xywh: np.ndarray, cls_id: int, score: float):
        self.track_id = KalmanBoxTracker._next_id
        KalmanBoxTracker._next_id += 1
        self.cls_id = int(cls_id)
        self.score = float(score)

        self.x = np.zeros((7, 1), dtype=np.float64)
        self.x[:4, 0] = _xywh_to_z(bbox_xywh)

        self.F = np.eye(7, dtype=np.float64)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0

        self.H = np.zeros((4, 7), dtype=np.float64)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = self.H[3, 3] = 1.0

        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 1e4, 1e4, 1e4]).astype(np.float64)
        self.R = np.diag([1.0, 1.0, 10.0, 10.0]).astype(np.float64)
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 1e-4]).astype(np.float64)

        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0

    def predict(self) -> np.ndarray:
        if self.x[6, 0] + self.x[2, 0] <= 0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.get_bbox()

    def update(self, bbox_xywh: np.ndarray, score: float) -> None:
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.score = float(score)

        z = _xywh_to_z(bbox_xywh).reshape(4, 1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(7, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

    def get_bbox(self) -> np.ndarray:
        return _x_to_xywh(self.x[:, 0])


@dataclass(frozen=True)
class TrackOutput:
    track_id: int
    x: float
    y: float
    w: float
    h: float
    score: float
    cls_id: int


def _associate(
    trk_boxes: np.ndarray,
    det_boxes: np.ndarray,
    iou_thresh: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if len(trk_boxes) == 0 or len(det_boxes) == 0:
        return [], list(range(len(trk_boxes))), list(range(len(det_boxes)))

    ious = iou_matrix(trk_boxes, det_boxes)
    cost = 1.0 - ious
    row_ind, col_ind = linear_sum_assignment(cost)

    matched: list[tuple[int, int]] = []
    unmatched_trks = set(range(len(trk_boxes)))
    unmatched_dets = set(range(len(det_boxes)))

    for r, c in zip(row_ind, col_ind):
        if ious[r, c] >= iou_thresh:
            matched.append((int(r), int(c)))
            unmatched_trks.discard(int(r))
            unmatched_dets.discard(int(c))

    return matched, sorted(unmatched_trks), sorted(unmatched_dets)


class SortTracker:
    """Standard SORT tracker (single-stage high-confidence association)."""

    name = "sort"

    def __init__(
        self,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.3,
        max_age: int = 30,
        min_hits: int = 2,
    ):
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: list[KalmanBoxTracker] = []
        self.frame_count = 0
        KalmanBoxTracker._next_id = 1

    def update(self, detections: Sequence[tuple[float, float, float, float, float, int]]) -> list[TrackOutput]:
        self.frame_count += 1
        dets = [d for d in detections if d[4] >= self.conf_thresh]

        pred_boxes = np.array([t.predict() for t in self.tracks], dtype=np.float32) if self.tracks else np.empty((0, 4))
        det_boxes = np.array([d[:4] for d in dets], dtype=np.float32) if dets else np.empty((0, 4))

        matched, _, unmatched_dets = _associate(pred_boxes, det_boxes, self.iou_thresh)

        for t_idx, d_idx in matched:
            self.tracks[t_idx].update(det_boxes[d_idx], dets[d_idx][4])

        for d_idx in unmatched_dets:
            d = dets[d_idx]
            self.tracks.append(KalmanBoxTracker(det_boxes[d_idx], cls_id=d[5], score=d[4]))

        outputs: list[TrackOutput] = []
        alive: list[KalmanBoxTracker] = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                alive.append(t)
            if t.time_since_update == 0 and (t.hits >= self.min_hits or self.frame_count <= self.min_hits):
                x, y, w, h = t.get_bbox()
                outputs.append(TrackOutput(t.track_id, float(x), float(y), float(w), float(h), t.score, t.cls_id))
        self.tracks = alive
        return outputs


class ByteTracker:
    """ByteTrack two-stage association tracker (Zhang et al., ECCV 2022).

    Stage 1: Match active tracks with high-confidence detections (score >= high_thresh).
    Stage 2: Match remaining unmatched tracks with low-confidence detections
             (low_thresh <= score < high_thresh). Crucial in heavy fog where
             object confidence drops sharply.
    """

    name = "bytetrack"

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.10,
        new_track_thresh: float = 0.45,
        iou_thresh_high: float = 0.25,
        iou_thresh_low: float = 0.40,
        max_age: int = 30,
        min_hits: int = 2,
    ):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.iou_thresh_high = iou_thresh_high
        self.iou_thresh_low = iou_thresh_low
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: list[KalmanBoxTracker] = []
        self.frame_count = 0
        KalmanBoxTracker._next_id = 1

    def update(self, detections: Sequence[tuple[float, float, float, float, float, int]]) -> list[TrackOutput]:
        self.frame_count += 1
        high_dets = [d for d in detections if d[4] >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d[4] < self.high_thresh]

        pred_boxes = np.array([t.predict() for t in self.tracks], dtype=np.float32) if self.tracks else np.empty((0, 4))
        high_boxes = np.array([d[:4] for d in high_dets], dtype=np.float32) if high_dets else np.empty((0, 4))

        # Stage 1: high-confidence association
        matched_1, unmatched_trks_1, unmatched_high_dets = _associate(pred_boxes, high_boxes, self.iou_thresh_high)
        for t_idx, d_idx in matched_1:
            self.tracks[t_idx].update(high_boxes[d_idx], high_dets[d_idx][4])

        # Stage 2: low-confidence association for remaining unmatched tracks
        if unmatched_trks_1 and low_dets:
            rem_trk_boxes = pred_boxes[unmatched_trks_1]
            low_boxes = np.array([d[:4] for d in low_dets], dtype=np.float32)
            matched_2, _, _ = _associate(rem_trk_boxes, low_boxes, self.iou_thresh_low)
            for local_t_idx, d_idx in matched_2:
                t_idx = unmatched_trks_1[local_t_idx]
                self.tracks[t_idx].update(low_boxes[d_idx], low_dets[d_idx][4])

        # Create new tracks only from unmatched high-confidence detections
        for d_idx in unmatched_high_dets:
            d = high_dets[d_idx]
            if d[4] >= self.new_track_thresh:
                self.tracks.append(KalmanBoxTracker(high_boxes[d_idx], cls_id=d[5], score=d[4]))

        outputs: list[TrackOutput] = []
        alive: list[KalmanBoxTracker] = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                alive.append(t)
            if t.time_since_update == 0 and (t.hits >= self.min_hits or self.frame_count <= self.min_hits):
                x, y, w, h = t.get_bbox()
                outputs.append(TrackOutput(t.track_id, float(x), float(y), float(w), float(h), t.score, t.cls_id))
        self.tracks = alive
        return outputs


TRACKER_REGISTRY = {
    "sort": SortTracker,
    "bytetrack": ByteTracker,
}


def build_tracker(name: str, **kwargs):
    key = name.lower()
    if key not in TRACKER_REGISTRY:
        raise KeyError(f"Unknown tracker: {name}. Available: {list(TRACKER_REGISTRY)}")
    return TRACKER_REGISTRY[key](**kwargs)


def save_mot_tracks(frame_tracks: dict[int, list[TrackOutput]], out_path: str | Path) -> Path:
    """Save tracks in standard MOTChallenge format (compatible with TrackEval & motmetrics)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for frame_id in sorted(frame_tracks.keys()):
        for t in frame_tracks[frame_id]:
            lines.append(
                f"{frame_id},{t.track_id},{t.x:.2f},{t.y:.2f},{t.w:.2f},{t.h:.2f},{t.score:.4f},-1,-1,-1\n"
            )
    out_p.write_text("".join(lines), encoding="utf-8")
    return out_p
