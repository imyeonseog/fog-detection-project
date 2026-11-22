"""Dataset loading and depth utilities (Stage 1-2).

Supports the Gemini 345Lg / robotvision&ai_perception_dataset folder layout:
    data/scene_01/
    ├─ rgb/000001.png      (H, W, 3) uint8, BGR
    ├─ depth/000001.npy    (H, W) float32, meters, 0 = invalid
    ├─ frames.csv          (optional) timestamp-paired index
    └─ labels/             (optional) detection/tracking GT
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

import cv2
import numpy as np


def valid_ratio(depth: np.ndarray) -> float:
    """유효 depth 픽셀의 비율입니다. 장면 품질을 한 숫자로 보는 용도입니다."""
    return float((depth > 0).mean())


def fill_depth_holes(depth: np.ndarray, method: str = "median", rgb: Optional[np.ndarray] = None) -> np.ndarray:
    """스테레오 depth의 무효 픽셀(값 0)을 메웁니다.

    거리별 분석을 할 때만 필요합니다.
    - method="median": 전체 유효 픽셀의 중앙값으로 채움 (빠르지만 물체 경계가 뭉개짐)
    - method="inpaint": OpenCV Telea inpainting으로 국소 경계를 보존하며 채움
    - method="bilateral": inpaint 후 RGB 가이드/양방향 스무딩 적용
    """
    valid = depth > 0
    if not valid.any():
        raise ValueError("유효한 depth 픽셀이 하나도 없습니다.")
    if valid.all():
        return depth.copy()

    if method == "median":
        filled = depth.copy()
        filled[~valid] = float(np.median(depth[valid]))
        return filled

    if method in ("inpaint", "bilateral"):
        mask = (~valid).astype(np.uint8) * 255
        max_val = float(depth[valid].max())
        norm = np.clip(depth / max(max_val, 1e-6), 0.0, 1.0).astype(np.float32)
        inpainted = cv2.inpaint(norm, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        filled = (inpainted * max_val).astype(np.float32)
        filled[valid] = depth[valid]
        if method == "bilateral":
            # Smooth only filled regions slightly while keeping edges sharp
            smooth = cv2.bilateralFilter(filled, d=9, sigmaColor=0.25, sigmaSpace=9)
            filled[~valid] = smooth[~valid]
        return filled

    raise ValueError(f"Unknown hole-filling method: {method}")


@dataclass(frozen=True)
class FrameRecord:
    frame_idx: int  # 1-based integer index (matches 000001)
    frame_id: str  # zero-padded 6-digit string, e.g. "000001"
    rgb_path: Path
    depth_path: Optional[Path]
    rgb_header_ns: Optional[int] = None
    depth_header_ns: Optional[int] = None
    depth_minus_rgb_ms: Optional[float] = None


class SceneDataset:
    """Sequential reader for a single scene folder."""

    def __init__(
        self,
        scene_dir: str | Path,
        stride: int = 1,
        max_frames: Optional[int] = None,
        frame_ids: Optional[Sequence[str]] = None,
        require_depth: bool = False,
    ):
        self.scene_dir = Path(scene_dir)
        self.rgb_dir = self.scene_dir / "rgb"
        self.depth_dir = self.scene_dir / "depth"
        self.require_depth = require_depth

        if not self.rgb_dir.is_dir():
            raise FileNotFoundError(f"RGB directory not found: {self.rgb_dir}")

        records = self._index_frames()
        if frame_ids is not None:
            wanted = set(frame_ids)
            records = [r for r in records if r.frame_id in wanted]
        if stride > 1:
            records = records[::stride]
        if max_frames is not None:
            records = records[:max_frames]

        self.records = records

    def _index_frames(self) -> list[FrameRecord]:
        frames_csv = self.scene_dir / "frames.csv"
        records: list[FrameRecord] = []

        if frames_csv.is_file():
            with frames_csv.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    fid = row["frame_id"]
                    rgb_p = self.scene_dir / row["rgb_path"]
                    depth_p = self.scene_dir / row["depth_path"] if row.get("depth_path") else None
                    if depth_p is not None and not depth_p.is_file():
                        depth_p = None
                    if self.require_depth and depth_p is None:
                        continue
                    records.append(
                        FrameRecord(
                            frame_idx=int(fid),
                            frame_id=fid,
                            rgb_path=rgb_p,
                            depth_path=depth_p,
                            rgb_header_ns=int(row["rgb_header_ns"]) if row.get("rgb_header_ns") else None,
                            depth_header_ns=int(row["depth_header_ns"]) if row.get("depth_header_ns") else None,
                            depth_minus_rgb_ms=float(row["depth_minus_rgb_ms"])
                            if row.get("depth_minus_rgb_ms")
                            else None,
                        )
                    )
            return records

        # Fallback: glob rgb/*.png or *.jpg
        img_paths = sorted(list(self.rgb_dir.glob("*.png")) + list(self.rgb_dir.glob("*.jpg")))
        for idx, rgb_p in enumerate(img_paths, start=1):
            fid = rgb_p.stem
            depth_p = self.depth_dir / f"{fid}.npy"
            if not depth_p.is_file():
                depth_p = None
            if self.require_depth and depth_p is None:
                continue
            frame_num = int(fid) if fid.isdigit() else idx
            records.append(
                FrameRecord(
                    frame_idx=frame_num,
                    frame_id=fid,
                    rgb_path=rgb_p,
                    depth_path=depth_p,
                )
            )
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[FrameRecord, np.ndarray, Optional[np.ndarray]]:
        rec = self.records[idx]
        bgr = cv2.imread(str(rec.rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"Failed to read RGB frame: {rec.rgb_path}")
        depth = None
        if rec.depth_path is not None and rec.depth_path.is_file():
            depth = np.load(rec.depth_path, allow_pickle=False)
        return rec, bgr, depth

    def __iter__(self) -> Iterator[tuple[FrameRecord, np.ndarray, Optional[np.ndarray]]]:
        for i in range(len(self)):
            yield self[i]


def extract_video_frames(
    video_path: str | Path,
    frame_indices_0based: Sequence[int],
) -> dict[int, np.ndarray]:
    """Read specific 0-based frame indices from an MP4 file efficiently."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    wanted = sorted(set(frame_indices_0based))
    wanted_set = set(wanted)
    max_idx = wanted[-1] if wanted else -1
    out: dict[int, np.ndarray] = {}

    cur = 0
    while cur <= max_idx:
        ok, frame = cap.read()
        if not ok:
            break
        if cur in wanted_set:
            out[cur] = frame
        cur += 1

    cap.release()
    return out


def split_fog_levels_quad(quad_frame: np.ndarray, banner_px: int = 30) -> dict[str, np.ndarray]:
    """Split a 2x2 preview frame from previews/rgb_fog_levels.mp4 into 4 fog levels.

    Layout of previews/rgb_fog_levels.mp4 is a 2x2 grid:
    - Top-left: clear (original)
    - Top-right: light fog
    - Bottom-left: medium fog
    - Bottom-right: heavy fog
    Strips the top `banner_px` black text banner from each quadrant so DCP/CLAHE
    are not biased by black title bars.
    """
    h, w = quad_frame.shape[:2]
    mh, mw = h // 2, w // 2
    b = max(0, int(banner_px))
    return {
        "clear": quad_frame[b:mh, :mw].copy(),
        "light": quad_frame[b:mh, mw:].copy(),
        "medium": quad_frame[mh + b :, :mw].copy(),
        "heavy": quad_frame[mh + b :, mw:].copy(),
    }
