"""검출 블록입니다 (Stage 2-1).

프레임 하나를 받아 검출 리스트를 반환합니다.
검출 1건의 규격: (x, y, w, h, score, cls) — 좌상단 기준 픽셀 좌표입니다.
결과 파일 포맷: COCO JSON (pycocotools 호환).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from ultralytics import YOLO


Detection = tuple[float, float, float, float, float, int]


class YoloDetector:
    """COCO 사전학습 제로샷 베이스라인입니다. 검출기를 새로 설계하지 않습니다."""

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf: float = 0.25,
        device: str = "cuda",
        classes: Optional[Sequence[int]] = None,
        imgsz: int = 640,
    ):
        import torch

        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.weights = weights
        self.model = YOLO(weights)
        self.conf = conf
        self.device = device
        self.classes = list(classes) if classes is not None else None
        self.imgsz = imgsz

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.predict(
            frame,
            conf=self.conf,
            device=self.device,
            classes=self.classes,
            imgsz=self.imgsz,
            verbose=False,
        )[0]
        dets: list[Detection] = []
        if result.boxes is None:
            return dets
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            dets.append((float(x1), float(y1), float(x2 - x1), float(y2 - y1), float(box.conf), int(box.cls)))
        return dets


def detections_to_coco_records(
    image_id: int,
    dets: Sequence[Detection],
) -> list[dict]:
    """Convert [(x, y, w, h, score, cls), ...] for one frame into COCO result dicts."""
    records = []
    for x, y, w, h, score, cls_id in dets:
        records.append(
            {
                "image_id": int(image_id),
                "category_id": int(cls_id),
                "bbox": [round(float(x), 2), round(float(y), 2), round(float(w), 2), round(float(h), 2)],
                "score": round(float(score), 6),
            }
        )
    return records


def save_coco_detections(records: list[dict], out_path: str | Path) -> Path:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    return out_p


def draw_detections(
    frame: np.ndarray,
    dets: Sequence[Detection],
    class_names: Optional[dict[int, str]] = None,
    color: tuple[int, int, int] = (0, 220, 0),
) -> np.ndarray:
    """Draw detections onto a copy of frame (BGR)."""
    import cv2

    vis = frame.copy()
    for x, y, w, h, score, cls_id in dets:
        x1, y1, x2, y2 = int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cname = class_names.get(cls_id, str(cls_id)) if class_names else str(cls_id)
        label = f"{cname} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y1 - 6, th + 4)
        cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(vis, label, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return vis
