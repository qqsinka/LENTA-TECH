"""Детекция ценников на кадре с помощью YOLOv11.

Широкоформатные кадры (>1280 px) обрабатываются через скользящее тайлирование
с NMS для устранения дублей на границах тайлов.
"""

from __future__ import annotations

import logging
logger = logging.getLogger(__name__)

from dataclasses import dataclass
import os
from typing import List, Optional

import numpy as np


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x_min, y_min, x_max, y_max (px) в исходных координатах
    confidence: float
    crop: np.ndarray                          # вырезанный кроп из исходного кадра (BGR)


def _iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _nms(detections: List[Detection], iou_threshold: float = 0.5) -> List[Detection]:
    """Подавление дублей на стыках тайлов через greedy NMS."""
    if not detections:
        return []
    detections = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[Detection] = []
    suppressed = set()
    for i, det in enumerate(detections):
        if i in suppressed:
            continue
        kept.append(det)
        for j in range(i + 1, len(detections)):
            if j not in suppressed and _iou(det.bbox, detections[j].bbox) > iou_threshold:
                suppressed.add(j)
    return kept


class PriceTagDetector:
    def __init__(
        self,
        model_path: str = "models/lenta_yolo.pt",
        confidence: float = 0.35,
        device: str = "cpu",
        imgsz: int = 1280,
        tile_size: int = 1280,
        tile_overlap: int = 256,
        min_area: int = 8000,   # px²
        target_class: Optional[str] = None,
    ) -> None:
        """
        target_class:
          - None (по умолчанию) — принимать детекции любого класса.
            Безопасно когда модель обучена на одном классе с любым именем
            (так у Roboflow-модели {0: '0', 1: 'price tag'} реально работает класс 0).
          - "<имя класса>" — фильтр по имени; если совпадение не найдено,
            фильтр игнорируется и принимаются все классы.
        """
        self.confidence = confidence
        self.imgsz = imgsz
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.min_area = min_area
            
        self._model = self._load_model(model_path, device)

        self._target_idx: Optional[int] = None
        if target_class is not None:
            names = getattr(self._model, "names", {}) or {}
            for idx, name in names.items():
                if str(name).strip().lower().replace("_", " ") == target_class.lower():
                    self._target_idx = int(idx)
                    break

    def _load_model(self, model_path: str, device: str):
        from ultralytics import YOLO
        logger.info("trying to load YOLO model from %s", model_path)
        if os.path.exists(model_path):
            logger.info("YOLO model found")
        else:
            logger.info("YOLO model not found")
        return YOLO(model_path).to(device)

    def detect(self, image: np.ndarray) -> List[Detection]:
            h, w = image.shape[:2]
            # Тайлинг отключён: режет ценники на границах тайлов.
            # YOLO стабильно находит ценники на полном кадре (проверено debug_detector.py).
            detections = self._detect_tile(image, offset_x=0, offset_y=0)
            detections = _nms(detections)

            # Перекропать из исходного кадра с расширением на 5% по каждой стороне —
            # OCR теряет символы на границах bbox, нужен запас.
            for det in detections:
                x1, y1, x2, y2 = det.bbox
                bw, bh = x2 - x1, y2 - y1
                pad_x, pad_y = bw * 0.05, bh * 0.05
                x1i = max(0, int(x1 - pad_x))
                y1i = max(0, int(y1 - pad_y))
                x2i = min(w, int(x2 + pad_x))
                y2i = min(h, int(y2 + pad_y))
                det.crop = image[y1i:y2i, x1i:x2i].copy()
            return detections

    def _detect_tile(self, tile: np.ndarray, offset_x: int, offset_y: int) -> List[Detection]:
        results = self._model(
            tile, conf=self.confidence, imgsz=self.imgsz, verbose=False
        )[0]
        detections: List[Detection] = []
        for box in results.boxes:
            if self._target_idx is not None and int(box.cls[0]) != self._target_idx:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            if (x2 - x1) * (y2 - y1) < self.min_area:
                continue
            if max(x2 - x1, y2 - y1) < 110:
                continue
            gx1 = x1 + offset_x
            gy1 = y1 + offset_y
            gx2 = x2 + offset_x
            gy2 = y2 + offset_y
            detections.append(Detection(
                bbox=(gx1, gy1, gx2, gy2),
                confidence=float(box.conf[0]),
                crop=tile[int(y1):int(y2), int(x1):int(x2)].copy(),
            ))
        return detections
    
    def _detect_tiled(self, image: np.ndarray) -> List[Detection]:
        """FIX: тайлинг по обоим измерениям (X и Y)."""
        h, w = image.shape[:2]
        detections: List[Detection] = []
        step = self.tile_size - self.tile_overlap

        y = 0
        while y < h:
            y2 = min(y + self.tile_size, h)
            x = 0
            while x < w:
                x2 = min(x + self.tile_size, w)
                tile = image[y:y2, x:x2]
                detections.extend(self._detect_tile(tile, offset_x=x, offset_y=y))
                if x2 == w:
                    break
                x += step
            if y2 == h:
                break
            y += step
        return detections