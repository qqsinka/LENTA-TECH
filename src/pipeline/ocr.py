"""OCR-обёртка над EasyOCR с авто-определением правильной ориентации кропа."""

from __future__ import annotations

import contextlib
import io
import logging
from dataclasses import dataclass
import os
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class TextBlock:
    text: str
    confidence: float
    bbox: tuple  # x1, y1, x2, y2 в системе координат crop'а


_MIN_SIDE_PX = 900
_MIN_AVG_CONF = 0.30


class OCREngine:
    _instance: Optional["OCREngine"] = None

    def __init__(self, lang: str = "ru") -> None:
        self._ocr = self._load(lang)

    @classmethod
    def get_instance(cls, lang: str = "ru") -> "OCREngine":
        if cls._instance is None:
            cls._instance = cls(lang=lang)
        return cls._instance

    @staticmethod
    def _load(lang: str):
        import easyocr

        langs = ["ru", "en"] if lang == "ru" else [lang]
        return easyocr.Reader(langs, gpu=False, verbose=False, detect_network="craft")

    def read(self, image: np.ndarray) -> List[TextBlock]:
        if image is None or image.size == 0:
            return []

        prepared = self._upscale_if_small(image)

        best_blocks: List[TextBlock] = []
        best_score = -1.0
        best_rotation = 0
        h0, w0 = prepared.shape[:2]

        for rotation in (0, 90, 180, 270):
            rotated = self._rotate(prepared, rotation)
            try:
                raw = self._ocr.readtext(rotated, detail=1)
            except Exception as exc:
                logger.warning("EasyOCR упал на ориентации %d: %s", rotation, exc)
                continue
            if not raw:
                continue

            score = sum(
                float(conf) * len(str(text).strip())
                for _, text, conf in raw
            )

            if score > best_score:
                best_score = score
                best_rotation = rotation
                best_blocks = self._to_blocks(raw, rotation, w0, h0)

        if best_score <= 0 or not best_blocks:
            return []

        logger.debug("OCR rotation=%d, score=%.2f, blocks=%d",
                     best_rotation, best_score, len(best_blocks))
        return best_blocks

    @staticmethod
    def _upscale_if_small(image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        short_side = min(h, w)
        if short_side >= _MIN_SIDE_PX:
            return image
        scale = _MIN_SIDE_PX / short_side
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _rotate(image: np.ndarray, angle: int) -> np.ndarray:
        if angle == 0:
            return image
        if angle == 90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        if angle == 180:
            return cv2.rotate(image, cv2.ROTATE_180)
        if angle == 270:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return image

    @staticmethod
    def _to_blocks(raw: list, rotation: int, orig_w: int, orig_h: int) -> List[TextBlock]:
        blocks: List[TextBlock] = []
        for pts, text, conf in raw:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x1, y1 = min(xs), min(ys)
            x2, y2 = max(xs), max(ys)

            if rotation == 0:
                rx1, ry1, rx2, ry2 = x1, y1, x2, y2
            elif rotation == 90:
                rx1, ry1 = orig_h - y2, x1
                rx2, ry2 = orig_h - y1, x2
            elif rotation == 180:
                rx1, ry1 = orig_w - x2, orig_h - y2
                rx2, ry2 = orig_w - x1, orig_h - y1
            elif rotation == 270:
                rx1, ry1 = y1, orig_w - x2
                rx2, ry2 = y2, orig_w - x1
            else:
                rx1, ry1, rx2, ry2 = x1, y1, x2, y2

            blocks.append(TextBlock(
                text=str(text),
                confidence=float(conf),
                bbox=(float(rx1), float(ry1), float(rx2), float(ry2)),
            ))
        return blocks