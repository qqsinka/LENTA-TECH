"""Утилиты предобработки изображений для OCR.

Применяются к кропу ценника (не к полному кадру).
"""

from __future__ import annotations

import cv2
import numpy as np

import logging

logger = logging.getLogger(__name__)


logger.info("before create clahe")
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def enhance_crop(crop: np.ndarray) -> np.ndarray:
    """CLAHE + лёгкое повышение резкости на кропе ценника перед OCR."""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = _CLAHE.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    # Лёгкий unsharp mask для повышения чёткости текста
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
    sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
    return sharpened


def dewarp_crop(crop: np.ndarray) -> np.ndarray:
    """
    Попытка перспективной коррекции ценника по найденному прямоугольному контуру.
    Если надёжный контур не найден — возвращает исходный кроп без изменений.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return crop

    largest = max(contours, key=cv2.contourArea)
    hull_area = cv2.contourArea(cv2.convexHull(largest))
    crop_area = crop.shape[0] * crop.shape[1]

    # Применяем только если контур занимает ≥ 50% площади кропа
    if hull_area < crop_area * 0.5:
        return crop

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.04 * peri, True)
    if len(approx) != 4:
        return crop

    pts = approx.reshape(4, 2).astype(np.float32)
    # Упорядочиваем: top-left, top-right, bottom-right, bottom-left
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    ordered = np.array([
        pts[np.argmin(s)],
        pts[np.argmin(diff)],
        pts[np.argmax(s)],
        pts[np.argmax(diff)],
    ], dtype=np.float32)

    h, w = crop.shape[:2]
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ordered, dst)
    return cv2.warpPerspective(crop, M, (w, h))


def prepare_for_ocr(crop: np.ndarray) -> np.ndarray:
    """Предобработка кропа перед OCR: CLAHE + лёгкая резкость. Dewarp отключён."""
    return enhance_crop(crop)
