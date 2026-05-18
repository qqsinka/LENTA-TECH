"""Декодирование QR-кода с ценника и парсинг полей Ленты.

Трёхуровневая логика значений:
  QR не обнаружен на изображении         → все поля = "нет"
  QR обнаружен, но не декодирован        → все поля = ""
  QR декодирован, поле есть в payload    → значение
  QR декодирован, поля нет в payload     → "нет"
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np


# Маппинг коротких / длинных ключей QR-строки Ленты → имена колонок CSV
_QR_FIELD_MAP: Dict[str, str] = {
    "barcode": "qr_code_barcode",    "b":    "qr_code_barcode",
    "price1":  "price1_qr",         "p1":   "price1_qr",
    "price2":  "price2_qr",         "p2":   "price2_qr",
    "price3":  "price3_qr",         "p3":   "price3_qr",
    "price4":  "price4_qr",         "p4":   "price4_qr",
    "wholesalelevel1count": "wholesale_level_1_count", "wl1c": "wholesale_level_1_count",
    "wholesalelevel1price": "wholesale_level_1_price", "wl1p": "wholesale_level_1_price",
    "wholesalelevel2count": "wholesale_level_2_count", "wl2c": "wholesale_level_2_count",
    "wholesalelevel2price": "wholesale_level_2_price", "wl2p": "wholesale_level_2_price",
    "actionprice": "action_price_qr", "ap":  "action_price_qr",
    "actioncode":  "action_code_qr",  "ac":  "action_code_qr",
}

_QR_COLUMNS = [
    "qr_code_barcode", "price1_qr", "price2_qr", "price3_qr", "price4_qr",
    "wholesale_level_1_count", "wholesale_level_1_price",
    "wholesale_level_2_count", "wholesale_level_2_price",
    "action_price_qr", "action_code_qr",
]

_ABSENT = "нет"


def absent_qr_result() -> Dict[str, str]:
    """QR-кода физически нет на ценнике."""
    return {col: _ABSENT for col in _QR_COLUMNS}


def empty_qr_result() -> Dict[str, str]:
    """QR-код есть, но не удалось декодировать."""
    return {col: "" for col in _QR_COLUMNS}


def _filled_qr_result(parsed: Dict[str, str]) -> Dict[str, str]:
    """QR декодирован: поле есть → значение, поля нет → 'нет'."""
    return {col: parsed.get(col, _ABSENT) for col in _QR_COLUMNS}


def _parse_qr_data(raw: str) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    try:
        qs = parse_qs(urlparse(raw).query, keep_blank_values=True)
        for k, v in qs.items():
            mapped = _QR_FIELD_MAP.get(k.lower())
            if mapped:
                parsed[mapped] = v[0]
    except Exception:
        pass

    if not parsed:
        for pair in re.split(r"[&?]", raw):
            if "=" in pair:
                k, _, v = pair.partition("=")
                mapped = _QR_FIELD_MAP.get(k.strip().lower())
                if mapped:
                    parsed[mapped] = v.strip()
    return parsed


class QRDecoder:
    def __init__(self) -> None:
        self._cv_detector = cv2.QRCodeDetector()

    def decode(self, image: np.ndarray) -> Dict[str, str]:
        """
        Возвращает dict согласно трёхуровневой логике:
        - QR не найден визуально    → absent_qr_result() (все "нет")
        - QR найден, не декодирован → empty_qr_result() (все "")
        - QR декодирован            → _filled_qr_result() ("нет" для отсутствующих полей)
        """
        # FIX #15: upscale маленьких кропов перед декодированием
        if image.shape[0] < 200 or image.shape[1] < 200:
            image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        raw, qr_found = self._try_decode(image)

        if not qr_found:
            return absent_qr_result()

        if raw is None:
            return empty_qr_result()

        parsed = _parse_qr_data(raw)
        return _filled_qr_result(parsed)

    def _try_decode(self, image: np.ndarray) -> Tuple[Optional[str], bool]:
        """Возвращает (raw_string_or_None, qr_was_visually_found)."""
        result = self._try_pyzbar(image)
        if result is not None:
            return result
        return self._try_opencv(image)

    @staticmethod
    def _try_pyzbar(image: np.ndarray) -> Optional[Tuple[Optional[str], bool]]:
        import logging
        log = logging.getLogger(__name__)
        try:
            from pyzbar.pyzbar import decode as pyzbar_decode
        except (ImportError, FileNotFoundError, OSError):
            log.error("pyzbar не установлен или libzbar0 отсутствует в системе")
            return None

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            codes = pyzbar_decode(gray)
            if not codes:
                return None
            data = codes[0].data.decode("utf-8", errors="ignore")
            return (data if data else None, True)
        except Exception as e:
            log.warning("pyzbar упал: %s", e)
            return None

    def _try_opencv(self, image: np.ndarray) -> Tuple[Optional[str], bool]:
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # detectAndDecodeMulti возвращает (retval, decoded_info, points, straight_codes)
            retval, decoded_info, points, _ = self._cv_detector.detectAndDecodeMulti(gray)
            if not retval or points is None or len(points) == 0:
                return None, False   # QR не обнаружен
            raw = decoded_info[0] if decoded_info else ""
            return (raw if raw else None, True)
        except Exception:
            return None, False
