"""Разбор OCR-текста на семантические поля ценника Ленты."""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional

import numpy as np

from .ocr import TextBlock

logger = logging.getLogger(__name__)

_ABSENT = "нет"

# --- Regex-паттерны ---
# FIX #13: более жёсткий паттерн цены — окружение не цифрами
_RE_PRICE = re.compile(r"(?<!\d)(\d{1,4}(?:[\s\u00a0]\d{3})*[.,]\d{2})(?!\d)")
_RE_BARCODE_RAW = re.compile(r"(?<!\d)(\d{13})(?!\d)")
# FIX #4: артикул — 12 цифр
_RE_SKU = re.compile(r"(?<!\d)(\d{12})(?!\d)")
# FIX #3: код зоны выкладки — 6 цифр или пара через дефис
_RE_CODE = re.compile(r"(?<!\d)(\d{6}(?:\s*-\s*\d{6})?)(?!\d)")
_RE_DATE = re.compile(r"(\d{2}[./\- ]\d{2}[./\- ]\d{4}(?:\s+\d{1,2}:\d{2})?)")
_RE_DISCOUNT = re.compile(r"(-\s*\d+\s*%)")
# Маркеры типа цены
_RE_CARD_MARKER = re.compile(r"(по\s*карт|с\s*карт|карт)", re.IGNORECASE)
# Символы выкладки: одиночные К или Ш (не часть слова)
_RE_SPECIAL_K = re.compile(r"(?<![А-ЯЁа-яёA-Za-z])К(?![А-ЯЁа-яёA-Za-z])")
_RE_SPECIAL_SH = re.compile(r"(?<![А-ЯЁа-яёA-Za-z])Ш(?![А-ЯЁа-яёA-Za-z])")


def normalize_price(raw: str) -> str:
    """Приводит цену к формату '4421,09': убирает пробелы, заменяет точку на запятую."""
    s = raw.replace(" ", "").replace("\u00a0", "")  # обычный и non-breaking space
    s = re.sub(r"[^\d.,]", "", s)
    if "." in s and "," not in s:
        s = s.replace(".", ",")
    elif "." in s and "," in s:
        # Формат "4.421,09" → убрать точку-разделитель тысяч
        s = s.replace(".", "")
    return s


def normalize_date(raw: str) -> str:
    """FIX #6: нормализация даты — OCR-артефакты, разделители."""
    s = raw.replace("O", "0").replace("o", "0")
    s = re.sub(r"[/\- ]", ".", s, count=2)  # только первые 2 разделителя в дате
    s = re.sub(r"\.{2,}", ".", s)
    return s.strip()


def normalize_discount(raw: str) -> str:
    """FIX #16: '-37%', '-37 %', '- 37%' → '-37%'"""
    s = raw.replace(" ", "").replace("\u00a0", "")
    return s


def validate_ean13(barcode: str) -> bool:
    """Проверка контрольной суммы EAN-13."""
    if not barcode or len(barcode) != 13 or not barcode.isdigit():
        return False
    digits = [int(c) for c in barcode]
    total = sum(d * (3 if i % 2 else 1) for i, d in enumerate(digits[:-1]))
    check = (10 - (total % 10)) % 10
    return check == digits[-1]


def _dominant_color_center(crop_bgr: np.ndarray) -> str:
    """Цвет ценника по центральной зоне (60% площади, без краёв)."""
    import cv2
    h, w = crop_bgr.shape[:2]
    margin_y = max(1, int(h * 0.20))
    margin_x = max(1, int(w * 0.20))
    center = crop_bgr[margin_y:h - margin_y, margin_x:w - margin_x]
    if center.size == 0:
        center = crop_bgr

    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]

    mask = sat > 60
    # FIX #12: порог по числу насыщенных пикселей, явное логирование
    if mask.sum() < 100:
        logger.debug("Низкая насыщенность кропа, цвет определяется ненадёжно")
        return "red"

    h_masked = hue[mask]
    red_px = ((h_masked <= 10) | (h_masked >= 160)).sum()
    yellow_px = ((h_masked >= 15) & (h_masked <= 40)).sum()
    return "yellow" if yellow_px > red_px else "red"


def _extract_special_symbol(blocks: List[TextBlock], crop_h: int, crop_w: int) -> str:
    """Ищет символ К или Ш в угловых ROI ценника."""
    corner_x = crop_w * 0.60
    corner_top_y = crop_h * 0.30
    corner_bot_y = crop_h * 0.70

    for block in blocks:
        x1, y1, x2, y2 = block.bbox
        in_corner = (x1 >= corner_x) and (y1 <= corner_top_y or y2 >= corner_bot_y)
        text = block.text.strip()
        if in_corner:
            if _RE_SPECIAL_K.search(text):
                return "К"
            if _RE_SPECIAL_SH.search(text):
                return "Ш"

    for block in blocks:
        if _RE_SPECIAL_K.search(block.text):
            return "К"
        if _RE_SPECIAL_SH.search(block.text):
            return "Ш"

    return _ABSENT


def _extract_product_name(blocks: List[TextBlock], crop_h: int) -> str:
    """FIX #11: склеивает блоки в верхней половине ценника."""
    candidates = []
    for b in sorted(blocks, key=lambda b: b.bbox[1]):
        x1, y1, x2, y2 = b.bbox
        if crop_h > 0 and y1 > crop_h * 0.55:
            break
        text = b.text.strip()
        if len(text) < 4:
            continue
        if _RE_PRICE.search(text) or _RE_BARCODE_RAW.search(text):
            continue
        if _RE_DATE.search(text) or _RE_SKU.search(text):
            continue
        candidates.append(text)

    return " ".join(candidates).strip()


def _classify_prices(blocks: List[TextBlock]) -> Dict[str, str]:
    """FIX #2: семантическая привязка цен к полям по маркерам и высоте шрифта."""
    result = {"price_default": "", "price_card": "", "price_discount": _ABSENT}

    price_blocks = []
    for b in blocks:
        m = _RE_PRICE.search(b.text)
        if m:
            x1, y1, x2, y2 = b.bbox
            price_blocks.append({
                "price": normalize_price(m.group(1)),
                "bbox": b.bbox,
                "height": y2 - y1,
                "block": b,
            })

    if not price_blocks:
        return result

    # Ищем маркер "по карте" возле каждой цены
    for pb in price_blocks:
        x1, y1, x2, y2 = pb["bbox"]
        is_card = False
        for marker_block in blocks:
            mx1, my1, mx2, my2 = marker_block.bbox
            vertical_dist = min(abs(my1 - y2), abs(my2 - y1))
            if vertical_dist < pb["height"] * 1.5 and _RE_CARD_MARKER.search(marker_block.text):
                is_card = True
                break
        pb["is_card"] = is_card

    card_prices = sorted([p for p in price_blocks if p["is_card"]], key=lambda p: p["height"], reverse=True)
    non_card = sorted([p for p in price_blocks if not p["is_card"]], key=lambda p: p["height"], reverse=True)

    if non_card:
        result["price_default"] = non_card[0]["price"]
    if card_prices:
        result["price_card"] = card_prices[0]["price"]
    elif len(non_card) >= 2:
        result["price_card"] = non_card[1]["price"]

    return result


def _extract_additional_info(
    blocks: List[TextBlock],
    product_name: str,
    result: Dict[str, str],
) -> str:
    """FIX #5: короткие текстовые блоки, не относящиеся к данным."""
    short_info = []
    used_texts = {product_name}
    for block in blocks:
        text = block.text.strip()
        if not text or len(text) < 3 or len(text) > 25:
            continue
        if text in used_texts:
            continue
        if _RE_PRICE.search(text) or _RE_BARCODE_RAW.search(text):
            continue
        if _RE_DATE.search(text) or _RE_SKU.search(text) or _RE_CODE.search(text):
            continue
        if _RE_DISCOUNT.search(text):
            continue
        # Пропускаем одиночные символы К/Ш
        if text in ("К", "Ш"):
            continue
        # Пропускаем маркеры "по карте"
        if _RE_CARD_MARKER.search(text):
            continue
        short_info.append(text)
        if len(short_info) >= 2:
            break

    return " ".join(short_info) if short_info else _ABSENT


class FieldParser:
    """Преобразует список TextBlock + crop в словарь полей ценника."""

    def parse(self, blocks: List[TextBlock], crop_bgr: Optional[np.ndarray] = None) -> Dict[str, str]:
        full_text = " ".join(b.text for b in blocks)

        h = crop_bgr.shape[0] if crop_bgr is not None else 0
        w = crop_bgr.shape[1] if crop_bgr is not None else 0

        result: Dict[str, str] = {
            "product_name":    "",
            "price_default":   "",
            "price_card":      "",
            "price_discount":  _ABSENT,
            "barcode":         "",
            "discount_amount": _ABSENT,
            "id_sku":          "",
            "print_datetime":  "",
            "code":            _ABSENT,
            "additional_info": _ABSENT,
            "color":           "red",
            "special_symbols": _ABSENT,
        }

        # --- Цвет ---
        if crop_bgr is not None:
            result["color"] = _dominant_color_center(crop_bgr)

        # --- FIX #2: Цены с семантической привязкой ---
        prices = _classify_prices(blocks)
        result["price_default"] = prices["price_default"]
        result["price_card"] = prices["price_card"]
        result["price_discount"] = prices["price_discount"]

        # --- Штрихкод EAN-13 с валидацией ---
        for candidate in _RE_BARCODE_RAW.findall(full_text):
            if validate_ean13(candidate):
                result["barcode"] = candidate
                break

        # --- FIX #4: Артикул (12 цифр, не совпадающий с началом штрихкода) ---
        barcode_prefix = result["barcode"][:12] if result["barcode"] else ""
        for candidate in _RE_SKU.findall(full_text):
            if candidate != barcode_prefix:
                result["id_sku"] = candidate
                break

        # --- FIX #3: Код зоны выкладки ---
        codes = _RE_CODE.findall(full_text)
        if codes:
            result["code"] = codes[0].replace(" ", "")

        # --- Скидка с нормализацией ---
        discounts = _RE_DISCOUNT.findall(full_text)
        if discounts:
            result["discount_amount"] = normalize_discount(discounts[0])

        # --- FIX #6: Дата с нормализацией ---
        dates = _RE_DATE.findall(full_text)
        if dates:
            result["print_datetime"] = normalize_date(dates[0])

        # --- FIX #11: Наименование товара (склейка блоков) ---
        result["product_name"] = _extract_product_name(blocks, h)

        # --- Символ выкладки (К/Ш) ---
        result["special_symbols"] = _extract_special_symbol(blocks, h, w)

        # --- FIX #5: Дополнительная информация ---
        result["additional_info"] = _extract_additional_info(
            blocks, result["product_name"], result
        )

        return result