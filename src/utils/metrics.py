"""Оценка качества распознавания относительно ground-truth CSV."""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd


_EVAL_FIELDS = [
    "product_name", "price_default", "price_card", "price_discount",
    "barcode", "discount_amount", "id_sku", "print_datetime",
    "code", "additional_info", "color", "special_symbols",
    "qr_code_barcode", "price1_qr", "price2_qr", "price3_qr", "price4_qr",
    "wholesale_level_1_count", "wholesale_level_1_price",
    "wholesale_level_2_count", "wholesale_level_2_price",
    "action_price_qr", "action_code_qr",
]

# Поля, для которых используем нечёткое сравнение (Levenshtein)
# product_name часто разбивается OCR на части — точное совпадение нереалистично
_FUZZY_FIELDS = {"product_name"}
_FUZZY_THRESHOLD = 0.70   # similarity ≥ 70% считается совпадением

_ABSENT = "нет"


def _normalize(value) -> str:
    return str(value).strip().lower().replace("  ", " ").replace(",", ".")


def _similarity(a: str, b: str) -> float:
    """Нормализованное расстояние Левенштейна: 1.0 = идентично."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    try:
        # python-Levenshtein если установлен — быстрее
        from Levenshtein import ratio
        return ratio(a, b)
    except ImportError:
        pass
    # Встроенная реализация через difflib
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b).ratio()


def _fields_match(col: str, pred_val: str, gt_val: str) -> bool:
    if col in _FUZZY_FIELDS:
        return _similarity(pred_val, gt_val) >= _FUZZY_THRESHOLD
    return pred_val == gt_val


def tag_accuracy(pred_row: pd.Series, gt_row: pd.Series) -> float:
    """Точность по одному ценнику: correct_fields / present_fields."""
    present = correct = 0
    for col in _EVAL_FIELDS:
        gt_val = _normalize(gt_row.get(col, ""))
        if gt_val == _normalize(_ABSENT) or gt_val == "":
            continue
        present += 1
        pred_val = _normalize(pred_row.get(col, ""))
        if _fields_match(col, pred_val, gt_val):
            correct += 1
    return correct / present if present > 0 else 0.0


def per_field_accuracy(
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    matched_pairs: List[tuple],
) -> Dict[str, float]:
    """Точность по каждому полю отдельно (для error analysis)."""
    field_stats: Dict[str, list] = {col: [] for col in _EVAL_FIELDS}

    for pred_idx, gt_idx in matched_pairs:
        pred_row = pred_df.iloc[pred_idx]
        gt_row   = gt_df.iloc[gt_idx]
        for col in _EVAL_FIELDS:
            gt_val = _normalize(gt_row.get(col, ""))
            if gt_val == _normalize(_ABSENT) or gt_val == "":
                continue
            pred_val = _normalize(pred_row.get(col, ""))
            field_stats[col].append(int(_fields_match(col, pred_val, gt_val)))

    return {
        col: (sum(vals) / len(vals) if vals else float("nan"))
        for col, vals in field_stats.items()
    }


def evaluate(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> Dict:
    """
    Основная метрика: доля ценников с accuracy >= 0.80.
    Матчинг: сначала по barcode, потом по qr_code_barcode для ценников без barcode.
    """
    per_tag: List[float] = []
    matched_pairs: List[tuple] = []
    unmatched_gt = 0

    for gt_idx, gt_row in gt_df.iterrows():
        # Попытка 1: матч по barcode
        barcode = str(gt_row.get("barcode", "")).strip()
        match: Optional[pd.DataFrame] = None

        if barcode and barcode != _ABSENT and barcode.isdigit():
            m = pred_df[pred_df["barcode"].astype(str).str.strip() == barcode]
            if not m.empty:
                match = m

        # Попытка 2: матч по qr_code_barcode
        if match is None:
            qr_bc = str(gt_row.get("qr_code_barcode", "")).strip()
            if qr_bc and qr_bc != _ABSENT and qr_bc.isdigit():
                m = pred_df[pred_df["qr_code_barcode"].astype(str).str.strip() == qr_bc]
                if not m.empty:
                    match = m

        if match is None and (not barcode or barcode == _ABSENT):
            unmatched_gt += 1
            continue

        if match is None or match.empty:
            per_tag.append(0.0)
        else:
            pred_idx = match.index[0]
            acc = tag_accuracy(match.iloc[0], gt_row)
            per_tag.append(acc)
            matched_pairs.append((pred_df.index.get_loc(pred_idx), int(gt_idx)))

    total = len(per_tag)
    above_80 = sum(1 for a in per_tag if a >= 0.80)

    field_acc = per_field_accuracy(pred_df, gt_df, matched_pairs) if matched_pairs else {}

    return {
        "total_gt_tags":    len(gt_df),
        "matched_tags":     total,
        "unmatched_gt":     unmatched_gt,
        "score_80pct":      above_80 / total if total > 0 else 0.0,
        "mean_accuracy":    sum(per_tag) / total if total > 0 else 0.0,
        "per_tag_accuracy": per_tag,
        "per_field_accuracy": field_acc,
    }
