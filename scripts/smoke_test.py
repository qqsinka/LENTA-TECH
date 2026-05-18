#!/usr/bin/env python3
"""
Этап 1: автоматический smoke-test пайплайна.

Проверяет end-to-end прохождение без ошибок и валидирует структуру CSV.

Использование:
  python scripts/smoke_test.py --video path/to/43_15.mp4 [--gt path/to/43_15.csv]
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

# Ожидаемые константы
_EXPECTED_COLUMNS = [
    "filename", "product_name", "price_default", "price_card", "price_discount",
    "barcode", "discount_amount", "id_sku", "print_datetime", "code",
    "additional_info", "color", "special_symbols", "frame_timestamp",
    "x_min", "y_min", "x_max", "y_max",
    "qr_code_barcode", "price1_qr", "price2_qr", "price3_qr", "price4_qr",
    "wholesale_level_1_count", "wholesale_level_1_price",
    "wholesale_level_2_count", "wholesale_level_2_price",
    "action_price_qr", "action_code_qr",
]

_VALID_COLORS = {"red", "yellow"}
_VALID_SPECIAL = {"К", "Ш", "нет"}

_PASS = "✓"
_FAIL = "✗"


def check(label: str, condition: bool, detail: str = "") -> bool:
    status = _PASS if condition else _FAIL
    msg = f"  {status}  {label}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    return condition


def run_smoke_test(video_path: str, gt_path: str | None, device: str) -> bool:
    from src.pipeline import PriceTagPipeline

    print(f"\n=== Smoke-test: {os.path.basename(video_path)} ===\n")

    # ── 1. Запуск пайплайна ────────────────────────────────────────────────
    print("[1/4] Запуск пайплайна…")
    pipeline = PriceTagPipeline(device=device, stride_ms=200)  # stride=200 для скорости
    try:
        df = pipeline.process(video_path)
        print(f"       Пайплайн завершён. Строк в DataFrame: {len(df)}")
    except Exception as exc:
        print(f"  {_FAIL}  Пайплайн упал с исключением: {exc}")
        import traceback; traceback.print_exc()
        return False

    # ── 2. Структура CSV ──────────────────────────────────────────────────
    print("\n[2/4] Проверка структуры CSV…")
    passed = []
    passed.append(check(
        "29 колонок",
        len(df.columns) == 29,
        f"найдено {len(df.columns)}"
    ))
    passed.append(check(
        "Порядок колонок совпадает",
        list(df.columns) == _EXPECTED_COLUMNS,
        "" if list(df.columns) == _EXPECTED_COLUMNS else f"первое расхождение: {next((c for c, e in zip(df.columns, _EXPECTED_COLUMNS) if c != e), 'N/A')}"
    ))
    passed.append(check(
        "Хотя бы один ценник детектирован",
        len(df) > 0,
        f"строк: {len(df)}"
    ))

    if len(df) == 0:
        print("\n  ⚠  DataFrame пуст — дальнейшие проверки пропущены")
        return False

    # ── 3. Типы и значения полей ──────────────────────────────────────────
    print("\n[3/4] Проверка значений полей…")

    # Координаты — float, не int
    for col in ("x_min", "y_min", "x_max", "y_max"):
        vals = df[col].dropna()
        is_float = vals.apply(lambda v: isinstance(v, float)).all()
        passed.append(check(
            f"{col} — float",
            is_float,
            "" if is_float else f"примеры: {vals.head(3).tolist()}"
        ))

    # Нет None / NaN в QR-полях (должно быть "" или "нет" или значение)
    qr_cols = [c for c in _EXPECTED_COLUMNS if c.endswith("_qr") or c == "qr_code_barcode"]
    for col in qr_cols:
        has_null = df[col].isnull().any()
        passed.append(check(
            f"{col} — без NaN",
            not has_null,
            f"NaN в {df[col].isnull().sum()} строках" if has_null else ""
        ))

    # color — только "red" / "yellow"
    bad_colors = df["color"][~df["color"].isin(_VALID_COLORS)]
    passed.append(check(
        "color — только red/yellow",
        len(bad_colors) == 0,
        f"чужие: {bad_colors.unique().tolist()}" if len(bad_colors) else ""
    ))

    # special_symbols — только "К" / "Ш" / "нет"
    bad_sym = df["special_symbols"][~df["special_symbols"].isin(_VALID_SPECIAL)]
    passed.append(check(
        "special_symbols — только К/Ш/нет",
        len(bad_sym) == 0,
        f"чужие: {bad_sym.unique().tolist()}" if len(bad_sym) else ""
    ))

    # frame_timestamp — числа, не строки
    passed.append(check(
        "frame_timestamp — числовой",
        pd.to_numeric(df["frame_timestamp"], errors="coerce").notnull().all()
    ))

    # price_default — либо пусто, либо формат "NNN,NN"
    import re
    price_pattern = re.compile(r"^\d+,\d{2}$")
    bad_prices = df["price_default"].dropna()
    bad_prices = bad_prices[bad_prices != ""]
    bad_prices = bad_prices[~bad_prices.apply(lambda v: bool(price_pattern.match(str(v))))]
    passed.append(check(
        "price_default — формат NNN,NN",
        len(bad_prices) == 0,
        f"кривые: {bad_prices.head(5).tolist()}" if len(bad_prices) else ""
    ))

    # barcode — либо пусто, либо 13 цифр
    from src.pipeline.parser import validate_ean13
    bad_bc = df["barcode"][
        (df["barcode"] != "") &
        (~df["barcode"].apply(lambda v: validate_ean13(str(v))))
    ]
    passed.append(check(
        "barcode — EAN-13 или пусто",
        len(bad_bc) == 0,
        f"невалидных: {len(bad_bc)}, примеры: {bad_bc.head(3).tolist()}" if len(bad_bc) else ""
    ))

    # ── 4. Сравнение с GT (опционально) ──────────────────────────────────
    if gt_path:
        print("\n[4/4] Сравнение с ground-truth…")
        try:
            from src.utils.metrics import evaluate
            gt_df = pd.read_csv(gt_path)
            report = evaluate(df, gt_df)
            print(f"       Совпадений по barcode: {report['matched_tags']} / {report['total_gt_tags']}")
            print(f"       Метрика ≥80%:           {report['score_80pct']:.1%}")
            print(f"       Средняя точность:       {report['mean_accuracy']:.1%}")
        except Exception as exc:
            print(f"  ⚠  Не удалось посчитать GT-метрику: {exc}")
    else:
        print("\n[4/4] GT-CSV не передан — метрика пропущена (--gt path/to.csv)")

    # ── Итог ───────────────────────────────────────────────────────────────
    total = len(passed)
    ok = sum(passed)
    print(f"\n{'─'*40}")
    print(f"Итог: {ok}/{total} проверок прошли")
    if ok == total:
        print("✅  Smoke-test PASSED\n")
    else:
        print("❌  Smoke-test FAILED — исправьте проблемы перед следующим этапом\n")
    return ok == total


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test пайплайна Lenta Price Tag Reader")
    parser.add_argument("--video", required=True, help="Путь к MP4-видео для тестирования")
    parser.add_argument("--gt", default=None, help="(Опционально) Ground-truth CSV для оценки метрики")
    parser.add_argument("--device", default="cpu", help="cpu / cuda / mps")
    args = parser.parse_args()

    ok = run_smoke_test(args.video, args.gt, args.device)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
