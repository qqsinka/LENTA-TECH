#!/usr/bin/env python3
"""CLI для обработки одного видео: python scripts/process_video.py <video> [--output results.csv]"""

import argparse
import sys
import os
import time
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Lenta Price Tag Reader — CLI")
    parser.add_argument("video", help="Путь к MP4-видео")
    parser.add_argument("--output", "-o", default="results.csv", help="Путь к выходному CSV")
    parser.add_argument("--device", default="cpu", help="cpu / cuda / mps")
    parser.add_argument("--model", default="yolo11n.pt", help="Путь к весам YOLO")
    parser.add_argument("--stride", type=int, default=100, help="Stride кадров (мс)")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence детектора")
    args = parser.parse_args()

    # ── Стартовый лог ──────────────────────────────────────────────
    print()
    print("=" * 55)
    print("  Lenta Price Tag Reader")
    print("=" * 55)
    print(f"  Видео    : {args.video}")
    print(f"  Модель   : {args.model}")
    print(f"  Устройство: {args.device}")
    print(f"  Stride   : {args.stride} мс")
    print(f"  Conf     : {args.conf}")
    print(f"  Выход    : {args.output}")
    print("=" * 55)
    print()

    # Проверка что модель существует
    if not os.path.exists(args.model):
        logger.warning("Файл модели не найден: %s — будет использована стандартная YOLO", args.model)
    else:
        logger.info("Модель найдена: %s (%.1f MB)", args.model, os.path.getsize(args.model) / 1024 / 1024)

    from src.pipeline import PriceTagPipeline

    logger.info("Загрузка модели...")
    t0 = time.time()

    pipeline = PriceTagPipeline(
        yolo_model=args.model,
        device=args.device,
        stride_ms=args.stride,
        detector_conf=args.conf,
    )
    logger.info("Модель загружена за %.1f сек", time.time() - t0)

    # Прогресс-колбэк
    last_pct = [-1]
    def progress_cb(done: int, total: int):
        pct = int(done / total * 100)
        if pct != last_pct[0] and pct % 5 == 0:
            elapsed = time.time() - t0
            logger.info("Прогресс: %d%% (%d / %d кадров) — %.0f сек", pct, done, total, elapsed)
            last_pct[0] = pct

    logger.info("Начало обработки видео...")
    t1 = time.time()

    df = pipeline.process(args.video, progress_cb=progress_cb)

    elapsed = time.time() - t1
    logger.info("Обработка завершена за %.1f сек", elapsed)

    print()
    print("=" * 55)
    print(f"  Найдено ценников : {len(df)}")
    print(f"  Время обработки  : {elapsed:.1f} сек")

    if len(df) > 0:
        filled = {
            col: df[col].replace("", None).replace("нет", None).notna().sum()
            for col in ["product_name", "price_default", "price_card", "barcode", "id_sku", "qr_code_barcode"]
        }
        print()
        print("  Заполненность полей:")
        for col, cnt in filled.items():
            pct = int(cnt / len(df) * 100)
            bar = "█" * (pct // 10) + "░" * (10 - pct // 10)
            print(f"    {col:<20} {bar} {pct:3d}%")

    print("=" * 55)
    print()

    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    logger.info("Сохранено: %s (%d строк)", args.output, len(df))


if __name__ == "__main__":
    main()