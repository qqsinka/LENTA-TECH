#!/usr/bin/env python3
"""Оценка качества: сравнение предсказанного CSV с ground-truth.

Использование:
  python scripts/evaluate.py --video path/to/video.mp4 --ground-truth path/to/gt.csv
  python scripts/evaluate.py --pred results.csv --ground-truth path/to/gt.csv  # если CSV уже есть
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка качества распознавания ценников")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="Путь к видео (запустит пайплайн)")
    source.add_argument("--pred",  help="Готовый CSV с предсказаниями (пропускает запуск пайплайна)")
    parser.add_argument("--ground-truth", required=True, help="Ground-truth CSV")
    parser.add_argument("--output", default="reports/eval_report.json", help="Файл с отчётом")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", default="yolo11n.pt")
    args = parser.parse_args()

    import pandas as pd
    from src.utils.metrics import evaluate

    # ── Получить предсказания ──────────────────────────────────────────────
    if args.pred:
        print(f"Читаю предсказания: {args.pred}")
        pred_df = pd.read_csv(args.pred)
    else:
        from src.pipeline import PriceTagPipeline
        print(f"Запуск пайплайна на: {args.video}")
        pipeline = PriceTagPipeline(yolo_model=args.model, device=args.device)
        pred_df = pipeline.process(args.video)
        # Сохранить промежуточный результат
        pred_csv = args.output.replace(".json", "_predictions.csv")
        pred_df.to_csv(pred_csv, index=False, encoding="utf-8-sig")
        print(f"Предсказания сохранены: {pred_csv}")

    gt_df = pd.read_csv(args.ground_truth)
    print(f"GT: {len(gt_df)} ценников | Предсказано: {len(pred_df)} ценников\n")

    report = evaluate(pred_df, gt_df)

    # ── Вывод результатов ─────────────────────────────────────────────────
    print("=" * 50)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ")
    print("=" * 50)
    print(f"Всего ценников в GT:         {report['total_gt_tags']}")
    print(f"Матчей по barcode/qr:        {report['matched_tags']}")
    print(f"Без barcode в GT (пропущено):{report['unmatched_gt']}")
    print()
    print(f"** Финальная метрика (>=80%):  {report['score_80pct']:.1%}")
    print(f"   Средняя точность:           {report['mean_accuracy']:.1%}")
    print()

    # Гистограмма точности
    buckets = [0, 0, 0, 0, 0]  # 0-20%, 20-40%, 40-60%, 60-80%, 80-100%
    for acc in report["per_tag_accuracy"]:
        idx = min(int(acc * 5), 4)
        buckets[idx] += 1
    print("Распределение accuracy по ценникам:")
    labels = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    for label, cnt in zip(labels, buckets):
        bar = "█" * cnt
        print(f"  {label}: {bar} {cnt}")
    print()

    # Per-field точность
    if report.get("per_field_accuracy"):
        print("Точность по полям:")
        field_acc = report["per_field_accuracy"]
        # Сортируем по точности (худшие сначала)
        sorted_fields = sorted(
            field_acc.items(),
            key=lambda x: x[1] if x[1] == x[1] else -1  # NaN в конец
        )
        for field, acc in sorted_fields:
            if acc != acc:  # NaN (поле не встречалось в GT)
                continue
            bar = "█" * int(acc * 20)
            print(f"  {field:<30} {acc:5.1%}  {bar}")

    print()
    print("=" * 50)

    # ── Сохранить отчёт ───────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # per_tag_accuracy может быть большим — сохраняем без него в JSON для читаемости
    report_to_save = {k: v for k, v in report.items() if k != "per_tag_accuracy"}
    report_to_save["per_tag_accuracy_summary"] = {
        "min":    min(report["per_tag_accuracy"]) if report["per_tag_accuracy"] else None,
        "max":    max(report["per_tag_accuracy"]) if report["per_tag_accuracy"] else None,
        "buckets": dict(zip(labels, buckets)),
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report_to_save, f, ensure_ascii=False, indent=2)
    print(f"Отчёт сохранён: {args.output}")


if __name__ == "__main__":
    main()
