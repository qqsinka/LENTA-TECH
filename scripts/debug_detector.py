#!/usr/bin/env python3
"""
Диагностика детектора: берёт несколько кадров из видео,
прогоняет YOLO напрямую и печатает что находит.

Использование:
  python scripts/debug_detector.py --video "...43_15.mp4"
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default="models/lenta_yolo.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--n-frames", type=int, default=5, help="Сколько кадров проверить")
    parser.add_argument("--save-dir", default="debug_frames")
    args = parser.parse_args()

    import cv2
    from ultralytics import YOLO

    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)

    # --- 1. Информация о модели ---
    print(f"\n=== Загрузка модели: {args.model} ===")
    model = YOLO(args.model)
    print(f"Task:    {model.task}")
    print(f"Классы:  {model.names}")
    print(f"Параметры модели: {sum(p.numel() for p in model.model.parameters()):,}")

    # --- 2. Информация о видео ---
    print(f"\n=== Видео: {args.video} ===")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"❌ Не удалось открыть видео")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"FPS:        {fps:.1f}")
    print(f"Всего кадров: {n_frames}")
    print(f"Разрешение:  {w}×{h}")
    duration_s = n_frames / fps if fps else 0
    print(f"Длительность: {duration_s:.1f}s")

    # --- 3. Прогон по нескольким кадрам ---
    print(f"\n=== Прогон по {args.n_frames} кадрам ===")
    step = max(1, n_frames // (args.n_frames + 1))

    total_detections = 0
    for i in range(1, args.n_frames + 1):
        frame_idx = step * i
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            print(f"  Кадр {frame_idx}: не удалось прочитать")
            continue

        # Бьём изображение если оно больше 1280 — иначе YOLO ресайзит
        # и теряет мелкие детали
        results = model(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]

        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            print(f"  Кадр {frame_idx}: 0 детекций")
            continue

        # Распределение по классам
        classes = boxes.cls.cpu().numpy().astype(int)
        confs   = boxes.conf.cpu().numpy()

        from collections import Counter
        class_counts = Counter(int(c) for c in classes)
        cls_str = ", ".join(
            f"{model.names.get(c, '?')}: {n}"
            for c, n in class_counts.items()
        )

        print(f"  Кадр {frame_idx}: {len(boxes)} детекций ({cls_str}), "
              f"conf min/max: {confs.min():.2f}/{confs.max():.2f}")
        total_detections += len(boxes)

        # Сохранить аннотированный кадр
        annotated = results.plot()
        out_path = save_dir / f"frame_{frame_idx:06d}.jpg"
        cv2.imwrite(str(out_path), annotated)

    cap.release()

    print(f"\n=== Итог ===")
    print(f"Всего детекций по {args.n_frames} кадрам: {total_detections}")
    print(f"Аннотированные кадры сохранены: {save_dir.resolve()}")

    if total_detections == 0:
        print("\n⚠  YOLO ничего не нашёл. Возможные причины:")
        print(f"   - conf слишком высокий (сейчас {args.conf}, попробуйте 0.1)")
        print(f"   - imgsz слишком маленький (сейчас {args.imgsz}, попробуйте 1920)")
        print(f"   - модель не подходит для этого видео")


if __name__ == "__main__":
    main()
