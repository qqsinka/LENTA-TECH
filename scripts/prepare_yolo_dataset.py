#!/usr/bin/env python3
"""
Подготовка датасета для fine-tune YOLOv11n из размеченных CSV + видео.

Что делает:
  1. Читает CSV с bbox ценников (x_min/y_min/x_max/y_max в пикселях)
  2. Извлекает кадры из видео по frame_timestamp
  3. Конвертирует bbox → YOLO формат (нормализованный xywh)
  4. Сохраняет images/ + labels/ в нужной структуре
  5. Создаёт dataset.yaml и train/val split по видеофайлам (без data leakage)

Использование:
  python scripts/prepare_yolo_dataset.py \\
      --pairs "path/to/video1.mp4:path/to/video1.csv" \\
              "path/to/video2.mp4:path/to/video2.csv" \\
              "path/to/video3.mp4:path/to/video3.csv" \\
      --output dataset/ \\
      --val-videos video3.mp4

Пример для предоставленных данных:
  python scripts/prepare_yolo_dataset.py \\
      --pairs \\
        "data/25_12-20/25_12-20.mp4:data/25_12-20/25_12-20.csv" \\
        "data/43_15/43_15.mp4:data/43_15/43_15.csv" \\
        "data/26_12-20/26_12-20.mp4:data/26_12-20/26_12-20.csv" \\
      --val-videos 26_12-20.mp4 \\
      --output dataset/
"""

from __future__ import annotations

import argparse
import os
import sys
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def _parse_float(val: str | float) -> float:
    """Конвертирует '2063,1' или '2063.1' в float."""
    return float(str(val).replace(",", ".").strip())


def _to_yolo_bbox(
    x_min: float, y_min: float, x_max: float, y_max: float,
    img_w: int, img_h: int,
) -> tuple[float, float, float, float]:
    """Пиксельный bbox → нормализованный YOLO xywh."""
    cx = (x_min + x_max) / 2.0 / img_w
    cy = (y_min + y_max) / 2.0 / img_h
    w  = (x_max - x_min) / img_w
    h  = (y_max - y_min) / img_h
    return (
        max(0.0, min(1.0, cx)),
        max(0.0, min(1.0, cy)),
        max(0.0, min(1.0, w)),
        max(0.0, min(1.0, h)),
    )


def _seek_frame(cap: cv2.VideoCapture, timestamp_ms: float) -> np.ndarray | None:
    """Извлекает кадр из видео по timestamp (мс). Пробует несколько соседних кадров."""
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_ms)
    ret, frame = cap.read()
    return frame if ret else None


def process_pair(
    video_path: str,
    csv_path: str,
    out_images: Path,
    out_labels: Path,
    split: str,
    verbose: bool = True,
) -> int:
    """
    Обрабатывает одну пару видео+CSV.
    Возвращает количество сохранённых кадров.
    """
    df = pd.read_csv(csv_path)
    video_name = Path(video_path).stem

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ОШИБКА: не удалось открыть {video_path}")
        return 0

    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Группируем ценники по кадрам (один кадр может содержать несколько ценников)
    df["_ts"] = pd.to_numeric(
        df["frame_timestamp"].astype(str).str.replace(",", ".").str.strip(),
        errors="coerce",
    ).fillna(0).astype(int)

    saved = 0
    for ts, group in df.groupby("_ts"):
        frame = _seek_frame(cap, float(ts))
        if frame is None:
            if verbose:
                print(f"  ⚠  Кадр не найден для timestamp={ts} в {video_name}")
            continue

        # Собираем все валидные bbox для этого кадра
        labels_lines: list[str] = []
        for _, row in group.iterrows():
            try:
                x1 = _parse_float(row["x_min"])
                y1 = _parse_float(row["y_min"])
                x2 = _parse_float(row["x_max"])
                y2 = _parse_float(row["y_max"])
            except (ValueError, KeyError):
                continue

            if x2 <= x1 or y2 <= y1:
                continue

            cx, cy, w, h = _to_yolo_bbox(x1, y1, x2, y2, img_w, img_h)
            if w < 0.005 or h < 0.005:   # слишком маленький bbox — пропускаем
                continue
            labels_lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        if not labels_lines:
            continue

        # Уникальное имя файла: videoname_ts
        stem = f"{video_name}_{ts:08d}"
        img_file   = out_images / f"{stem}.jpg"
        label_file = out_labels / f"{stem}.txt"

        cv2.imwrite(str(img_file), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        label_file.write_text("\n".join(labels_lines), encoding="utf-8")
        saved += 1

    cap.release()
    if verbose:
        print(f"  [{split}] {video_name}: {saved} кадров, {len(df)} ценников")
    return saved


def create_yaml(output_dir: Path, nc: int = 1) -> None:
    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(
        f"path: {output_dir.resolve()}\n"
        f"train: images/train\n"
        f"val:   images/val\n"
        f"nc: {nc}\n"
        f"names: ['price_tag']\n",
        encoding="utf-8",
    )
    print(f"\nСоздан: {yaml_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Подготовка YOLO-датасета для fine-tune на ценниках Ленты",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--pairs", nargs="+", required=True,
        metavar="VIDEO:CSV",
        help="Пары видео:csv через двоеточие",
    )
    parser.add_argument(
        "--output", default="dataset", help="Выходная папка датасета (по умолчанию: dataset/)"
    )
    parser.add_argument(
        "--val-videos", nargs="*", default=[],
        metavar="FILENAME",
        help="Имена видеофайлов (basename), которые идут в val (остальные → train)",
    )
    parser.add_argument("--clean", action="store_true", help="Очистить output перед созданием")
    args = parser.parse_args()

    output = Path(args.output)
    if args.clean and output.exists():
        shutil.rmtree(output)
        print(f"Очищена папка: {output}")

    val_set = {v.strip() for v in args.val_videos}

    # Создаём структуру папок
    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    total_train = total_val = 0

    for pair_str in args.pairs:
        if ":" not in pair_str:
            print(f"  ОШИБКА: неверный формат пары '{pair_str}' (ожидается VIDEO:CSV)")
            continue

        video_path, csv_path = pair_str.split(":", 1)
        video_path = video_path.strip()
        csv_path   = csv_path.strip()

        if not os.path.exists(video_path):
            print(f"  ОШИБКА: видео не найдено: {video_path}")
            continue
        if not os.path.exists(csv_path):
            print(f"  ОШИБКА: CSV не найден: {csv_path}")
            continue

        vname = os.path.basename(video_path)
        split = "val" if vname in val_set else "train"

        n = process_pair(
            video_path, csv_path,
            out_images=output / "images" / split,
            out_labels=output / "labels" / split,
            split=split,
        )
        if split == "train":
            total_train += n
        else:
            total_val += n

    create_yaml(output)

    print(f"\n{'─'*40}")
    print(f"Датасет собран в: {output.resolve()}")
    print(f"  train кадров: {total_train}")
    print(f"  val   кадров: {total_val}")
    print(f"\nДля запуска fine-tune:")
    print(f"  python scripts/train_yolo.py --data {output / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
