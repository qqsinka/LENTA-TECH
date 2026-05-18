#!/usr/bin/env python3
"""
Разбивает плоский YOLO-датасет (dataset/images/ + dataset/labels/) на train/val.

После запуска:
  dataset/
    images/train/  ← 80%
    images/val/    ← 20%
    labels/train/
    labels/val/

Использование:
  python scripts/split_dataset.py --dataset dataset/ --val-ratio 0.2
"""

import argparse
import random
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset", help="Корень датасета")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.dataset)
    images_dir = root / "images"
    labels_dir = root / "labels"

    # Собираем все изображения с метками
    pairs = []
    for img in images_dir.glob("*"):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if img.parent.name in ("train", "val"):
            print(f"⚠  Похоже, датасет уже разбит ({img.parent}). Прерываю.")
            return
        lbl = labels_dir / f"{img.stem}.txt"
        if lbl.exists():
            pairs.append((img, lbl))

    if not pairs:
        print(f"❌ Не найдено пар изображение+метка в {root}")
        return

    random.seed(args.seed)
    random.shuffle(pairs)

    n_val = max(1, int(len(pairs) * args.val_ratio))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    # Создаём подпапки и перемещаем файлы
    for split, items in [("train", train_pairs), ("val", val_pairs)]:
        (images_dir / split).mkdir(parents=True, exist_ok=True)
        (labels_dir / split).mkdir(parents=True, exist_ok=True)
        for img, lbl in items:
            shutil.move(str(img), str(images_dir / split / img.name))
            shutil.move(str(lbl), str(labels_dir / split / lbl.name))

    print(f"✅ Готово: {len(train_pairs)} train + {len(val_pairs)} val в {root}")
    print(f"   data.yaml: {root / 'data.yaml'}")


if __name__ == "__main__":
    main()
