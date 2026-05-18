# scripts/auto_label.py
"""Автопредразметка кадров по цвету ценников (оранжевый/красный).
Генерирует .txt файлы в формате YOLO для последующей проверки в Roboflow/LabelImg."""

import cv2
import numpy as np
import os
import argparse


def find_price_tags(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = image.shape[:2]

    # Оранжевый (основной цвет ценников Ленты)
    mask_orange = cv2.inRange(hsv, np.array([5, 120, 120]), np.array([25, 255, 255]))
    # Красный (две части HSV-круга)
    mask_red1 = cv2.inRange(hsv, np.array([0, 120, 120]), np.array([5, 255, 255]))
    mask_red2 = cv2.inRange(hsv, np.array([170, 120, 120]), np.array([180, 255, 255]))
    # Жёлтый
    mask_yellow = cv2.inRange(hsv, np.array([25, 100, 120]), np.array([35, 255, 255]))

    mask = cv2.bitwise_or(mask_orange, mask_red1)
    mask = cv2.bitwise_or(mask, mask_red2)
    mask = cv2.bitwise_or(mask, mask_yellow)

    # Морфология: закрываем дыры, убираем мелкий шум
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        # Фильтр по размеру и соотношению сторон
        if area < 2000:
            continue
        aspect = bw / max(1, bh)
        if aspect > 8 or aspect < 0.1:
            continue
        # YOLO формат: class cx cy w h (нормализованные)
        cx = (x + bw / 2) / w
        cy = (y + bh / 2) / h
        nw = bw / w
        nh = bh / h
        boxes.append((0, cx, cy, nw, nh))

    return boxes


def process_folder(frames_dir, labels_dir, preview):
    os.makedirs(labels_dir, exist_ok=True)
    images = sorted(f for f in os.listdir(frames_dir) if f.endswith(".jpg"))

    for fname in images:
        img_path = os.path.join(frames_dir, fname)
        image = cv2.imread(img_path)
        if image is None:
            continue

        boxes = find_price_tags(image)

        label_path = os.path.join(labels_dir, fname.replace(".jpg", ".txt"))
        with open(label_path, "w") as f:
            for box in boxes:
                f.write("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(*box))

        if preview:
            h, w = image.shape[:2]
            for _, cx, cy, nw, nh in boxes:
                x1 = int((cx - nw / 2) * w)
                y1 = int((cy - nh / 2) * h)
                x2 = int((cx + nw / 2) * w)
                y2 = int((cy + nh / 2) * h)
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.imshow("preview", image)
            key = cv2.waitKey(0)
            if key == 27:  # ESC
                break

    if preview:
        cv2.destroyAllWindows()

    print(f"Размечено {len(images)} кадров → {labels_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", default="frames")
    parser.add_argument("--labels", default="labels")
    parser.add_argument("--preview", action="store_true", help="Показать кадры с bbox")
    args = parser.parse_args()
    process_folder(args.frames, args.labels, args.preview)