# scripts/auto_label_model.py
"""
Авторазметка папки с кадрами через Roboflow Workflow (Serverless API).
Генерирует .txt файлы в формате YOLO + превью с bbox.

Зависимости:
  pip install requests opencv-python

Использование:
  python auto_label_model.py --frames "D:\\LENTA TECH\\repo\\frames" --api-key YOUR_KEY
"""

import argparse
import base64
import json
import time
from pathlib import Path

import cv2
import requests


WORKSPACE = "qqsinkas-workspace"
WORKFLOW_ID = "detect-count-and-visualize"


def infer(img_path: Path, api_key: str) -> list:
    """Отправляет изображение в Roboflow Workflows Serverless API."""
    with open(img_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")

    url = f"https://serverless.roboflow.com/infer/workflows/{WORKSPACE}/{WORKFLOW_ID}"

    payload = {
        "api_key": api_key,
        "inputs": {
            "image": {
                "type": "base64",
                "value": img_b64
            }
        }
    }

    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()

    data = resp.json()

    # Достаём predictions из ответа workflow
    outputs = data.get("outputs", [{}])
    preds = outputs[0].get("predictions", {})

    # Формат может быть dict с ключом predictions внутри
    if isinstance(preds, dict):
        preds = preds.get("predictions", [])

    return preds


def label_folder(frames_dir: Path, labels_dir: Path, api_key: str,
                 conf: float, preview: bool, delay: float):

    labels_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(p for ext in ("jpg", "jpeg", "png")
                    for p in frames_dir.glob(f"*.{ext}"))

    if not images:
        print(f"[!] Нет изображений в {frames_dir}")
        return

    print(f"Workflow: {WORKSPACE}/{WORKFLOW_ID}")
    print(f"Порог   : {conf} (фильтрация на нашей стороне)")
    print(f"Кадров  : {len(images)}")
    print("-" * 55)

    total_boxes = 0

    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  [SKIP] {img_path.name}")
            continue

        h, w = image.shape[:2]

        try:
            all_preds = infer(img_path, api_key)
            # Фильтр по confidence
            preds = [p for p in all_preds if p.get("confidence", 1.0) >= conf]
        except requests.HTTPError as e:
            print(f"  [HTTP {e.response.status_code}] {img_path.name}: {e.response.text[:150]}")
            time.sleep(delay)
            continue
        except Exception as e:
            print(f"  [ERR] {img_path.name}: {e}")
            continue

        # YOLO .txt
        label_path = labels_dir / (img_path.stem + ".txt")
        lines = []
        for pred in preds:
            cx = pred["x"] / w
            cy = pred["y"] / h
            nw = pred["width"] / w
            nh = pred["height"] / h
            lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        with open(label_path, "w") as f:
            f.write("\n".join(lines))

        total_boxes += len(preds)
        print(f"  {img_path.name:40s}  ->  {len(preds)} bbox")

        # Превью
        if preview and preds:
            vis = image.copy()
            for pred in preds:
                x1 = int(pred["x"] - pred["width"] / 2)
                y1 = int(pred["y"] - pred["height"] / 2)
                x2 = int(pred["x"] + pred["width"] / 2)
                y2 = int(pred["y"] + pred["height"] / 2)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(vis, f'{pred["confidence"]:.2f}',
                            (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
            cv2.imwrite(str(labels_dir / ("preview_" + img_path.name)), vis)

        time.sleep(delay)

    print("-" * 55)
    print(f"Готово : {len(images)} кадров, {total_boxes} bbox всего")
    print(f"Лейблы -> {labels_dir}/")

    with open(labels_dir / "_summary.json", "w", encoding="utf-8") as f:
        json.dump({"frames": len(images), "boxes": total_boxes, "conf": conf}, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames",  required=True)
    parser.add_argument("--labels",  default="labels_model")
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--conf",    type=float, default=0.45)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--delay",   type=float, default=0.2)
    args = parser.parse_args()

    label_folder(
        frames_dir=Path(args.frames),
        labels_dir=Path(args.labels),
        api_key=args.api_key,
        conf=args.conf,
        preview=args.preview,
        delay=args.delay,
    )