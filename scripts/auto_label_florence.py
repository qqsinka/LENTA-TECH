# scripts/auto_label_florence.py
"""Автоматическая разметка ценников через Florence-2 (text prompt → bbox)."""

import os
import argparse
import torch
import cv2
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM


def load_model():
    model_id = "microsoft/Florence-2-base"
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model.eval()
    return model, processor


def detect_price_tags(image_pil, model, processor):
    prompt = "<OPEN_VOCABULARY_DETECTION>price tag"
    inputs = processor(text=prompt, images=image_pil, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
        )
    result = processor.batch_decode(outputs, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        result,
        task="<OPEN_VOCABULARY_DETECTION>",
        image_size=(image_pil.width, image_pil.height),
    )
    return parsed.get("<OPEN_VOCABULARY_DETECTION>", {}).get("bboxes", [])


def process_folder(frames_dir, labels_dir):
    os.makedirs(labels_dir, exist_ok=True)
    print("Загружаю Florence-2...")
    model, processor = load_model()

    images = sorted(f for f in os.listdir(frames_dir) if f.endswith(".jpg"))
    for i, fname in enumerate(images):
        img_path = os.path.join(frames_dir, fname)
        image_pil = Image.open(img_path).convert("RGB")
        w, h = image_pil.size

        bboxes = detect_price_tags(image_pil, model, processor)

        label_path = os.path.join(labels_dir, fname.replace(".jpg", ".txt"))
        with open(label_path, "w") as f:
            for x1, y1, x2, y2 in bboxes:
                cx = ((x1 + x2) / 2) / w
                cy = ((y1 + y2) / 2) / h
                nw = (x2 - x1) / w
                nh = (y2 - y1) / h
                f.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

        print(f"[{i+1}/{len(images)}] {fname}: {len(bboxes)} ценников")

    print(f"Готово → {labels_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", default="frames")
    parser.add_argument("--labels", default="labels_florence")
    args = parser.parse_args()
    process_folder(args.frames, args.labels)