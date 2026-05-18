# scripts/check_model.py
import sys
from ultralytics import YOLO
import cv2
import numpy as np

model_path = sys.argv[1]
model = YOLO(model_path)

print("=== Классы модели ===")
print(model.names)

# Если передан путь к видео — прогоним один кадр
if len(sys.argv) > 2:
    video_path = sys.argv[2]
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        print(f"\n=== Детекция на первом кадре (conf=0.1) ===")
        results = model(frame, conf=0.1, verbose=True)[0]
        print(f"Найдено боксов: {len(results.boxes)}")
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            print(f"  cls={cls_id} ({model.names.get(cls_id, '?')})  conf={conf:.3f}  bbox={box.xyxy[0].tolist()}")
    else:
        print("Не удалось прочитать кадр из видео")