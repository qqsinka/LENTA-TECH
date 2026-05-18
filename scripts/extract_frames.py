# scripts/extract_frames.py
import cv2
import os
import argparse

def extract_frames(video_path, output_dir, step_sec=1.0):
    os.makedirs(output_dir, exist_ok=True)
    
    # Префикс из имени файла видео (без расширения)
    prefix = os.path.splitext(os.path.basename(video_path))[0]
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    step_frames = max(1, int(fps * step_sec))
    
    frame_idx = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step_frames == 0:
            out_path = os.path.join(output_dir, f"{prefix}_frame_{frame_idx:06d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
        frame_idx += 1
    
    cap.release()
    print(f"Сохранено {saved} кадров в {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--output", default="frames")
    parser.add_argument("--step", type=float, default=1.0, help="Шаг в секундах")
    args = parser.parse_args()
    extract_frames(args.video, args.output, args.step)