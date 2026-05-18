"""Извлечение кадров из MP4-видео.

CLAHE не применяется к полному кадру (дорого на 2400+ px) —
улучшение контраста выполняется позже на кропе ценника перед OCR.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generator

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray    # BGR, исходное разрешение, без предобработки
    timestamp_ms: int    # время кадра от начала видео (мс)
    index: int           # порядковый номер среди принятых кадров


class VideoProcessor:
    def __init__(
        self,
        stride_ms: int = 100,
        blur_threshold: float = 100.0,
    ) -> None:
        self.stride_ms = stride_ms
        self.blur_threshold = blur_threshold

    def frames(self, video_path: str) -> Generator[Frame, None, None]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Не удалось открыть видео: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_stride = max(1, int(fps * self.stride_ms / 1000))

        frame_idx = 0
        yielded = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % frame_stride == 0:
                    timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
                    yield Frame(image=frame, timestamp_ms=timestamp_ms, index=yielded)
                    yielded += 1
                frame_idx += 1
        finally:
            cap.release()

    def _is_blurry(self, image: np.ndarray) -> bool:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var() < self.blur_threshold
