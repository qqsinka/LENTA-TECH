"""IoU-трекинг для дедупликации ценников между кадрами.

При перекрытии ценника товаром трек может «пропасть» и вернуться.
Для re-identification в этом случае используется perceptual hash кропа.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .detector import Detection
from .video_processor import Frame


@dataclass
class TrackedTag:
    track_id: int
    best_frame: Frame
    best_detection: Detection
    best_conf: float = 0.0
    best_score: float = 0.0   # комбинированный скор «качества» кропа (площадь * conf)
    phash: Optional[str] = field(default=None, repr=False)
    hit_count: int = 0
    all_crops: List[Tuple[Frame, Detection]] = field(default_factory=list, repr=False)
    processed_crops: List[Tuple[Frame, Detection]] = field(default_factory=list, repr=False)


def _iou(a: Tuple, b: Tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _crop_area(det: Detection) -> float:
    """Площадь bbox детекции в пикселях."""
    x1, y1, x2, y2 = det.bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _quality_score(det: Detection) -> float:
    """Скор «насколько этот кадр хорош для OCR».

    Большой кроп почти всегда читается лучше мелкого, поэтому площадь —
    основной фактор. Confidence учитывается как множитель, чтобы
    крупная, но сомнительная детекция не побеждала уверенную.
    """
    return _crop_area(det) * float(det.confidence)


def _compute_phash(crop: np.ndarray) -> Optional[str]:
    try:
        import cv2
        from PIL import Image
        import imagehash
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        return str(imagehash.phash(pil))
    except Exception:
        return None


def _phash_distance(h1: Optional[str], h2: Optional[str]) -> int:
    if h1 is None or h2 is None:
        return 999
    try:
        return bin(int(h1, 16) ^ int(h2, 16)).count("1")
    except Exception:
        return 999


_PHASH_MATCH_THRESHOLD = 10   # расстояние Хэмминга ≤ 10 → один и тот же ценник
_MIN_CONF_FOR_BEST = 0.30     # минимальный conf, чтобы кадр вообще претендовал на «лучший»


class TagTracker:
    def __init__(
        self,
        iou_threshold: float = 0.5,
        max_lost_frames: int = 30,
        use_phash: bool = True,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_lost_frames = max_lost_frames
        self.use_phash = use_phash
        self._tracks: Dict[int, TrackedTag] = {}
        self._active_bboxes: Dict[int, Tuple] = {}
        self._lost_counter: Dict[int, int] = {}
        self._next_id = 0

    def update(self, frame: Frame, detections: List[Detection]) -> None:
        matched_track_ids: set = set()

        for det in detections:
            best_tid: Optional[int] = None
            best_score = self.iou_threshold

            # Матчинг по IoU среди активных треков
            for tid, bbox in self._active_bboxes.items():
                score = _iou(det.bbox, bbox)
                if score > best_score:
                    best_score = score
                    best_tid = tid

            # Если IoU-матч не найден — пробуем phash по «потерянным» трекам
            if best_tid is None and self.use_phash:
                det_hash = _compute_phash(det.crop)
                for tid, track in self._tracks.items():
                    if tid in self._active_bboxes:
                        continue   # активный трек — уже проверили через IoU
                    if _phash_distance(det_hash, track.phash) <= _PHASH_MATCH_THRESHOLD:
                        best_tid = tid
                        break

            if best_tid is not None:
                matched_track_ids.add(best_tid)
                self._active_bboxes[best_tid] = det.bbox
                self._lost_counter[best_tid] = 0
                
                track = self._tracks[best_tid]
                track.hit_count += 1
                track.all_crops.append((frame, det))  # ← ДОБАВЛЕНО: сохраняем историю кадров в трек

                # Выбор «лучшего» кадра
                det_score = _quality_score(det)
                if det.confidence >= _MIN_CONF_FOR_BEST and det_score > track.best_score:
                    track.best_frame = frame
                    track.best_detection = det
                    track.best_conf = det.confidence
                    track.best_score = det_score
                    if self.use_phash:
                        track.phash = _compute_phash(det.crop)
            else:
                tid = self._next_id
                self._next_id += 1
                phash = _compute_phash(det.crop) if self.use_phash else None
                
                new_track = TrackedTag(
                    track_id=tid,
                    best_frame=frame,
                    best_detection=det,
                    best_conf=det.confidence,
                    best_score=_quality_score(det),
                    phash=phash,
                    hit_count=1,
                )
                new_track.all_crops.append((frame, det))  # ← ДОБАВЛЕНО: инициализируем список первым кадром
                
                self._tracks[tid] = new_track
                self._active_bboxes[tid] = det.bbox
                self._lost_counter[tid] = 0
                matched_track_ids.add(tid)

        for tid in list(self._active_bboxes.keys()):
            if tid not in matched_track_ids:
                self._lost_counter[tid] = self._lost_counter.get(tid, 0) + 1
                if self._lost_counter[tid] > self.max_lost_frames:
                    del self._active_bboxes[tid]
                    del self._lost_counter[tid]

    def get_unique_tags(
        self,
        min_hits: int = 1,
        min_conf: float = 0.45,
    ) -> List[TrackedTag]:
        return [
            t for t in self._tracks.values()
            if t.hit_count >= min_hits and t.best_conf >= min_conf
        ]