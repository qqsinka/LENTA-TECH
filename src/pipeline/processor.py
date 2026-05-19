"""Оркестратор пайплайна обработки видео."""

from __future__ import annotations

import logging
import os
from typing import Callable, List, Optional, Tuple

import pandas as pd

from .distortion_corrector import DistortionCorrector

from .video_processor import VideoProcessor
from .detector import PriceTagDetector
from .tracker import TagTracker
from .ocr import OCREngine
from .qr_reader import QRDecoder, _QR_COLUMNS
from .parser import FieldParser
from .aligner import ImageAligner
from .detector import Detection
from .video_processor import Frame
from ..utils.image_utils import prepare_for_ocr

logger = logging.getLogger(__name__)

_CSV_COLUMNS = [
    "filename", "product_name", "price_default", "price_card", "price_discount",
    "barcode", "discount_amount", "id_sku", "print_datetime", "code",
    "additional_info", "color", "special_symbols", "frame_timestamp",
    "x_min", "y_min", "x_max", "y_max",
] + _QR_COLUMNS


class PriceTagPipeline:
    def __init__(
        self,
        yolo_model: str = "models/lenta_yolo.pt",
        device: str = "cpu",
        stride_ms: int = 100,
        detector_conf: float = 0.35,
        tracker_iou: float = 0.5,
        ocr_lang: str = "ru",
        use_phash: bool = True,
    ) -> None:
        self.corrector = DistortionCorrector() # ← Добавить
        self.video_proc = VideoProcessor(stride_ms=stride_ms)
        self.detector = PriceTagDetector(yolo_model, detector_conf, device, target_class=None)  # ← изменить эту строку
        self.tracker = TagTracker(iou_threshold=0.25, max_lost_frames=5, use_phash=True)
        self.ocr = OCREngine.get_instance(lang=ocr_lang)
        self.qr = QRDecoder()
        self.parser = FieldParser()
        self.aligner = ImageAligner()

    def process(
        self,
        video_path: str,
        progress_cb: Optional[Callable[[int, int], None]] = None
    ) -> pd.DataFrame:
        filename = os.path.basename(video_path)

        # --- Фаза 1: детекция + трекинг по всем кадрам ---
        import cv2
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        processed = 0
        error_count = 0
        MAX_CONSECUTIVE_ERRORS = 5  # FIX #7: ранний abort при системных ошибках

        for frame in self.video_proc.frames(video_path):
            try:
                frame.image = self.corrector.undistort_frame(frame.image)
                detections = self.detector.detect(frame.image)
                self.tracker.update(frame, detections)
                error_count = 0  # сброс при успешной обработке
            except Exception:
                error_count += 1
                logger.warning(
                    "Ошибка при обработке кадра %d (подряд %d/%d)",
                    frame.index, error_count, MAX_CONSECUTIVE_ERRORS,
                    exc_info=True,
                )
                if error_count >= MAX_CONSECUTIVE_ERRORS:
                    raise RuntimeError(
                        f"Слишком много подряд ошибок ({error_count}), прерываю обработку видео"
                    )
            processed += 1
            if progress_cb:
                progress_cb(processed, max(1, total_frames))

        # --- Фаза 2: OCR + QR + парсинг + ВЫРАВНИВАНИЕ КРОПОВ ---
        rows: List[dict] = []
        unique_tags = self.tracker.get_unique_tags(min_hits=1, min_conf=0.25)
        processed_tags = []
        
        for tag in unique_tags:
            # 1. Выравниваем накопленные кропы трека после работы трекера
            for frm, det in tag.all_crops:
                aligned_pts = None
                if det.crop is not None and det.crop.size > 0:
                    try:
                        new_crop = self.aligner.align_by_price_tag_contour(det.crop)
                        new_crop, new_pts = self.aligner.align_image_by_qr(new_crop)
                        if new_crop is None:
                            logger.info("Failed to align image, skipping")
                            continue
                        if aligned_pts is None:
                            aligned_pts = new_pts
                        tag.processed_crops.append(new_crop)
                        
                    except Exception:
                        pass  # В случае ошибки выравнивания оставляем исходный кроп

            processed_tags.append(tag)
            
            # 2. Передаем порцию выровненных картинок текущего трека в callback
            if progress_cb:
                progress_cb(processed, max(1, total_frames), {tag.track_id: tag.all_crops})

            try:
                # Так как мы мутировали det.crop у всех элементов в all_crops,
                # объект в best_detection (который является ссылкой на один из этих кадров)
                # тоже автоматически станет выровненным.
                row = self._process_tag(tag, filename)
                rows.append(row)
            except Exception:
                logger.warning("Ошибка при обработке трека %d, пропускаю", tag.track_id, exc_info=True)

        df = pd.DataFrame(rows, columns=_CSV_COLUMNS)
        processed_tags = {tag.track_id: tag.processed_crops for tag in unique_tags}
        logger.info("processed_tags = %s", processed_tags)
        return df, processed_tags

    def _process_tag(self, tag, filename: str, use_ocr: bool = True) -> dict:
        det = tag.best_detection
        x1, y1, x2, y2 = det.bbox

        logger.info("track=%d crop_orig=%s bbox=%s", tag.track_id, det.crop.shape, det.bbox)
        
        crop_prepared = prepare_for_ocr(det.crop)
        if use_ocr:
            ocr_blocks = self.ocr.read(crop_prepared)
        else:
            ocr_blocks = []
        logger.info("after ocr, ocr_blocks = %s", ocr_blocks)

        # Опциональный дамп кропов и OCR-блоков для error analysis.
        # Включается через переменную окружения DEBUG_CROPS=1.
        if os.getenv("DEBUG_CROPS"):
            self._dump_debug(tag, det.crop, crop_prepared, ocr_blocks)

        qr_data = self.qr.decode(det.crop)
        logger.info("after ocr, qr_data = %s", qr_data)
        fields = self.parser.parse(ocr_blocks, crop_bgr=det.crop)

        return {
            "filename":        filename,
            **fields,
            "frame_timestamp": tag.best_frame.timestamp_ms,
            "x_min":           round(x1, 1),
            "y_min":           round(y1, 1),
            "x_max":           round(x2, 1),
            "y_max":           round(y2, 1),
            **qr_data,
        }

    @staticmethod
    def _dump_debug(tag, crop_orig, crop_prepared, ocr_blocks) -> None:
        """Сохраняет кропы и OCR-выход в debug_crops/ для разбора ошибок."""
        import cv2
        os.makedirs("debug_crops", exist_ok=True)
        cv2.imwrite(f"debug_crops/track_{tag.track_id}_orig.jpg", crop_orig)
        cv2.imwrite(f"debug_crops/track_{tag.track_id}_prep.jpg", crop_prepared)
        logger.debug("Track %d OCR blocks: %s", tag.track_id, ocr_blocks)
