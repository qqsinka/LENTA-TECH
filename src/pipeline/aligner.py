from typing import List, Optional

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

class ImageAligner:
    def __init__(self, model_dir="models/WeChatQrCode/"):
        try: 
            self.detector = cv2.wechat_qrcode_WeChatQRCode(model_dir + "detect.prototxt", model_dir + "detect.caffemodel", model_dir + "sr.prototxt", model_dir + "sr.caffemodel")
            logger.info("WeChatQRCode loaded successfully")
        except Exception as e:
            logger.warning("Failed to initialize WeChatQRCode, falling back to standard OpenCV, error: %s", e)
            self.detector = cv2.QRCodeDetector()

    def rotate_image(self, image: np.ndarray, angle: float) -> np.ndarray:
        """Rotates an image array around its center."""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(
            image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )


    def align_and_scale_image(self, img_array: np.ndarray, source_pts: List[List[float]], dest_pts: List[List[float]]) -> np.ndarray:
        """Scales, rotates, and shifts the image so the detected QR code matches target points.

        Args:
            img_array: The input image as a numpy array.
            align_to_points: A list of 4 points [[x,y], [x,y], [x,y], [x,y]] representing
            the exact desired target location for the QR corners.

        Returns:
            The transformed numpy array image.
        """
        # 1. Clean the detected points shape to (4, 2)
        src_pts = source_pts[0].astype(np.float32)

        # 2. Rotate only if no target points are provided (first frame in sequence)
        if dest_pts is None:
            dx = src_pts[1][0] - src_pts[0][0]
            dy = src_pts[1][1] - src_pts[0][1]

            angle_deg = np.degrees(np.arctan2(dy, dx))

            return self.rotate_image(img_array, angle_deg)

        # 3. Convert target points to a strict float32 numpy array
        dst_pts = np.array(dest_pts, dtype=np.float32)

        # 4. Get the Affine Transform Matrix using the first 3 corresponding points
        # Index 0: Top-Left, Index 1: Top-Right, Index 2: Bottom-Right
        affine_matrix = cv2.getAffineTransform(src_pts[:3], dst_pts[:3])

        # 5. Warp the image using the calculated matrix
        h, w = img_array.shape[:2]
        transformed_img = cv2.warpAffine(
            img_array,
            affine_matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

        return transformed_img

    def get_qr_points(self, img_array: np.ndarray):
        if img_array is None or img_array.size == 0:
            return None

        # 1. Задаем коэффициент апскейла (увеличиваем картинку в 3 раза)
        scale_factor = 3.0
        h_orig, w_orig = img_array.shape[:2]
        
        # Масштабируем с интерполяцией CUBIC для сохранения гладкости граней модулей QR
        img_scaled = cv2.resize(
            img_array, 
            (int(w_orig * scale_factor), int(h_orig * scale_factor)), 
            interpolation=cv2.INTER_CUBIC
        )
        blurred = cv2.GaussianBlur(img_scaled, (0, 0), 3)
        img_scaled = cv2.addWeighted(img_scaled, 1.5, blurred, -0.5, 0)

        # 2. Подготовка серого изображения
        if len(img_scaled.shape) == 3:
            gray = cv2.cvtColor(img_scaled, cv2.COLOR_BGR2GRAY)
        else:
            gray = img_scaled.copy()

        h_rot, w_rot = gray.shape[:2]
        
        # Конфигурация поворотов (работаем на апскейленной картинке)
        rotations = [
            (None, None),  # 0 градусов
            (cv2.ROTATE_90_CLOCKWISE, lambda x, y: (y, h_rot - 1 - x)),
            (cv2.ROTATE_180, lambda x, y: (w_rot - 1 - x, h_rot - 1 - y)),
            (cv2.ROTATE_90_COUNTERCLOCKWISE, lambda x, y: (w_rot - 1 - y, x))
        ]

        logger.info("gray.shape %s", gray.shape)
        for rot_code, counter_rotate_fn in rotations:
            img_to_check = cv2.rotate(gray, rot_code) if rot_code is not None else gray

            # Безопасный перехват вывода детектора (избегаем unpack error)
            detector_output = self.detector.detectAndDecode(img_to_check)
            
            retval, points = None, None
            if isinstance(detector_output, tuple):
                if len(detector_output) >= 2:
                    retval = detector_output[0]
                    points = detector_output[1]

            if retval and points is not None and points.size >= 8:
                pts = points.reshape(4, 2)
                
                orig_pts = []
                for i in range(4):
                    rot_x = float(pts[i, 0])
                    rot_y = float(pts[i, 1])
                    
                    # Если был поворот — возвращаем в систему координат апскейленного изображения
                    if counter_rotate_fn is not None:
                        scaled_x, scaled_y = counter_rotate_fn(rot_x, rot_y)
                    else:
                        scaled_x, scaled_y = rot_x, rot_y
                        
                    # ВАЖНО: делим на scale_factor, чтобы вернуть координаты к размеру оригинального кропа
                    orig_x = scaled_x / scale_factor
                    orig_y = scaled_y / scale_factor
                    orig_pts.append([orig_x, orig_y])
                    
                return np.array(orig_pts, dtype=np.float32)

        return None


    def align_image_by_qr(self, img_array: np.ndarray, align_to_points: List | None = None) -> np.ndarray:
        """Accepts an image as a numpy array and corrects its rotation using a QR code."""
        pts = self.get_qr_points(img_array)
        logger.info("aligning image with size %s", img_array.shape)

        if pts is not None:
            # 3. Calculate angle from top-left (pts[0]) to top-right (pts[1])
            dx = pts[1][0] - pts[0][0]
            dy = pts[1][1] - pts[0][1]

            angle_deg = np.degrees(np.arctan2(dy, dx))

            # 4. Correct the image so that it fits
            aligned = self.align_and_scale_image(img_array, align_to_points)
            if align_to_points is None:
                new_pts = self.get_qr_points(aligned)
            else:
                new_pts = align_to_points
            logger.info("Aligned image size: %s", aligned.size)
            return aligned, new_pts

        logger.warning("No QR code detected. Returning None.")
        return None, None
    

    def align_by_price_tag_contour(self, img: np.ndarray) -> np.ndarray:
        """Находит 4 угла ценника и выпрямляет перспективу в стандартный горизонтальный вид."""
        if img is None or img.size == 0:
            return img
            
        h, w = img.shape[:2]
        
        # 1. Переводим в серо-белый и ищем границы
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 50, 150)
        
        # 2. Ищем самый крупный контур (это сам ценник)
        contoursResult = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        logger.info("contoursResult size %s, %s", len(contoursResult), cv2.contourArea(contoursResult[0][0]))
        contours = contoursResult[0]
        if not contours:
            return img
            
        largest_contour = max(contours, key=cv2.contourArea)
        
        # 3. Вписываем контур в повернутый прямоугольник (ГАРАНТИРУЕТ 4 точки)
        rect_rot = cv2.minAreaRect(largest_contour)
        box_pts = cv2.boxPoints(rect_rot)
        approx = np.array(box_pts, dtype=np.float32).reshape(4, 1, 2)
        
        # Если нашли ровно 4 угла — делаем perspective warp
        if len(approx) == 4:
            pts = approx.reshape(4, 2)
            
            # Сортируем точки: [top-left, top-right, bottom-right, bottom-left]
            rect = np.zeros((4, 2), dtype="float32")
            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]
            rect[2] = pts[np.argmax(s)]
            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]
            rect[3] = pts[np.argmax(diff)]
            
            # Целевые размеры (стандартные пропорции ценника Ленты, например 400x150)
            dst_h, dst_w, _ = img.shape
            
            dst = np.array([
                [0, 0],
                [dst_w - 1, 0],
                [dst_w - 1, dst_h - 1],
                [0, dst_h - 1]
            ], dtype="float32")
            
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(img, M, (dst_w, dst_h))
            
            # Если в итоге получился вертикальный прямоугольник (как на фото),
            # принудительно разворачиваем его горизонтально для OCR и QR
            if dst_h > dst_w:
                warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
                
            return warped
            
        logger.info("No contour found")
        return img