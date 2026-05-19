from typing import List, Optional

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

class ImageAligner:
    def __init__(self):
        try: 
            self.detector = cv2.wechat_qrcode_WeChatQRCode("detect.prototxt", "detect.caffemodel", "sr.prototxt", "sr.caffemodel")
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
        # 1. Handle color channels safely
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
        else:
            gray = img_array  # Already grayscale

        # And sharpen
        thresh_qr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

        # 2. Detect QR Code
        retval, points, _ = self.detector.detectAndDecode(gray)

        if retval and points is not None:
            # points shape is (1, 4, 2) -> reshape to (4, 2)
            pts = points[0]

            return pts
        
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
        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img
            
        largest_contour = max(contours, key=cv2.contourArea)
        
        # 3. Аппроксимируем контур до 4-х точек
        peri = cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, 0.02 * peri, True)
        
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
            dst_w, dst_h = 400, 150
            
            # Проверяем ориентацию: если исходный кроп вертикальный (высота > ширина), 
            # меняем местами целевую ширину и высоту
            if h > w:
                dst_w, dst_h = 150, 400
                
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
            
        return img