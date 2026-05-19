import math
from dataclasses import dataclass
from typing import Optional
import numpy as np
import cv2

@dataclass
class CameraSettings:
    imageSize: tuple[int, int]
    diagonalMm: float
    focalLenMm: float

CAM_SETTINGS = CameraSettings(
    (3840, 2160), 
    16.0 / 2.8,  # ≈5.714 mm (vidicon standard conversion))
    2.8
)

# k1, k2, p1, p2, k3
CAM_DISTORT_COEFFS = [
    -0.276, 0.06, 0.0084, -0.0016, -0.0044
]

class DistortionCorrector:
    def __init__(self, cameraSettings: Optional[CameraSettings] = None, distortionCoeffs: Optional[list] = None):
        if cameraSettings is None:
            cameraSettings = CAM_SETTINGS
        if distortionCoeffs is None:
            distortionCoeffs = CAM_DISTORT_COEFFS
            
        self.width = cameraSettings.imageSize[0]
        self.height = cameraSettings.imageSize[1]
        self.diagonal_mm = cameraSettings.diagonalMm
        self.focal_length_mm = cameraSettings.focalLenMm
        self.dist = np.array(distortionCoeffs, dtype=np.float32)
        self.K = self.calculate_camera_matrix()
        
        # Сохраняем новую матрицу камеры, она нужна для пересчета координат
        self.new_K, self.roi = cv2.getOptimalNewCameraMatrix(
            self.K, self.dist, (self.width, self.height), 0, (self.width, self.height)
        )
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.dist, None, self.new_K, (self.width, self.height), cv2.CV_32FC1
        )

    def calculate_camera_matrix(self):
        aspect_ratio = self.width / self.height
        height_mm = self.diagonal_mm / math.sqrt(aspect_ratio**2 + 1)
        width_mm = aspect_ratio * height_mm
        fx = (self.focal_length_mm * self.width) / width_mm
        fy = (self.focal_length_mm * self.height) / height_mm
        return np.array([[fx, 0, self.width/2], [0, fy, self.height/2], [0, 0, 1]], dtype=np.float32)
        
    def undistort_frame(self, frame):
        undistorted = cv2.remap(frame, self.map1, self.map2, cv2.INTER_LINEAR)
        x, y, w, h = self.roi
        return undistorted[y:y+h, x:x+w]

    def distort_coords(self, x_min: float, y_min: float, x_max: float, y_max: float) -> tuple[float, float, float, float]:
        """Переводит координаты из выпрямленного и обрезанного кадра обратно в исходный."""
        x_roi, y_roi, _, _ = self.roi
        
        # 1. Возвращаем сдвиг кропа (ROI), который был сделан в undistort_frame
        pts_undistorted = np.array([
            [x_min + x_roi, y_min + y_roi],
            [x_max + x_roi, y_max + y_roi]
        ], dtype=np.float32).reshape(-1, 1, 2)
        
        # 2. Используем внутреннюю функцию OpenCV для нахождения оригинальных искаженных точек.
        # Передаем новую матрицу как K, а старую матрицу K как P (куда проецировать).
        pts_distorted = cv2.undistortPoints(
            pts_undistorted, 
            cameraMatrix=self.new_K, 
            distCoeffs=None,  # Важно: None, т.к. мы идем из идеальной плоскости new_K
            R=None, 
            P=self.K
        )
        
        # 3. Применяем искажения (дисторсию) к точкам, полученным на шаге 2
        # Идеальные нормализованные координаты прогоняем через формулу дисторсии
        pts_distorted_norm = cv2.undistortPoints(pts_undistorted, cameraMatrix=self.new_K, distCoeffs=None)
        
        # Применяем дисторсию вручную через cv2.projectPoints
        # Создаем фиктивную 3D точку (x, y, 1.0)
        pts_3d = np.hstack([pts_distorted_norm.reshape(-1, 2), np.ones((2, 1))]).astype(np.float32)
        rvec = tvec = np.zeros(3, dtype=np.float32)
        
        img_pts, _ = cv2.projectPoints(pts_3d, rvec, tvec, self.K, self.dist)
        img_pts = img_pts.reshape(-1, 2)
        
        return float(img_pts[0][0]), float(img_pts[0][1]), float(img_pts[1][0]), float(img_pts[1][1])
