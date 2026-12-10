from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from backend.services.detector import FaceDetection
from backend.services.image_loader import LoadedImage


class QualityStatus(str, Enum):

    ACCEPT = "accept"
    REVIEW = "review"
    REJECT = "reject"


@dataclass(frozen=True)
class FaceQualityConfig:

    minimum_face_size: int = 40

    minimum_rejection_size: int = 16

    minimum_confidence: float = 0.30

    recommended_confidence: float = 0.60

    minimum_blur_score: float = 35.0

    recommended_blur_score: float = 60.0

    minimum_brightness: float = 35.0

    maximum_brightness: float = 220.0

    minimum_visible_ratio: float = 0.50

    def __post_init__(self):

        if self.minimum_face_size <= 0:
            raise ValueError(
                "Minimum face size must be positive."
            )

        if self.minimum_rejection_size <= 0:
            raise ValueError(
                "Minimum rejection size must be positive."
            )

        if not 0 <= self.minimum_confidence <= 1:
            raise ValueError(
                "Minimum confidence must be between 0 and 1."
            )

        if not 0 <= self.recommended_confidence <= 1:
            raise ValueError(
                "Recommended confidence must be between 0 and 1."
            )

        if self.minimum_blur_score < 0:
            raise ValueError(
                "Blur thresholds cannot be negative."
            )

        if self.recommended_blur_score < 0:
            raise ValueError(
                "Blur thresholds cannot be negative."
            )

        if not (
            0 <= self.minimum_brightness
            < self.maximum_brightness <= 255
        ):
            raise ValueError(
                "Invalid brightness thresholds."
            )

        if not 0 < self.minimum_visible_ratio <= 1:
            raise ValueError(
                "Visible ratio must be between 0 and 1."
            )


@dataclass(frozen=True)
class FaceQualityResult:

    status: QualityStatus

    quality_score: float

    confidence: float

    face_width: int

    face_height: int

    face_area_ratio: float

    visible_ratio: float

    blur_score: float | None

    brightness: float | None

    issues: tuple[str, ...]

    @property
    def is_acceptable(self) -> bool:

        return self.status == QualityStatus.ACCEPT

    @property
    def requires_review(self) -> bool:

        return self.status == QualityStatus.REVIEW

    @property
    def is_rejected(self) -> bool:

        return self.status == QualityStatus.REJECT


class FaceQualityAssessor:

    def __init__(
        self,
        config: FaceQualityConfig | None = None,
    ):

        self.config = config or FaceQualityConfig()

    @staticmethod
    def _validate_inputs(
        image: LoadedImage,
        detection: FaceDetection,
    ):

        if not isinstance(image, LoadedImage):
            raise TypeError(
                "Input image must be a LoadedImage instance."
            )

        if not isinstance(detection, FaceDetection):
            raise TypeError(
                "Detection must be a FaceDetection instance."
            )

        if (
            not isinstance(image.image, np.ndarray)
            or image.image.dtype != np.uint8
            or image.image.ndim != 3
            or image.image.shape[2] != 3
        ):
            raise ValueError(
                "Image must be an RGB uint8 NumPy array."
            )

        if image.image.shape[:2] != (
            image.height,
            image.width,
        ):
            raise ValueError(
                "Image dimensions do not match metadata."
            )

        if image.width <= 0 or image.height <= 0:
            raise ValueError(
                "Image dimensions must be positive."
            )

    @staticmethod
    def _calculate_blur_score(
        face_crop: np.ndarray,
    ) -> float:

        gray = cv2.cvtColor(
            face_crop,
            cv2.COLOR_RGB2GRAY,
        )

        return float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F,
            ).var()
        )

    @staticmethod
    def _calculate_brightness(
        face_crop: np.ndarray,
    ) -> float:

        gray = cv2.cvtColor(
            face_crop,
            cv2.COLOR_RGB2GRAY,
        )

        return float(
            np.mean(gray)
        )

    @staticmethod
    def _validate_landmarks(
        detection: FaceDetection,
    ) -> bool:

        if detection.landmarks is None:
            return False

        try:

            points = np.asarray(
                detection.landmarks.as_array,
                dtype=np.float32,
            )

        except (AttributeError, TypeError, ValueError):
            return False

        if points.shape != (5, 2):
            return False

        if not np.isfinite(points).all():
            return False

        left_eye, right_eye, nose, left_mouth, right_mouth = points

        # Eyes should be separated.
        eye_distance = np.linalg.norm(
            right_eye - left_eye
        )

        # Mouth corners should also be separated.
        mouth_distance = np.linalg.norm(
            right_mouth - left_mouth
        )

        if eye_distance < 1.0 or mouth_distance < 1.0:
            return False

        # Nose should generally be below the eye line.
        if nose[1] <= min(left_eye[1], right_eye[1]):
            return False

        # Mouth should generally be below the nose.
        if max(left_mouth[1], right_mouth[1]) <= nose[1]:
            return False

        return True

    @staticmethod
    def _calculate_area_ratio(
        face_width: int,
        face_height: int,
        image_width: int,
        image_height: int,
    ) -> float:

        face_area = face_width * face_height

        image_area = image_width * image_height

        return float(
            face_area / image_area
        )

    def _rejected_result(
        self,
        detection: FaceDetection,
        issues: list[str],
        face_width: int = 0,
        face_height: int = 0,
        area_ratio: float = 0.0,
        visible_ratio: float = 0.0,
    ) -> FaceQualityResult:

        return FaceQualityResult(
            status=QualityStatus.REJECT,
            quality_score=0.0,
            confidence=float(detection.confidence),
            face_width=face_width,
            face_height=face_height,
            face_area_ratio=area_ratio,
            visible_ratio=visible_ratio,
            blur_score=None,
            brightness=None,
            issues=tuple(issues),
        )

    def assess(
        self,
        image: LoadedImage,
        detection: FaceDetection,
    ) -> FaceQualityResult:

        self._validate_inputs(
            image,
            detection,
        )

        config = self.config

        issues = []

        image_width = image.width
        image_height = image.height

        coordinates = np.asarray(
            detection.bbox,
            dtype=np.float64,
        )

        if not np.isfinite(coordinates).all():

            return self._rejected_result(
                detection,
                ["invalid_bbox_coordinates"],
            )

        x1, y1, x2, y2 = coordinates

        if x2 <= x1 or y2 <= y1:

            return self._rejected_result(
                detection,
                ["invalid_bbox_dimensions"],
            )

        original_width = x2 - x1
        original_height = y2 - y1

        clipped_x1 = max(0, int(np.floor(x1)))
        clipped_y1 = max(0, int(np.floor(y1)))

        clipped_x2 = min(
            image_width,
            int(np.ceil(x2)),
        )

        clipped_y2 = min(
            image_height,
            int(np.ceil(y2)),
        )

        clipped_width = max(
            0,
            clipped_x2 - clipped_x1,
        )

        clipped_height = max(
            0,
            clipped_y2 - clipped_y1,
        )

        original_area = original_width * original_height

        visible_area = clipped_width * clipped_height

        visible_ratio = (
            visible_area / original_area
            if original_area > 0
            else 0.0
        )

        area_ratio = self._calculate_area_ratio(
            clipped_width,
            clipped_height,
            image_width,
            image_height,
        )

        if visible_ratio < config.minimum_visible_ratio:

            return self._rejected_result(
                detection,
                ["face_mostly_outside_image"],
                clipped_width,
                clipped_height,
                area_ratio,
                visible_ratio,
            )

        if (
            clipped_width < config.minimum_rejection_size
            or clipped_height < config.minimum_rejection_size
        ):

            return self._rejected_result(
                detection,
                ["face_too_small"],
                clipped_width,
                clipped_height,
                area_ratio,
                visible_ratio,
            )

        confidence = float(detection.confidence)

        if (
            not np.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):

            return self._rejected_result(
                detection,
                ["invalid_detection_confidence"],
                clipped_width,
                clipped_height,
                area_ratio,
                visible_ratio,
            )

        if confidence < config.minimum_confidence:

            return self._rejected_result(
                detection,
                ["low_detection_confidence"],
                clipped_width,
                clipped_height,
                area_ratio,
                visible_ratio,
            )

        face_crop = image.image[
            clipped_y1:clipped_y2,
            clipped_x1:clipped_x2,
        ]

        if face_crop.size == 0:

            return self._rejected_result(
                detection,
                ["empty_face_crop"],
                clipped_width,
                clipped_height,
                area_ratio,
                visible_ratio,
            )

        blur_score = self._calculate_blur_score(
            face_crop
        )

        brightness = self._calculate_brightness(
            face_crop
        )

        if (
            clipped_width < config.minimum_face_size
            or clipped_height < config.minimum_face_size
        ):
            issues.append("face_below_recommended_size")

        if confidence < config.recommended_confidence:
            issues.append("moderate_detection_confidence")

        if blur_score < config.minimum_blur_score:
            issues.append("severely_blurred_face")

        elif blur_score < config.recommended_blur_score:
            issues.append("slightly_blurred_face")

        if brightness < config.minimum_brightness:
            issues.append("underexposed_face")

        elif brightness > config.maximum_brightness:
            issues.append("overexposed_face")

        if visible_ratio < 0.95:
            issues.append("partially_clipped_face")

        if not self._validate_landmarks(detection):
            issues.append("invalid_or_missing_landmarks")

        # Quality score: weighted heuristic, not a probability.
        confidence_score = confidence * 25.0

        size_score = min(
            1.0,
            min(clipped_width, clipped_height)
            / config.minimum_face_size,
        ) * 20.0

        blur_score_normalized = min(
            1.0,
            blur_score / config.recommended_blur_score,
        ) * 25.0

        brightness_score = max(
            0.0,
            1.0 - abs(brightness - 127.5) / 127.5,
        ) * 15.0

        visibility_score = visible_ratio * 10.0

        landmark_score = (
            5.0
            if self._validate_landmarks(detection)
            else 0.0
        )

        quality_score = sum(
            [
                confidence_score,
                size_score,
                blur_score_normalized,
                brightness_score,
                visibility_score,
                landmark_score,
            ]
        )

        quality_score = round(
            float(np.clip(quality_score, 0.0, 100.0)),
            2,
        )

        if issues:
            status = QualityStatus.REVIEW
        else:
            status = QualityStatus.ACCEPT

        return FaceQualityResult(
            status=status,
            quality_score=quality_score,
            confidence=confidence,
            face_width=clipped_width,
            face_height=clipped_height,
            face_area_ratio=area_ratio,
            visible_ratio=float(visible_ratio),
            blur_score=blur_score,
            brightness=brightness,
            issues=tuple(issues),
        )

    def assess_many(
        self,
        image: LoadedImage,
        detections: tuple[FaceDetection, ...],
    ) -> tuple[FaceQualityResult, ...]:

        if not isinstance(detections, (tuple, list)):
            raise TypeError(
                "Detections must be a tuple or list."
            )

        return tuple(
            self.assess(image, detection)
            for detection in detections
        )