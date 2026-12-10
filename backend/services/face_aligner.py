from dataclasses import dataclass

import cv2
import numpy as np

from backend.services.detector import FaceDetection
from backend.services.image_loader import LoadedImage


class FaceAlignmentError(Exception):
    """Base exception for face alignment failures."""


@dataclass(frozen=True)
class AlignedFace:

    image: np.ndarray

    width: int
    height: int

    source_bbox: tuple[float, float, float, float]

    confidence: float

    landmarks: np.ndarray

    transformation_matrix: np.ndarray

    @property
    def shape(self):
        return self.image.shape


class FaceAligner:

    # Standard ArcFace five-point reference template.
    # Coordinates correspond to a 112 x 112 output.

    ARCFACE_TEMPLATE = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )

    def __init__(
        self,
        output_size: int = 112,
        border_value: int = 0,
    ):

        self.output_size = output_size
        self.border_value = border_value

        self._validate_configuration()

        scale = self.output_size / 112.0

        self.reference_landmarks = (
            self.ARCFACE_TEMPLATE * scale
        )

    def _validate_configuration(self):

        if (
            not isinstance(self.output_size, int)
            or isinstance(self.output_size, bool)
            or self.output_size < 32
        ):
            raise ValueError(
                "Output size must be an integer >= 32."
            )

        if (
            not isinstance(self.border_value, int)
            or not 0 <= self.border_value <= 255
        ):
            raise ValueError(
                "Border value must be between 0 and 255."
            )

    @staticmethod
    def _validate_image(
        loaded_image: LoadedImage,
    ):

        if not isinstance(loaded_image, LoadedImage):
            raise TypeError(
                "Input must be a LoadedImage instance."
            )

        image = loaded_image.image

        if not isinstance(image, np.ndarray):
            raise FaceAlignmentError(
                "Image must be a NumPy array."
            )

        if image.dtype != np.uint8:
            raise FaceAlignmentError(
                "Image must use uint8 pixel values."
            )

        if image.ndim != 3 or image.shape[2] != 3:
            raise FaceAlignmentError(
                "Image must have RGB shape (height, width, 3)."
            )

        if image.shape[:2] != (
            loaded_image.height,
            loaded_image.width,
        ):
            raise FaceAlignmentError(
                "Image dimensions do not match metadata."
            )

        if loaded_image.width <= 0 or loaded_image.height <= 0:
            raise FaceAlignmentError(
                "Image dimensions must be greater than zero."
            )

        return image

    @staticmethod
    def _validate_detection(
        detection: FaceDetection,
    ):

        if not isinstance(detection, FaceDetection):
            raise TypeError(
                "Detection must be a FaceDetection instance."
            )

        if detection.landmarks is None:
            raise FaceAlignmentError(
                "Cannot align face without facial landmarks."
            )

        if (
            detection.x2 <= detection.x1
            or detection.y2 <= detection.y1
        ):
            raise FaceAlignmentError(
                "Face bounding box is invalid."
            )

        if not np.isfinite(
            [
                detection.x1,
                detection.y1,
                detection.x2,
                detection.y2,
                detection.confidence,
            ]
        ).all():
            raise FaceAlignmentError(
                "Face detection contains invalid coordinates."
            )

        if not 0.0 <= detection.confidence <= 1.0:
            raise FaceAlignmentError(
                "Face confidence must be between 0 and 1."
            )

    @staticmethod
    def _estimate_transformation(
        source_landmarks: np.ndarray,
        target_landmarks: np.ndarray,
    ) -> np.ndarray:

        if source_landmarks.shape != (5, 2):
            raise FaceAlignmentError(
                "Source landmarks must have shape (5, 2)."
            )

        if target_landmarks.shape != (5, 2):
            raise FaceAlignmentError(
                "Target landmarks must have shape (5, 2)."
            )

        if (
            not np.isfinite(source_landmarks).all()
            or not np.isfinite(target_landmarks).all()
        ):
            raise FaceAlignmentError(
                "Landmarks contain invalid values."
            )

        try:

            matrix, inliers = cv2.estimateAffinePartial2D(
                source_landmarks,
                target_landmarks,
                method=cv2.LMEDS,
                refineIters=10,
            )

        except cv2.error as exc:

            raise FaceAlignmentError(
                f"Transformation estimation failed: {exc}"
            ) from exc

        if matrix is None:
            raise FaceAlignmentError(
                "Unable to estimate face transformation."
            )

        matrix = np.asarray(
            matrix,
            dtype=np.float32,
        )

        if matrix.shape != (2, 3):
            raise FaceAlignmentError(
                "Invalid transformation matrix shape."
            )

        if not np.isfinite(matrix).all():
            raise FaceAlignmentError(
                "Transformation matrix contains invalid values."
            )

        determinant = np.linalg.det(
            matrix[:, :2]
        )

        if (
            not np.isfinite(determinant)
            or determinant <= 1e-8
        ):
            raise FaceAlignmentError(
                "Transformation matrix is degenerate."
            )

        return matrix

    def align(
        self,
        loaded_image: LoadedImage,
        detection: FaceDetection,
    ) -> AlignedFace:

        image = self._validate_image(
            loaded_image
        )

        self._validate_detection(
            detection
        )

        source_landmarks = np.asarray(
            detection.landmarks.as_array,
            dtype=np.float32,
        )

        if source_landmarks.shape != (5, 2):
            raise FaceAlignmentError(
                "Exactly five facial landmarks are required."
            )

        if not np.isfinite(source_landmarks).all():
            raise FaceAlignmentError(
                "Facial landmarks contain invalid values."
            )

        # Estimate a similarity transformation:
        # rotation + uniform scaling + translation.

        matrix = self._estimate_transformation(
            source_landmarks,
            self.reference_landmarks,
        )

        # Transform the original RGB image into
        # the canonical face coordinate system.

        try:

            aligned_image = cv2.warpAffine(
                image,
                matrix,
                (
                    self.output_size,
                    self.output_size,
                ),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(
                    self.border_value,
                    self.border_value,
                    self.border_value,
                ),
            )

        except cv2.error as exc:

            raise FaceAlignmentError(
                f"Face image warping failed: {exc}"
            ) from exc

        if aligned_image is None:
            raise FaceAlignmentError(
                "Face alignment produced no output."
            )

        if aligned_image.shape != (
            self.output_size,
            self.output_size,
            3,
        ):
            raise FaceAlignmentError(
                "Aligned face has an unexpected shape."
            )

        if aligned_image.dtype != np.uint8:
            raise FaceAlignmentError(
                "Aligned face must use uint8 pixel values."
            )

        # Transform landmarks into the aligned coordinate system.

        aligned_landmarks = cv2.transform(
            source_landmarks.reshape(1, 5, 2),
            matrix,
        ).reshape(5, 2)

        if not np.isfinite(aligned_landmarks).all():
            raise FaceAlignmentError(
                "Aligned landmarks contain invalid values."
            )

        aligned_image = np.ascontiguousarray(
            aligned_image
        )

        matrix = np.ascontiguousarray(
            matrix
        )

        aligned_landmarks = np.ascontiguousarray(
            aligned_landmarks
        )

        return AlignedFace(
            image=aligned_image,
            width=self.output_size,
            height=self.output_size,
            source_bbox=detection.bbox,
            confidence=detection.confidence,
            landmarks=aligned_landmarks,
            transformation_matrix=matrix,
        )

    def align_many(
        self,
        loaded_image: LoadedImage,
        detections: tuple[FaceDetection, ...],
    ) -> tuple[AlignedFace, ...]:

        if not isinstance(detections, (tuple, list)):
            raise TypeError(
                "Detections must be a tuple or list."
            )

        aligned_faces = []

        for detection in detections:

            aligned_faces.append(
                self.align(
                    loaded_image,
                    detection,
                )
            )

        return tuple(aligned_faces)