from dataclasses import dataclass

import cv2
import numpy as np

from backend.config import settings
from backend.services.face_aligner import AlignedFace


class ArcFacePreprocessingError(Exception):
    """Base exception for ArcFace preprocessing failures."""


@dataclass(frozen=True)
class PreprocessedFace:

    tensor: np.ndarray

    width: int
    height: int

    color_order: str

    pixel_mean: float
    pixel_std: float


@dataclass(frozen=True)
class PreprocessedFaceBatch:

    tensor: np.ndarray

    face_count: int

    width: int
    height: int

    color_order: str

    pixel_mean: float
    pixel_std: float


class ArcFacePreprocessor:

    def __init__(
        self,
        input_width: int | None = None,
        input_height: int | None = None,
        color_order: str | None = None,
        pixel_mean: float | None = None,
        pixel_std: float | None = None,
    ):

        self.input_width = (
            input_width
            if input_width is not None
            else settings.arcface_input_width
        )

        self.input_height = (
            input_height
            if input_height is not None
            else settings.arcface_input_height
        )

        self.color_order = (
            color_order
            if color_order is not None
            else settings.arcface_color_order
        ).upper()

        self.pixel_mean = (
            pixel_mean
            if pixel_mean is not None
            else settings.arcface_pixel_mean
        )

        self.pixel_std = (
            pixel_std
            if pixel_std is not None
            else settings.arcface_pixel_std
        )

        self._validate_configuration()

    def _validate_configuration(self):

        if (
            not isinstance(self.input_width, int)
            or isinstance(self.input_width, bool)
            or self.input_width <= 0
        ):
            raise ValueError(
                "Input width must be a positive integer."
            )

        if (
            not isinstance(self.input_height, int)
            or isinstance(self.input_height, bool)
            or self.input_height <= 0
        ):
            raise ValueError(
                "Input height must be a positive integer."
            )

        if self.color_order not in {"RGB", "BGR"}:
            raise ValueError(
                "Color order must be either RGB or BGR."
            )

        if not np.isfinite(self.pixel_mean):
            raise ValueError(
                "Pixel mean must be finite."
            )

        if (
            not np.isfinite(self.pixel_std)
            or self.pixel_std <= 0
        ):
            raise ValueError(
                "Pixel standard deviation must be finite and positive."
            )

    def _validate_face(
        self,
        aligned_face: AlignedFace,
    ) -> np.ndarray:

        if not isinstance(aligned_face, AlignedFace):
            raise TypeError(
                "Input must be an AlignedFace instance."
            )

        image = aligned_face.image

        if not isinstance(image, np.ndarray):
            raise ArcFacePreprocessingError(
                "Aligned face must contain a NumPy array."
            )

        if image.dtype != np.uint8:
            raise ArcFacePreprocessingError(
                "Aligned face must use uint8 pixel values."
            )

        if image.ndim != 3 or image.shape[2] != 3:
            raise ArcFacePreprocessingError(
                "Aligned face must have shape (height, width, 3)."
            )

        if image.shape[:2] != (
            aligned_face.height,
            aligned_face.width,
        ):
            raise ArcFacePreprocessingError(
                "Image dimensions do not match AlignedFace metadata."
            )

        if (
            aligned_face.width != self.input_width
            or aligned_face.height != self.input_height
        ):
            raise ArcFacePreprocessingError(
                f"Expected aligned face dimensions "
                f"{self.input_width}x{self.input_height}, "
                f"received {aligned_face.width}x{aligned_face.height}."
            )

        return image

    def preprocess(
        self,
        aligned_face: AlignedFace,
    ) -> PreprocessedFace:

        image = self._validate_face(
            aligned_face
        )

        # FaceAligner produces RGB images.
        # Convert only when the ArcFace model expects BGR.

        if self.color_order == "BGR":

            processed_image = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR,
            )

        else:

            processed_image = image.copy()

        float_image = processed_image.astype(
            np.float32
        )

        # ArcFace normalization.
        normalized_image = (
            float_image - self.pixel_mean
        ) / self.pixel_std

        # HWC -> CHW.
        chw_image = np.transpose(
            normalized_image,
            (2, 0, 1),
        )

        # CHW -> NCHW.
        tensor = np.expand_dims(
            chw_image,
            axis=0,
        )

        tensor = np.ascontiguousarray(
            tensor,
            dtype=np.float32,
        )

        if tensor.shape != (
            1,
            3,
            self.input_height,
            self.input_width,
        ):
            raise ArcFacePreprocessingError(
                f"Unexpected tensor shape: {tensor.shape}."
            )

        if not np.isfinite(tensor).all():
            raise ArcFacePreprocessingError(
                "Preprocessed tensor contains NaN or infinite values."
            )

        return PreprocessedFace(
            tensor=tensor,
            width=self.input_width,
            height=self.input_height,
            color_order=self.color_order,
            pixel_mean=self.pixel_mean,
            pixel_std=self.pixel_std,
        )

    def preprocess_many(
        self,
        aligned_faces: tuple[AlignedFace, ...] | list[AlignedFace],
    ) -> PreprocessedFaceBatch:

        if not isinstance(aligned_faces, (tuple, list)):
            raise TypeError(
                "Aligned faces must be provided as a tuple or list."
            )

        if not aligned_faces:
            raise ArcFacePreprocessingError(
                "Cannot preprocess an empty face collection."
            )

        processed_tensors = []

        for aligned_face in aligned_faces:

            result = self.preprocess(
                aligned_face
            )

            processed_tensors.append(
                result.tensor[0]
            )

        batch_tensor = np.stack(
            processed_tensors,
            axis=0,
        )

        batch_tensor = np.ascontiguousarray(
            batch_tensor,
            dtype=np.float32,
        )

        expected_shape = (
            len(aligned_faces),
            3,
            self.input_height,
            self.input_width,
        )

        if batch_tensor.shape != expected_shape:
            raise ArcFacePreprocessingError(
                f"Unexpected batch shape: {batch_tensor.shape}. "
                f"Expected {expected_shape}."
            )

        if not np.isfinite(batch_tensor).all():
            raise ArcFacePreprocessingError(
                "Batch tensor contains NaN or infinite values."
            )

        return PreprocessedFaceBatch(
            tensor=batch_tensor,
            face_count=len(aligned_faces),
            width=self.input_width,
            height=self.input_height,
            color_order=self.color_order,
            pixel_mean=self.pixel_mean,
            pixel_std=self.pixel_std,
        )