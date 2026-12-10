from dataclasses import dataclass

import cv2
import numpy as np

from backend.config import settings
from backend.services.image_loader import LoadedImage


class ImagePreprocessingError(Exception):
    """Base exception for image preprocessing failures."""


@dataclass(frozen=True)
class PreprocessedImage:

    tensor: np.ndarray

    original_width: int
    original_height: int

    resized_width: int
    resized_height: int

    scale: float

    pad_left: int
    pad_top: int

    input_width: int
    input_height: int


class ImagePreprocessor:

    def __init__(
        self,
        input_width: int | None = None,
        input_height: int | None = None,
        pixel_mean: float | None = None,
        pixel_std: float | None = None,
        padding_value: int | None = None,
    ):

        self.input_width = (
            input_width
            if input_width is not None
            else settings.scrfd_input_width
        )

        self.input_height = (
            input_height
            if input_height is not None
            else settings.scrfd_input_height
        )

        self.pixel_mean = (
            pixel_mean
            if pixel_mean is not None
            else settings.scrfd_pixel_mean
        )

        self.pixel_std = (
            pixel_std
            if pixel_std is not None
            else settings.scrfd_pixel_std
        )

        self.padding_value = (
            padding_value
            if padding_value is not None
            else settings.scrfd_padding_value
        )

        self._validate_configuration()

    def _validate_configuration(self):

        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError(
                "Input dimensions must be greater than zero."
            )

        if self.pixel_std <= 0:
            raise ValueError(
                "Pixel standard deviation must be greater than zero."
            )

        if not np.isfinite(self.pixel_mean):
            raise ValueError("Pixel mean must be finite.")

        if not np.isfinite(self.pixel_std):
            raise ValueError("Pixel standard deviation must be finite.")

        if not 0 <= self.padding_value <= 255:
            raise ValueError(
                "Padding value must be between 0 and 255."
            )

    def preprocess(
        self,
        loaded_image: LoadedImage,
    ) -> PreprocessedImage:

        if not isinstance(loaded_image, LoadedImage):
            raise TypeError(
                "Input must be a LoadedImage instance."
            )

        image = loaded_image.image

        if not isinstance(image, np.ndarray):
            raise ImagePreprocessingError(
                "Image must be a NumPy array."
            )

        if image.dtype != np.uint8:
            raise ImagePreprocessingError(
                "Input image must use uint8 pixel values."
            )

        if image.ndim != 3 or image.shape[2] != 3:
            raise ImagePreprocessingError(
                "Input image must have shape (height, width, 3)."
            )

        if image.shape[:2] != (
            loaded_image.height,
            loaded_image.width,
        ):
            raise ImagePreprocessingError(
                "Image dimensions do not match metadata."
            )

        original_height, original_width = image.shape[:2]

        if original_width <= 0 or original_height <= 0:
            raise ImagePreprocessingError(
                "Image dimensions must be greater than zero."
            )

        # Preserve aspect ratio.
        scale = min(
            self.input_width / original_width,
            self.input_height / original_height,
        )

        if not np.isfinite(scale) or scale <= 0:
            raise ImagePreprocessingError(
                "Calculated resize scale is invalid."
            )

        resized_width = max(
            1,
            min(
                self.input_width,
                int(round(original_width * scale)),
            ),
        )

        resized_height = max(
            1,
            min(
                self.input_height,
                int(round(original_height * scale)),
            ),
        )

        interpolation = (
            cv2.INTER_AREA
            if scale < 1.0
            else cv2.INTER_LINEAR
        )

        try:

            resized_rgb = cv2.resize(
                image,
                (resized_width, resized_height),
                interpolation=interpolation,
            )

        except cv2.error as exc:
            raise ImagePreprocessingError(
                f"Image resizing failed: {exc}"
            ) from exc

        # LoadedImage is already RGB.
        # SCRFD reference preprocessing expects RGB.
        canvas = np.full(
            (
                self.input_height,
                self.input_width,
                3,
            ),
            fill_value=self.padding_value,
            dtype=np.uint8,
        )

        pad_left = 0
        pad_top = 0

        canvas[
            pad_top:pad_top + resized_height,
            pad_left:pad_left + resized_width,
        ] = resized_rgb

        float_image = canvas.astype(np.float32)

        normalized = (
            float_image - self.pixel_mean
        ) / self.pixel_std

        chw_image = np.transpose(
            normalized,
            (2, 0, 1),
        )

        tensor = np.expand_dims(
            chw_image,
            axis=0,
        )

        tensor = np.ascontiguousarray(
            tensor,
            dtype=np.float32,
        )

        if not np.isfinite(tensor).all():
            raise ImagePreprocessingError(
                "Tensor contains NaN or infinite values."
            )

        return PreprocessedImage(
            tensor=tensor,
            original_width=original_width,
            original_height=original_height,
            resized_width=resized_width,
            resized_height=resized_height,
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
            input_width=self.input_width,
            input_height=self.input_height,
        )