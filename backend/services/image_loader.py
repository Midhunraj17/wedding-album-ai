from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO
import warnings

import numpy as np
from PIL import (
    Image,
    ImageOps,
    UnidentifiedImageError,
)

from backend.config import settings


class ImageLoadError(Exception):
    """Base exception for image loading failures."""


class UnsupportedImageFormatError(ImageLoadError):
    """Raised when an image format is unsupported."""


class CorruptedImageError(ImageLoadError):
    """Raised when an image cannot be decoded."""


class ImageSizeLimitError(ImageLoadError):
    """Raised when an image exceeds configured size limits."""


@dataclass(frozen=True)
class LoadedImage:
    """
    Standardized representation of a loaded image.

    image:
        RGB uint8 NumPy array with shape (height, width, 3).

    width:
        Image width after EXIF orientation correction.

    height:
        Image height after EXIF orientation correction.

    format:
        Actual decoded image format.

    source_name:
        Original filename.
    """

    image: np.ndarray
    width: int
    height: int
    format: str
    source_name: str


class ImageLoader:

    SUPPORTED_FORMATS = {
        "JPEG": {".jpg", ".jpeg"},
        "PNG": {".png"},
        "WEBP": {".webp"},
    }

    FORMAT_TO_EXTENSION = {
        extension: image_format
        for image_format, extensions in SUPPORTED_FORMATS.items()
        for extension in extensions
    }

    def __init__(
        self,
        max_file_size_bytes: int | None = None,
        max_image_pixels: int = 80_000_000,
        allowed_extensions: list[str] | None = None,
    ):

        self.max_file_size_bytes = (
            max_file_size_bytes
            if max_file_size_bytes is not None
            else settings.max_upload_size_bytes
        )

        self.max_image_pixels = max_image_pixels

        self.allowed_extensions = {
            extension.lower()
            for extension in (
                allowed_extensions
                if allowed_extensions is not None
                else settings.allowed_image_extensions
            )
        }

        if self.max_file_size_bytes <= 0:
            raise ValueError(
                "Maximum file size must be greater than zero."
            )

        if self.max_image_pixels <= 0:
            raise ValueError(
                "Maximum image pixel count must be greater than zero."
            )

    def _validate_extension(self, filename: str) -> str:

        extension = Path(filename).suffix.lower()

        if not extension:
            raise UnsupportedImageFormatError(
                "Image filename does not contain an extension."
            )

        if extension not in self.allowed_extensions:
            raise UnsupportedImageFormatError(
                f"Unsupported image extension: {extension}"
            )

        if extension not in self.FORMAT_TO_EXTENSION:
            raise UnsupportedImageFormatError(
                f"No decoder mapping exists for extension: {extension}"
            )

        return extension

    def _validate_file_size(self, size: int) -> None:

        if size <= 0:
            raise CorruptedImageError(
                "Image file is empty."
            )

        if size > self.max_file_size_bytes:
            raise ImageSizeLimitError(
                f"Image size exceeds the maximum allowed size of "
                f"{self.max_file_size_bytes} bytes."
            )

    def load_path(
        self,
        image_path: str | Path,
    ) -> LoadedImage:
        """
        Load an image from a filesystem path.
        """

        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Image file not found: {path}"
            )

        if not path.is_file():
            raise ImageLoadError(
                f"Image path is not a regular file: {path}"
            )

        self._validate_extension(path.name)

        file_size = path.stat().st_size

        self._validate_file_size(file_size)

        try:
            image_bytes = path.read_bytes()

        except OSError as exc:
            raise ImageLoadError(
                f"Unable to read image file: {path}"
            ) from exc

        if len(image_bytes) != file_size:
            raise ImageLoadError(
                "Image file changed while being read."
            )

        return self.load_bytes(
            image_bytes,
            filename=path.name,
        )

    def load_bytes(
        self,
        image_bytes: bytes,
        filename: str,
    ) -> LoadedImage:
        """
        Load an image directly from bytes.

        Useful for API uploads and in-memory processing.
        """

        if not isinstance(image_bytes, bytes):
            raise TypeError(
                "Image data must be provided as bytes."
            )

        extension = self._validate_extension(filename)

        self._validate_file_size(len(image_bytes))

        expected_format = self.FORMAT_TO_EXTENSION[extension]

        try:

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "error",
                    Image.DecompressionBombWarning,
                )

                with Image.open(
                    BytesIO(image_bytes)
                ) as source:

                    actual_format = source.format

                    if actual_format not in self.SUPPORTED_FORMATS:
                        raise UnsupportedImageFormatError(
                            f"Unsupported decoded image format: "
                            f"{actual_format}"
                        )

                    if actual_format != expected_format:
                        raise UnsupportedImageFormatError(
                            f"File extension indicates {expected_format}, "
                            f"but actual image format is {actual_format}."
                        )

                    width, height = source.size

                    if width <= 0 or height <= 0:
                        raise CorruptedImageError(
                            "Image dimensions are invalid."
                        )

                    if width * height > self.max_image_pixels:
                        raise ImageSizeLimitError(
                            f"Image contains {width * height} pixels. "
                            f"Maximum allowed: {self.max_image_pixels}."
                        )

                    source.load()

                    oriented = ImageOps.exif_transpose(source)

                    rgb_image = oriented.convert("RGB")

                    image_array = np.asarray(
                        rgb_image,
                        dtype=np.uint8,
                    ).copy()

                    height, width = image_array.shape[:2]

        except ImageSizeLimitError:
            raise

        except UnsupportedImageFormatError:
            raise

        except Image.DecompressionBombError as exc:
            raise ImageSizeLimitError(
                "Image exceeds Pillow's decompression safety limit."
            ) from exc

        except Image.DecompressionBombWarning as exc:
            raise ImageSizeLimitError(
                "Image triggered a decompression-bomb warning."
            ) from exc

        except (
            UnidentifiedImageError,
            OSError,
            SyntaxError,
            ValueError,
        ) as exc:

            raise CorruptedImageError(
                f"Unable to decode image: {filename}"
            ) from exc

        if (
            image_array.ndim != 3
            or image_array.shape[2] != 3
            or image_array.dtype != np.uint8
        ):
            raise CorruptedImageError(
                "Decoded image does not have the expected RGB representation."
            )

        return LoadedImage(
            image=image_array,
            width=width,
            height=height,
            format=actual_format,
            source_name=filename,
        )