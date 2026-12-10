from io import BytesIO

import numpy as np
import pytest

from PIL import Image

from backend.services.image_loader import (
    ImageLoader,
    ImageLoadError,
    UnsupportedImageFormatError,
    CorruptedImageError,
    ImageSizeLimitError,
)


def create_test_image(
    image_format="JPEG",
    size=(100, 80),
    color=(255, 0, 0),
):

    image = Image.new(
        "RGB",
        size,
        color,
    )

    buffer = BytesIO()

    image.save(
        buffer,
        format=image_format,
    )

    return buffer.getvalue()


@pytest.fixture
def loader():

    return ImageLoader(
        max_file_size_bytes=1024 * 1024,
        max_image_pixels=1_000_000,
    )


def test_loads_jpeg_image(loader):

    image_bytes = create_test_image("JPEG")

    result = loader.load_bytes(
        image_bytes,
        "wedding.jpg",
    )

    assert result.format == "JPEG"

    assert result.width == 100

    assert result.height == 80

    assert result.image.shape == (80, 100, 3)

    assert result.image.dtype == np.uint8


def test_loads_png_image(loader):

    image_bytes = create_test_image("PNG")

    result = loader.load_bytes(
        image_bytes,
        "wedding.png",
    )

    assert result.format == "PNG"

    assert result.image.shape == (80, 100, 3)


def test_loads_webp_image(loader):

    image_bytes = create_test_image("WEBP")

    result = loader.load_bytes(
        image_bytes,
        "wedding.webp",
    )

    assert result.format == "WEBP"

    assert result.image.shape == (80, 100, 3)


def test_loads_jpeg_extension_variants(loader):

    image_bytes = create_test_image("JPEG")

    result = loader.load_bytes(
        image_bytes,
        "wedding.jpeg",
    )

    assert result.format == "JPEG"


def test_returns_rgb_image(loader):

    image_bytes = create_test_image(
        "PNG",
        color=(255, 0, 0),
    )

    result = loader.load_bytes(
        image_bytes,
        "red.png",
    )

    pixel = result.image[0, 0]

    np.testing.assert_array_equal(
        pixel,
        np.array([255, 0, 0], dtype=np.uint8),
    )


def test_loads_image_from_disk(loader, tmp_path):

    image_path = tmp_path / "wedding.jpg"

    image_path.write_bytes(
        create_test_image("JPEG")
    )

    result = loader.load_path(image_path)

    assert result.width == 100

    assert result.height == 80

    assert result.source_name == "wedding.jpg"


def test_missing_file_raises_error(loader, tmp_path):

    image_path = tmp_path / "missing.jpg"

    with pytest.raises(FileNotFoundError):
        loader.load_path(image_path)


def test_unsupported_extension_raises_error(loader):

    image_bytes = create_test_image("JPEG")

    with pytest.raises(UnsupportedImageFormatError):
        loader.load_bytes(
            image_bytes,
            "wedding.gif",
        )


def test_extension_format_mismatch_raises_error(loader):

    png_bytes = create_test_image("PNG")

    with pytest.raises(UnsupportedImageFormatError):
        loader.load_bytes(
            png_bytes,
            "wedding.jpg",
        )


def test_corrupted_image_raises_error(loader):

    corrupted_bytes = b"this is not a valid image"

    with pytest.raises(CorruptedImageError):
        loader.load_bytes(
            corrupted_bytes,
            "corrupted.jpg",
        )


def test_empty_image_raises_error(loader):

    with pytest.raises(CorruptedImageError):
        loader.load_bytes(
            b"",
            "empty.jpg",
        )


def test_file_size_limit_is_enforced():

    loader = ImageLoader(
        max_file_size_bytes=100,
        max_image_pixels=1_000_000,
    )

    image_bytes = create_test_image("JPEG")

    with pytest.raises(ImageSizeLimitError):
        loader.load_bytes(
            image_bytes,
            "large.jpg",
        )


def test_pixel_limit_is_enforced():

    loader = ImageLoader(
        max_file_size_bytes=1024 * 1024,
        max_image_pixels=100,
    )

    image_bytes = create_test_image(
        "PNG",
        size=(100, 80),
    )

    with pytest.raises(ImageSizeLimitError):
        loader.load_bytes(
            image_bytes,
            "large.png",
        )


def test_invalid_input_type_raises_error(loader):

    with pytest.raises(TypeError):
        loader.load_bytes(
            "not bytes",
            "wedding.jpg",
        )


def test_invalid_maximum_file_size_raises_error():

    with pytest.raises(ValueError):
        ImageLoader(
            max_file_size_bytes=0,
        )


def test_invalid_maximum_pixel_count_raises_error():

    with pytest.raises(ValueError):
        ImageLoader(
            max_image_pixels=0,
        )


def test_exif_orientation_is_corrected(loader):

    image = Image.new(
        "RGB",
        (100, 50),
        (0, 255, 0),
    )

    exif = Image.Exif()

    exif[274] = 6

    buffer = BytesIO()

    image.save(
        buffer,
        format="JPEG",
        exif=exif,
    )

    result = loader.load_bytes(
        buffer.getvalue(),
        "rotated.jpg",
    )

    assert result.width == 50

    assert result.height == 100

    assert result.image.shape == (100, 50, 3)


def test_loaded_array_is_contiguous(loader):

    image_bytes = create_test_image("PNG")

    result = loader.load_bytes(
        image_bytes,
        "wedding.png",
    )

    assert result.image.flags["C_CONTIGUOUS"]