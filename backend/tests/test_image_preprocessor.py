import numpy as np
import pytest

from backend.services.image_loader import LoadedImage
from backend.services.image_preprocessor import (
    ImagePreprocessor,
    ImagePreprocessingError,
)


@pytest.fixture
def preprocessor():

    return ImagePreprocessor(
        input_width=640,
        input_height=640,
    )


def create_loaded_image(
    width=1280,
    height=720,
    color=(255, 0, 0),
):

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )

    image[:, :] = color

    return LoadedImage(
        image=image,
        width=width,
        height=height,
        format="JPEG",
        source_name="test.jpg",
    )


def test_output_tensor_has_expected_shape(preprocessor):

    image = create_loaded_image()

    result = preprocessor.preprocess(image)

    assert result.tensor.shape == (1, 3, 640, 640)


def test_output_tensor_uses_float32(preprocessor):

    image = create_loaded_image()

    result = preprocessor.preprocess(image)

    assert result.tensor.dtype == np.float32


def test_output_tensor_is_contiguous(preprocessor):

    image = create_loaded_image()

    result = preprocessor.preprocess(image)

    assert result.tensor.flags["C_CONTIGUOUS"]


def test_output_tensor_contains_finite_values(preprocessor):

    image = create_loaded_image()

    result = preprocessor.preprocess(image)

    assert np.isfinite(result.tensor).all()


def test_aspect_ratio_is_preserved(preprocessor):

    image = create_loaded_image(
        width=1280,
        height=720,
    )

    result = preprocessor.preprocess(image)

    assert result.resized_width == 640

    assert result.resized_height == 360


def test_landscape_image_scale_is_correct(preprocessor):

    image = create_loaded_image(
        width=1280,
        height=720,
    )

    result = preprocessor.preprocess(image)

    assert result.scale == pytest.approx(0.5)


def test_portrait_image_is_resized_correctly(preprocessor):

    image = create_loaded_image(
        width=720,
        height=1280,
    )

    result = preprocessor.preprocess(image)

    assert result.resized_width == 360

    assert result.resized_height == 640


def test_square_image_is_resized_correctly(preprocessor):

    image = create_loaded_image(
        width=1000,
        height=1000,
    )

    result = preprocessor.preprocess(image)

    assert result.resized_width == 640

    assert result.resized_height == 640


def test_small_image_is_upscaled(preprocessor):

    image = create_loaded_image(
        width=320,
        height=240,
    )

    result = preprocessor.preprocess(image)

    assert result.resized_width == 640

    assert result.resized_height == 480

    assert result.scale == pytest.approx(2.0)


def test_original_dimensions_are_preserved(preprocessor):

    image = create_loaded_image(
        width=1920,
        height=1080,
    )

    result = preprocessor.preprocess(image)

    assert result.original_width == 1920

    assert result.original_height == 1080


def test_padding_metadata_is_correct(preprocessor):

    image = create_loaded_image(
        width=1280,
        height=720,
    )

    result = preprocessor.preprocess(image)

    assert result.pad_left == 0

    assert result.pad_top == 0

    assert result.input_width == 640

    assert result.input_height == 640


def test_padding_area_is_normalized_correctly(preprocessor):

    image = create_loaded_image(
        width=1280,
        height=720,
    )

    result = preprocessor.preprocess(image)

    expected_padding = (
        0.0 - 127.5
    ) / 128.0

    # The bottom area is padding because the resized
    # image occupies only 360 of the 640 rows.
    actual_padding = result.tensor[0, :, 500, 100]

    np.testing.assert_allclose(
        actual_padding,
        np.array(
            [expected_padding] * 3,
            dtype=np.float32,
        ),
        atol=1e-6,
    )


def test_rgb_to_bgr_conversion(preprocessor):

    image = create_loaded_image(
        width=640,
        height=640,
        color=(255, 0, 0),
    )

    result = preprocessor.preprocess(image)

    # RGB red becomes BGR [0, 0, 255].
    expected = np.array(
        [
            (0.0 - 127.5) / 128.0,
            (0.0 - 127.5) / 128.0,
            (255.0 - 127.5) / 128.0,
        ],
        dtype=np.float32,
    )

    actual = result.tensor[0, :, 100, 100]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-6,
    )


def test_normalization_of_black_pixels(preprocessor):

    image = create_loaded_image(
        width=640,
        height=640,
        color=(0, 0, 0),
    )

    result = preprocessor.preprocess(image)

    expected = (0.0 - 127.5) / 128.0

    np.testing.assert_allclose(
        result.tensor[0, :, 100, 100],
        np.array([expected] * 3, dtype=np.float32),
        atol=1e-6,
    )


def test_normalization_of_white_pixels(preprocessor):

    image = create_loaded_image(
        width=640,
        height=640,
        color=(255, 255, 255),
    )

    result = preprocessor.preprocess(image)

    expected = (255.0 - 127.5) / 128.0

    np.testing.assert_allclose(
        result.tensor[0, :, 100, 100],
        np.array([expected] * 3, dtype=np.float32),
        atol=1e-6,
    )


def test_invalid_input_type_raises_error(preprocessor):

    with pytest.raises(TypeError):
        preprocessor.preprocess(
            np.zeros((100, 100, 3), dtype=np.uint8)
        )


def test_invalid_image_dimensions_raise_error(preprocessor):

    image = create_loaded_image()

    invalid_image = LoadedImage(
        image=image.image,
        width=999,
        height=720,
        format="JPEG",
        source_name="invalid.jpg",
    )

    with pytest.raises(ImagePreprocessingError):
        preprocessor.preprocess(invalid_image)


def test_invalid_image_dtype_raises_error(preprocessor):

    image = create_loaded_image()

    invalid_image = LoadedImage(
        image=image.image.astype(np.float32),
        width=image.width,
        height=image.height,
        format=image.format,
        source_name=image.source_name,
    )

    with pytest.raises(ImagePreprocessingError):
        preprocessor.preprocess(invalid_image)


def test_invalid_channel_count_raises_error(preprocessor):

    image = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    invalid_image = LoadedImage(
        image=image,
        width=100,
        height=100,
        format="JPEG",
        source_name="invalid.jpg",
    )

    with pytest.raises(ImagePreprocessingError):
        preprocessor.preprocess(invalid_image)


def test_invalid_input_width_raises_error():

    with pytest.raises(ValueError):
        ImagePreprocessor(
            input_width=0,
        )


def test_invalid_input_height_raises_error():

    with pytest.raises(ValueError):
        ImagePreprocessor(
            input_height=-1,
        )


def test_invalid_pixel_standard_deviation_raises_error():

    with pytest.raises(ValueError):
        ImagePreprocessor(
            pixel_std=0,
        )


def test_custom_input_dimensions():

    preprocessor = ImagePreprocessor(
        input_width=320,
        input_height=320,
    )

    image = create_loaded_image(
        width=640,
        height=480,
    )

    result = preprocessor.preprocess(image)

    assert result.tensor.shape == (1, 3, 320, 320)

    assert result.input_width == 320

    assert result.input_height == 320