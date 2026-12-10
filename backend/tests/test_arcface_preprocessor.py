import numpy as np
import pytest

from backend.services.face_aligner import AlignedFace

from backend.services.arcface_preprocessor import (
    ArcFacePreprocessor,
    ArcFacePreprocessingError,
)


def create_aligned_face(
    color=(255, 0, 0),
    width=112,
    height=112,
):

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )

    image[:, :] = color

    return AlignedFace(
        image=image,
        width=width,
        height=height,
        source_bbox=(10.0, 10.0, 100.0, 100.0),
        confidence=0.95,
        landmarks=np.zeros((5, 2), dtype=np.float32),
        transformation_matrix=np.eye(
            2, 3, dtype=np.float32
        ),
    )


@pytest.fixture
def preprocessor():

    return ArcFacePreprocessor()


def test_output_tensor_shape(preprocessor):

    face = create_aligned_face()

    result = preprocessor.preprocess(face)

    assert result.tensor.shape == (
        1, 3, 112, 112
    )


def test_output_tensor_dtype(preprocessor):

    face = create_aligned_face()

    result = preprocessor.preprocess(face)

    assert result.tensor.dtype == np.float32


def test_output_tensor_is_contiguous(preprocessor):

    face = create_aligned_face()

    result = preprocessor.preprocess(face)

    assert result.tensor.flags["C_CONTIGUOUS"]


def test_output_tensor_contains_finite_values(preprocessor):

    face = create_aligned_face()

    result = preprocessor.preprocess(face)

    assert np.isfinite(result.tensor).all()


def test_default_color_order_is_bgr(preprocessor):

    assert preprocessor.color_order == "BGR"


def test_rgb_to_bgr_conversion():

    preprocessor = ArcFacePreprocessor(
        color_order="BGR",
    )

    face = create_aligned_face(
        color=(255, 0, 0),
    )

    result = preprocessor.preprocess(face)

    expected = np.array(
        [
            (0.0 - 127.5) / 127.5,
            (0.0 - 127.5) / 127.5,
            (255.0 - 127.5) / 127.5,
        ],
        dtype=np.float32,
    )

    actual = result.tensor[0, :, 50, 50]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-6,
    )


def test_rgb_channel_order_preserves_channels():

    preprocessor = ArcFacePreprocessor(
        color_order="RGB",
    )

    face = create_aligned_face(
        color=(255, 0, 0),
    )

    result = preprocessor.preprocess(face)

    expected = np.array(
        [
            1.0,
            -1.0,
            -1.0,
        ],
        dtype=np.float32,
    )

    np.testing.assert_allclose(
        result.tensor[0, :, 50, 50],
        expected,
        atol=1e-6,
    )


def test_black_pixel_normalization(preprocessor):

    face = create_aligned_face(
        color=(0, 0, 0),
    )

    result = preprocessor.preprocess(face)

    np.testing.assert_allclose(
        result.tensor[0, :, 50, 50],
        np.array(
            [-1.0, -1.0, -1.0],
            dtype=np.float32,
        ),
        atol=1e-6,
    )


def test_white_pixel_normalization(preprocessor):

    face = create_aligned_face(
        color=(255, 255, 255),
    )

    result = preprocessor.preprocess(face)

    np.testing.assert_allclose(
        result.tensor[0, :, 50, 50],
        np.array(
            [1.0, 1.0, 1.0],
            dtype=np.float32,
        ),
        atol=1e-6,
    )


def test_zero_pixel_normalization(preprocessor):

    face = create_aligned_face(
        color=(127, 127, 127),
    )

    result = preprocessor.preprocess(face)

    expected = (
        127.0 - 127.5
    ) / 127.5

    np.testing.assert_allclose(
        result.tensor[0, :, 50, 50],
        np.array(
            [expected] * 3,
            dtype=np.float32,
        ),
        atol=1e-6,
    )


def test_custom_normalization_values():

    preprocessor = ArcFacePreprocessor(
        pixel_mean=100.0,
        pixel_std=50.0,
    )

    face = create_aligned_face(
        color=(150, 150, 150),
    )

    result = preprocessor.preprocess(face)

    np.testing.assert_allclose(
        result.tensor[0, :, 50, 50],
        np.ones(3, dtype=np.float32),
        atol=1e-6,
    )


def test_batch_preprocessing():

    preprocessor = ArcFacePreprocessor()

    faces = [
        create_aligned_face(
            color=(255, 0, 0)
        ),
        create_aligned_face(
            color=(0, 255, 0)
        ),
        create_aligned_face(
            color=(0, 0, 255)
        ),
    ]

    result = preprocessor.preprocess_many(
        faces
    )

    assert result.tensor.shape == (
        3, 3, 112, 112
    )

    assert result.face_count == 3

    assert result.tensor.dtype == np.float32

    assert np.isfinite(result.tensor).all()


def test_batch_tensor_is_contiguous():

    preprocessor = ArcFacePreprocessor()

    faces = [
        create_aligned_face(),
        create_aligned_face(),
    ]

    result = preprocessor.preprocess_many(
        faces
    )

    assert result.tensor.flags["C_CONTIGUOUS"]


def test_empty_batch_raises_error():

    preprocessor = ArcFacePreprocessor()

    with pytest.raises(ArcFacePreprocessingError):
        preprocessor.preprocess_many([])


def test_invalid_input_type_raises_error(preprocessor):

    with pytest.raises(TypeError):
        preprocessor.preprocess(
            np.zeros(
                (112, 112, 3),
                dtype=np.uint8,
            )
        )


def test_invalid_image_dtype_raises_error(preprocessor):

    face = create_aligned_face()

    invalid_face = AlignedFace(
        image=face.image.astype(np.float32),
        width=112,
        height=112,
        source_bbox=face.source_bbox,
        confidence=face.confidence,
        landmarks=face.landmarks,
        transformation_matrix=face.transformation_matrix,
    )

    with pytest.raises(ArcFacePreprocessingError):
        preprocessor.preprocess(invalid_face)


def test_invalid_channel_count_raises_error(preprocessor):

    face = create_aligned_face()

    invalid_face = AlignedFace(
        image=np.zeros(
            (112, 112),
            dtype=np.uint8,
        ),
        width=112,
        height=112,
        source_bbox=face.source_bbox,
        confidence=face.confidence,
        landmarks=face.landmarks,
        transformation_matrix=face.transformation_matrix,
    )

    with pytest.raises(ArcFacePreprocessingError):
        preprocessor.preprocess(invalid_face)


def test_wrong_aligned_dimensions_raise_error(preprocessor):

    face = create_aligned_face(
        width=224,
        height=224,
    )

    with pytest.raises(ArcFacePreprocessingError):
        preprocessor.preprocess(face)


def test_invalid_color_order_raises_error():

    with pytest.raises(ValueError):
        ArcFacePreprocessor(
            color_order="XYZ",
        )


def test_invalid_pixel_standard_deviation_raises_error():

    with pytest.raises(ValueError):
        ArcFacePreprocessor(
            pixel_std=0,
        )


def test_negative_pixel_standard_deviation_raises_error():

    with pytest.raises(ValueError):
        ArcFacePreprocessor(
            pixel_std=-1,
        )


def test_invalid_input_width_raises_error():

    with pytest.raises(ValueError):
        ArcFacePreprocessor(
            input_width=0,
        )


def test_invalid_input_height_raises_error():

    with pytest.raises(ValueError):
        ArcFacePreprocessor(
            input_height=-1,
        )