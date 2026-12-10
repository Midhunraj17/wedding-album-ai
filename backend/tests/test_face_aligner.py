import cv2
import numpy as np
import pytest

from backend.services.detector import (
    FaceDetection,
    FacialLandmarks,
)

from backend.services.face_aligner import (
    AlignedFace,
    FaceAligner,
    FaceAlignmentError,
)

from backend.services.image_loader import LoadedImage


def create_image(
    width=640,
    height=480,
):

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )

    # Add visual features for warp validation.
    cv2.circle(
        image,
        (320, 240),
        100,
        (255, 255, 255),
        3,
    )

    return LoadedImage(
        image=image,
        width=width,
        height=height,
        format="JPEG",
        source_name="test.jpg",
    )


def create_detection():

    landmarks = FacialLandmarks(
        left_eye=(260.0, 190.0),
        right_eye=(380.0, 190.0),
        nose=(320.0, 250.0),
        left_mouth=(275.0, 310.0),
        right_mouth=(365.0, 310.0),
    )

    return FaceDetection(
        x1=200.0,
        y1=130.0,
        x2=440.0,
        y2=370.0,
        confidence=0.98,
        landmarks=landmarks,
    )


@pytest.fixture
def aligner():

    return FaceAligner()


@pytest.fixture
def loaded_image():

    return create_image()


@pytest.fixture
def detection():

    return create_detection()


def test_default_output_size(aligner):

    assert aligner.output_size == 112


def test_reference_template_shape(aligner):

    assert aligner.reference_landmarks.shape == (5, 2)


def test_reference_template_uses_float32(aligner):

    assert aligner.reference_landmarks.dtype == np.float32


def test_reference_template_is_scaled_correctly():

    aligner = FaceAligner(
        output_size=224
    )

    np.testing.assert_allclose(
        aligner.reference_landmarks,
        FaceAligner.ARCFACE_TEMPLATE * 2,
    )


def test_alignment_returns_aligned_face(
    aligner,
    loaded_image,
    detection,
):

    result = aligner.align(
        loaded_image,
        detection,
    )

    assert isinstance(result, AlignedFace)


def test_aligned_face_has_expected_dimensions(
    aligner,
    loaded_image,
    detection,
):

    result = aligner.align(
        loaded_image,
        detection,
    )

    assert result.image.shape == (112, 112, 3)

    assert result.width == 112

    assert result.height == 112


def test_aligned_face_uses_uint8(
    aligner,
    loaded_image,
    detection,
):

    result = aligner.align(
        loaded_image,
        detection,
    )

    assert result.image.dtype == np.uint8


def test_aligned_face_is_contiguous(
    aligner,
    loaded_image,
    detection,
):

    result = aligner.align(
        loaded_image,
        detection,
    )

    assert result.image.flags["C_CONTIGUOUS"]


def test_aligned_face_contains_finite_pixels(
    aligner,
    loaded_image,
    detection,
):

    result = aligner.align(
        loaded_image,
        detection,
    )

    assert np.isfinite(result.image).all()


def test_transformation_matrix_shape(
    aligner,
    loaded_image,
    detection,
):

    result = aligner.align(
        loaded_image,
        detection,
    )

    assert result.transformation_matrix.shape == (2, 3)


def test_aligned_landmarks_match_reference_template(
    aligner,
    loaded_image,
    detection,
):

    result = aligner.align(
        loaded_image,
        detection,
    )

    # Similarity transformation is an approximation.
    # Synthetic landmarks may not perfectly match the
    # proportions of the ArcFace reference template.
    np.testing.assert_allclose(
        result.landmarks,
        aligner.reference_landmarks,
        atol=2.0,
    )


def test_source_bbox_is_preserved(
    aligner,
    loaded_image,
    detection,
):

    result = aligner.align(
        loaded_image,
        detection,
    )

    assert result.source_bbox == detection.bbox


def test_detection_confidence_is_preserved(
    aligner,
    loaded_image,
    detection,
):

    result = aligner.align(
        loaded_image,
        detection,
    )

    assert result.confidence == detection.confidence


def test_missing_landmarks_raise_error(
    aligner,
    loaded_image,
):

    detection = FaceDetection(
        x1=100,
        y1=100,
        x2=200,
        y2=200,
        confidence=0.95,
        landmarks=None,
    )

    with pytest.raises(FaceAlignmentError):

        aligner.align(
            loaded_image,
            detection,
        )


def test_invalid_image_type_raises_error(
    aligner,
    detection,
):

    with pytest.raises(TypeError):

        aligner.align(
            np.zeros((100, 100, 3), dtype=np.uint8),
            detection,
        )


def test_invalid_image_dimensions_raise_error(
    aligner,
    detection,
):

    image = create_image()

    invalid_image = LoadedImage(
        image=image.image,
        width=100,
        height=100,
        format="JPEG",
        source_name="invalid.jpg",
    )

    with pytest.raises(FaceAlignmentError):

        aligner.align(
            invalid_image,
            detection,
        )


def test_invalid_detection_type_raises_error(
    aligner,
    loaded_image,
):

    with pytest.raises(TypeError):

        aligner.align(
            loaded_image,
            "invalid",
        )


def test_invalid_bbox_raises_error(
    aligner,
    loaded_image,
):

    detection = FaceDetection(
        x1=200,
        y1=200,
        x2=100,
        y2=100,
        confidence=0.95,
        landmarks=FacialLandmarks(
            left_eye=(120, 120),
            right_eye=(150, 120),
            nose=(135, 140),
            left_mouth=(125, 160),
            right_mouth=(145, 160),
        ),
    )

    with pytest.raises(FaceAlignmentError):

        aligner.align(
            loaded_image,
            detection,
        )


def test_invalid_confidence_raises_error(
    aligner,
    loaded_image,
):

    detection = FaceDetection(
        x1=100,
        y1=100,
        x2=200,
        y2=200,
        confidence=1.5,
        landmarks=FacialLandmarks(
            left_eye=(120, 120),
            right_eye=(150, 120),
            nose=(135, 140),
            left_mouth=(125, 160),
            right_mouth=(145, 160),
        ),
    )

    with pytest.raises(FaceAlignmentError):

        aligner.align(
            loaded_image,
            detection,
        )


def test_invalid_output_size_raises_error():

    with pytest.raises(ValueError):

        FaceAligner(
            output_size=0
        )


def test_custom_output_size(
    loaded_image,
    detection,
):

    aligner = FaceAligner(
        output_size=224
    )

    result = aligner.align(
        loaded_image,
        detection,
    )

    assert result.image.shape == (224, 224, 3)


def test_align_many_returns_multiple_faces(
    aligner,
    loaded_image,
    detection,
):

    results = aligner.align_many(
        loaded_image,
        (detection, detection),
    )

    assert len(results) == 2

    assert all(
        isinstance(item, AlignedFace)
        for item in results
    )


def test_align_many_handles_empty_input(
    aligner,
    loaded_image,
):

    results = aligner.align_many(
        loaded_image,
        (),
    )

    assert results == ()


def test_align_many_rejects_invalid_input(
    aligner,
    loaded_image,
):

    with pytest.raises(TypeError):

        aligner.align_many(
            loaded_image,
            "invalid",
        )