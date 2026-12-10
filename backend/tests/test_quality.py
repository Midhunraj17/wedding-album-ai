import cv2
import numpy as np
import pytest

from backend.services.detector import (
    FaceDetection,
    FacialLandmarks,
)

from backend.services.image_loader import LoadedImage

from backend.services.quality import (
    FaceQualityAssessor,
    FaceQualityConfig,
    FaceQualityResult,
    QualityStatus,
)


def create_image(
    width=640,
    height=480,
    blurred=False,
    brightness=127,
):

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(height, width, 3),
        dtype=np.uint8,
    )

    if blurred:

        image = cv2.GaussianBlur(
            image,
            (31, 31),
            0,
        )

    image = np.clip(
        image.astype(np.int16) - 127 + brightness,
        0,
        255,
    ).astype(np.uint8)

    return LoadedImage(
        image=image,
        width=width,
        height=height,
        format="JPEG",
        source_name="quality_test.jpg",
    )


def create_detection(
    bbox=(200, 120, 440, 360),
    confidence=0.98,
    landmarks=True,
):

    facial_landmarks = None

    if landmarks:

        facial_landmarks = FacialLandmarks(
            left_eye=(260.0, 200.0),
            right_eye=(380.0, 200.0),
            nose=(320.0, 250.0),
            left_mouth=(275.0, 310.0),
            right_mouth=(365.0, 310.0),
        )

    return FaceDetection(
        x1=bbox[0],
        y1=bbox[1],
        x2=bbox[2],
        y2=bbox[3],
        confidence=confidence,
        landmarks=facial_landmarks,
    )


@pytest.fixture
def assessor():

    return FaceQualityAssessor()


@pytest.fixture
def image():

    return create_image()


@pytest.fixture
def detection():

    return create_detection()


def test_assessor_returns_quality_result(
    assessor,
    image,
    detection,
):

    result = assessor.assess(
        image,
        detection,
    )

    assert isinstance(
        result,
        FaceQualityResult,
    )


def test_result_contains_expected_dimensions(
    assessor,
    image,
    detection,
):

    result = assessor.assess(
        image,
        detection,
    )

    assert result.face_width == 240

    assert result.face_height == 240


def test_quality_score_is_between_zero_and_hundred(
    assessor,
    image,
    detection,
):

    result = assessor.assess(
        image,
        detection,
    )

    assert 0 <= result.quality_score <= 100


def test_quality_result_contains_blur_score(
    assessor,
    image,
    detection,
):

    result = assessor.assess(
        image,
        detection,
    )

    assert result.blur_score is not None

    assert result.blur_score >= 0


def test_quality_result_contains_brightness(
    assessor,
    image,
    detection,
):

    result = assessor.assess(
        image,
        detection,
    )

    assert result.brightness is not None

    assert 0 <= result.brightness <= 255


def test_quality_result_contains_area_ratio(
    assessor,
    image,
    detection,
):

    result = assessor.assess(
        image,
        detection,
    )

    assert result.face_area_ratio == pytest.approx(
        (240 * 240) / (640 * 480)
    )


def test_valid_face_has_no_issues(
    assessor,
    image,
    detection,
):

    result = assessor.assess(
        image,
        detection,
    )

    assert result.issues == ()

    assert result.status == QualityStatus.ACCEPT


def test_low_confidence_face_is_rejected(
    assessor,
    image,
):

    detection = create_detection(
        confidence=0.10,
    )

    result = assessor.assess(
        image,
        detection,
    )

    assert result.status == QualityStatus.REJECT

    assert "low_detection_confidence" in result.issues


def test_invalid_confidence_is_rejected(
    assessor,
    image,
):

    detection = create_detection(
        confidence=1.5,
    )

    result = assessor.assess(
        image,
        detection,
    )

    assert result.status == QualityStatus.REJECT

    assert "invalid_detection_confidence" in result.issues


def test_tiny_face_is_rejected(
    assessor,
    image,
):

    detection = create_detection(
        bbox=(200, 200, 210, 210),
    )

    result = assessor.assess(
        image,
        detection,
    )

    assert result.status == QualityStatus.REJECT

    assert "face_too_small" in result.issues


def test_invalid_bbox_is_rejected(
    assessor,
    image,
):

    detection = create_detection(
        bbox=(300, 300, 200, 200),
    )

    result = assessor.assess(
        image,
        detection,
    )

    assert result.status == QualityStatus.REJECT

    assert "invalid_bbox_dimensions" in result.issues


def test_non_finite_bbox_is_rejected(
    assessor,
    image,
):

    detection = create_detection(
        bbox=(np.nan, 100, 300, 300),
    )

    result = assessor.assess(
        image,
        detection,
    )

    assert result.status == QualityStatus.REJECT

    assert "invalid_bbox_coordinates" in result.issues


def test_partially_clipped_face_is_detected(
    assessor,
    image,
):

    detection = create_detection(
        bbox=(-20, 100, 220, 340),
    )

    result = assessor.assess(
        image,
        detection,
    )

    assert result.visible_ratio < 1.0

    assert "partially_clipped_face" in result.issues


def test_face_mostly_outside_image_is_rejected(
    assessor,
    image,
):

    detection = create_detection(
        bbox=(-200, 100, 20, 320),
    )

    result = assessor.assess(
        image,
        detection,
    )

    assert result.status == QualityStatus.REJECT

    assert "face_mostly_outside_image" in result.issues


def test_missing_landmarks_require_review(
    assessor,
    image,
):

    detection = create_detection(
        landmarks=False,
    )

    result = assessor.assess(
        image,
        detection,
    )

    assert result.status == QualityStatus.REVIEW

    assert "invalid_or_missing_landmarks" in result.issues


def test_blurred_face_requires_review(
    image,
):

    assessor = FaceQualityAssessor(
        FaceQualityConfig(
            minimum_blur_score=35,
            recommended_blur_score=60,
        )
    )

    blurred_image = create_image(
        blurred=True,
    )

    result = assessor.assess(
        blurred_image,
        create_detection(),
    )

    assert result.blur_score is not None

    assert result.status in (
        QualityStatus.REVIEW,
        QualityStatus.REJECT,
    )


def test_dark_face_requires_review():

    assessor = FaceQualityAssessor()

    dark_image = create_image(
        brightness=5,
    )

    result = assessor.assess(
        dark_image,
        create_detection(),
    )

    assert result.status == QualityStatus.REVIEW

    assert "underexposed_face" in result.issues


def test_bright_face_requires_review():

    assessor = FaceQualityAssessor()

    bright_image = create_image(
        brightness=250,
    )

    result = assessor.assess(
        bright_image,
        create_detection(),
    )

    assert result.status == QualityStatus.REVIEW

    assert "overexposed_face" in result.issues


def test_assess_many_returns_results(
    assessor,
    image,
    detection,
):

    results = assessor.assess_many(
        image,
        (
            detection,
            detection,
        ),
    )

    assert len(results) == 2

    assert all(
        isinstance(result, FaceQualityResult)
        for result in results
    )


def test_assess_many_handles_empty_input(
    assessor,
    image,
):

    results = assessor.assess_many(
        image,
        (),
    )

    assert results == ()


def test_assess_many_rejects_invalid_input(
    assessor,
    image,
):

    with pytest.raises(TypeError):

        assessor.assess_many(
            image,
            "invalid",
        )


def test_invalid_image_type_raises_error(
    assessor,
    detection,
):

    with pytest.raises(TypeError):

        assessor.assess(
            np.zeros((100, 100, 3)),
            detection,
        )


def test_invalid_detection_type_raises_error(
    assessor,
    image,
):

    with pytest.raises(TypeError):

        assessor.assess(
            image,
            "invalid",
        )


def test_invalid_image_dimensions_raise_error(
    assessor,
    detection,
):

    image = LoadedImage(
        image=np.zeros(
            (100, 100, 3),
            dtype=np.uint8,
        ),
        width=200,
        height=200,
        format="JPEG",
        source_name="invalid.jpg",
    )

    with pytest.raises(ValueError):

        assessor.assess(
            image,
            detection,
        )


def test_invalid_quality_configuration_raises_error():

    with pytest.raises(ValueError):

        FaceQualityConfig(
            minimum_face_size=0,
        )


def test_invalid_visible_ratio_raises_error():

    with pytest.raises(ValueError):

        FaceQualityConfig(
            minimum_visible_ratio=1.5,
        )


def test_result_status_helpers(
    assessor,
    image,
    detection,
):

    result = assessor.assess(
        image,
        detection,
    )

    assert result.is_acceptable is True

    assert result.requires_review is False

    assert result.is_rejected is False