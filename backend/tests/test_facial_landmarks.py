import numpy as np
import pytest

from backend.services.detector import (
    FacialLandmarks,
    FaceDetection,
    ScrfdDetector,
)


def test_landmark_structure():

    landmarks = FacialLandmarks(
        left_eye=(10.0, 20.0),
        right_eye=(30.0, 20.0),
        nose=(20.0, 30.0),
        left_mouth=(12.0, 40.0),
        right_mouth=(28.0, 40.0),
    )

    assert len(landmarks.points) == 5


def test_landmark_order():

    landmarks = FacialLandmarks(
        left_eye=(10.0, 20.0),
        right_eye=(30.0, 20.0),
        nose=(20.0, 30.0),
        left_mouth=(12.0, 40.0),
        right_mouth=(28.0, 40.0),
    )

    assert landmarks.points[0] == (10.0, 20.0)

    assert landmarks.points[1] == (30.0, 20.0)

    assert landmarks.points[2] == (20.0, 30.0)


def test_landmarks_as_numpy_array():

    landmarks = FacialLandmarks(
        left_eye=(10.0, 20.0),
        right_eye=(30.0, 20.0),
        nose=(20.0, 30.0),
        left_mouth=(12.0, 40.0),
        right_mouth=(28.0, 40.0),
    )

    assert landmarks.as_array.shape == (5, 2)

    assert landmarks.as_array.dtype == np.float32


def test_face_detection_contains_landmarks():

    landmarks = FacialLandmarks(
        left_eye=(10.0, 20.0),
        right_eye=(30.0, 20.0),
        nose=(20.0, 30.0),
        left_mouth=(12.0, 40.0),
        right_mouth=(28.0, 40.0),
    )

    face = FaceDetection(
        x1=5,
        y1=10,
        x2=40,
        y2=50,
        confidence=0.95,
        landmarks=landmarks,
    )

    assert face.landmarks is not None

    assert face.landmarks.nose == (20.0, 30.0)


def test_create_landmarks_returns_five_points():

    points = np.array(
        [
            [10, 20],
            [30, 20],
            [20, 30],
            [12, 40],
            [28, 40],
        ],
        dtype=np.float32,
    )

    result = ScrfdDetector._create_landmarks(
        points,
        100,
        100,
    )

    assert result is not None

    assert len(result.points) == 5


def test_create_landmarks_clips_coordinates():

    points = np.array(
        [
            [-10, 20],
            [120, 20],
            [50, 150],
            [10, 40],
            [90, 40],
        ],
        dtype=np.float32,
    )

    result = ScrfdDetector._create_landmarks(
        points,
        100,
        100,
    )

    assert result.left_eye == (0.0, 20.0)

    assert result.right_eye == (100.0, 20.0)

    assert result.nose == (50.0, 100.0)


def test_invalid_landmark_shape_raises_error():

    from backend.services.detector import FaceDetectionError

    points = np.zeros(
        (4, 2),
        dtype=np.float32,
    )

    with pytest.raises(FaceDetectionError):

        ScrfdDetector._create_landmarks(
            points,
            100,
            100,
        )


def test_non_finite_landmarks_return_none():

    points = np.zeros(
        (5, 2),
        dtype=np.float32,
    )

    points[0, 0] = np.nan

    result = ScrfdDetector._create_landmarks(
        points,
        100,
        100,
    )

    assert result is None


def test_landmark_coordinates_are_float():

    points = np.array(
        [
            [10, 20],
            [30, 20],
            [20, 30],
            [12, 40],
            [28, 40],
        ],
        dtype=np.float32,
    )

    result = ScrfdDetector._create_landmarks(
        points,
        100,
        100,
    )

    for point in result.points:

        assert isinstance(point[0], float)

        assert isinstance(point[1], float)