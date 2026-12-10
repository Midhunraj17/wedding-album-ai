import numpy as np
import pytest

from types import SimpleNamespace

from backend.services.detector import (
    FaceDetectionError,
    ScrfdDetector,
)

from backend.services.image_loader import LoadedImage

from backend.services.image_preprocessor import ImagePreprocessor


class FakeScrfdRuntime:

    def __init__(self, outputs):

        self.outputs = outputs

        self.is_loaded = True

        self.output_names = (
            "score_8",
            "score_16",
            "score_32",
            "bbox_8",
            "bbox_16",
            "bbox_32",
            "kps_8",
            "kps_16",
            "kps_32",
        )

    def get_metadata(self):

        return SimpleNamespace(
            output_names=self.output_names
        )

    def run(self, tensor):

        assert tensor.shape == (1, 3, 64, 64)

        return self.outputs

    def load(self):

        return self.get_metadata()


def create_outputs():

    outputs = []

    for stride in (8, 16, 32):

        count = (
            (64 // stride)
            * (64 // stride)
            * 2
        )

        scores = np.zeros(
            (1, count, 1),
            dtype=np.float32,
        )

        bbox = np.ones(
            (1, count, 4),
            dtype=np.float32,
        )

        kps = np.zeros(
            (1, count, 10),
            dtype=np.float32,
        )

        outputs.append(scores)

    for stride in (8, 16, 32):

        count = (
            (64 // stride)
            * (64 // stride)
            * 2
        )

        bbox = np.ones(
            (1, count, 4),
            dtype=np.float32,
        )

        outputs.append(bbox)

    for stride in (8, 16, 32):

        count = (
            (64 // stride)
            * (64 // stride)
            * 2
        )

        kps = np.zeros(
            (1, count, 10),
            dtype=np.float32,
        )

        outputs.append(kps)

    return outputs


def create_image(
    width=64,
    height=64,
):

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )

    return LoadedImage(
        image=image,
        width=width,
        height=height,
        format="JPEG",
        source_name="test.jpg",
    )


def create_detector(
    outputs=None,
    score_threshold=0.5,
):

    outputs = (
        outputs
        if outputs is not None
        else create_outputs()
    )

    runtime = FakeScrfdRuntime(outputs)

    preprocessor = ImagePreprocessor(
        input_width=64,
        input_height=64,
    )

    return ScrfdDetector(
        runtime=runtime,
        preprocessor=preprocessor,
        score_threshold=score_threshold,
        nms_threshold=0.4,
    )


def test_anchor_generation_shape():

    anchors = ScrfdDetector._generate_anchor_centers(
        input_height=64,
        input_width=64,
        stride=8,
        num_anchors=2,
    )

    assert anchors.shape == (128, 2)


def test_anchor_generation_first_location():

    anchors = ScrfdDetector._generate_anchor_centers(
        64,
        64,
        8,
        2,
    )

    np.testing.assert_array_equal(
        anchors[0],
        [0, 0],
    )

    np.testing.assert_array_equal(
        anchors[1],
        [0, 0],
    )


def test_anchor_generation_second_location():

    anchors = ScrfdDetector._generate_anchor_centers(
        64,
        64,
        8,
        2,
    )

    np.testing.assert_array_equal(
        anchors[2],
        [8, 0],
    )


def test_invalid_stride_dimensions_raise_error():

    with pytest.raises(FaceDetectionError):

        ScrfdDetector._generate_anchor_centers(
            65,
            64,
            8,
        )


def test_output_reshape():

    output = np.zeros(
        (1, 10, 4),
        dtype=np.float32,
    )

    result = ScrfdDetector._reshape_output(
        output,
        4,
        "bbox_8",
    )

    assert result.shape == (10, 4)


def test_invalid_output_features_raise_error():

    output = np.zeros(
        (1, 10, 5),
        dtype=np.float32,
    )

    with pytest.raises(FaceDetectionError):

        ScrfdDetector._reshape_output(
            output,
            4,
            "bbox_8",
        )


def test_invalid_output_nan_raise_error():

    output = np.zeros(
        (1, 10, 4),
        dtype=np.float32,
    )

    output[0, 0, 0] = np.nan

    with pytest.raises(FaceDetectionError):

        ScrfdDetector._reshape_output(
            output,
            4,
            "bbox_8",
        )


def test_stride_decoder_filters_low_confidence():

    detector = create_detector()

    scores = np.zeros(
        (1, 128, 1),
        dtype=np.float32,
    )

    scores[0, 0, 0] = 0.90

    bbox = np.ones(
        (1, 128, 4),
        dtype=np.float32,
    )

    boxes, selected_scores = detector._decode_stride(
        scores,
        bbox,
        8,
        64,
        64,
    )

    assert len(boxes) == 1

    assert selected_scores[0] == pytest.approx(0.90)


def test_stride_decoder_creates_correct_box():

    detector = create_detector()

    scores = np.zeros(
        (1, 128, 1),
        dtype=np.float32,
    )

    scores[0, 0, 0] = 0.95

    bbox = np.ones(
        (1, 128, 4),
        dtype=np.float32,
    )

    boxes, _ = detector._decode_stride(
        scores,
        bbox,
        8,
        64,
        64,
    )

    np.testing.assert_allclose(
        boxes[0],
        [-8, -8, 8, 8],
    )


def test_stride_decoder_rejects_invalid_scores():

    detector = create_detector()

    scores = np.full(
        (1, 128, 1),
        1.5,
        dtype=np.float32,
    )

    bbox = np.ones(
        (1, 128, 4),
        dtype=np.float32,
    )

    with pytest.raises(FaceDetectionError):

        detector._decode_stride(
            scores,
            bbox,
            8,
            64,
            64,
        )


def test_stride_decoder_rejects_negative_distances():

    detector = create_detector()

    scores = np.zeros(
        (1, 128, 1),
        dtype=np.float32,
    )

    scores[0, 0, 0] = 0.95

    bbox = np.ones(
        (1, 128, 4),
        dtype=np.float32,
    )

    bbox[0, 0, 0] = -1

    with pytest.raises(FaceDetectionError):

        detector._decode_stride(
            scores,
            bbox,
            8,
            64,
            64,
        )


def test_no_confident_faces_returns_empty_result():

    detector = create_detector()

    result = detector.detect(
        create_image()
    )

    assert result.face_count == 0

    assert result.detections == ()


def test_detect_returns_result_metadata():

    detector = create_detector()

    result = detector.detect(
        create_image()
    )

    assert result.original_width == 64

    assert result.original_height == 64

    assert result.inference_width == 64

    assert result.inference_height == 64


def test_detect_requires_loaded_runtime():

    detector = create_detector()

    detector.runtime.is_loaded = False

    with pytest.raises(RuntimeError):

        detector.detect(
            create_image()
        )


def test_missing_output_raises_error():

    detector = create_detector()

    outputs = create_outputs()

    outputs = outputs[:-1]

    with pytest.raises(FaceDetectionError):

        detector._decode_outputs(
            outputs,
            detector.runtime.output_names,
            64,
            64,
        )


def test_output_count_mismatch_raises_error():

    detector = create_detector()

    with pytest.raises(FaceDetectionError):

        detector._decode_outputs(
            [],
            detector.runtime.output_names,
            64,
            64,
        )


def test_nms_removes_duplicate_boxes():

    detector = create_detector()

    boxes = np.array(
        [
            [10, 10, 40, 40],
            [11, 11, 41, 41],
            [50, 50, 60, 60],
        ],
        dtype=np.float32,
    )

    scores = np.array(
        [0.95, 0.90, 0.85],
        dtype=np.float32,
    )

    indices = detector._apply_nms(
        boxes,
        scores,
    )

    assert len(indices) == 2

    assert 0 in indices

    assert 2 in indices


def test_nms_handles_empty_input():

    detector = create_detector()

    indices = detector._apply_nms(
        np.empty((0, 4), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
    )

    assert len(indices) == 0


def test_invalid_score_threshold_raises_error():

    with pytest.raises(ValueError):

        ScrfdDetector(
            score_threshold=1.5,
        )


def test_invalid_nms_threshold_raises_error():

    with pytest.raises(ValueError):

        ScrfdDetector(
            nms_threshold=-0.1,
        )


def test_invalid_max_detections_raises_error():

    with pytest.raises(ValueError):

        ScrfdDetector(
            max_detections=0,
        )


def test_face_detection_properties():

    from backend.services.detector import FaceDetection

    detection = FaceDetection(
        x1=10,
        y1=20,
        x2=50,
        y2=80,
        confidence=0.95,
    )

    assert detection.width == 40

    assert detection.height == 60

    assert detection.center == (30, 50)

    assert detection.bbox == (10, 20, 50, 80)