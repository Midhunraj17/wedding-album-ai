from dataclasses import dataclass

import cv2
import numpy as np

from backend.config import settings
from backend.services.image_loader import LoadedImage
from backend.services.image_preprocessor import ImagePreprocessor
from backend.services.scrfd_runtime import ScrfdRuntime


class FaceDetectionError(Exception):
    """Base exception for face detection failures."""


@dataclass(frozen=True)
class FacialLandmarks:

    left_eye: tuple[float, float]
    right_eye: tuple[float, float]
    nose: tuple[float, float]
    left_mouth: tuple[float, float]
    right_mouth: tuple[float, float]

    @property
    def points(self) -> tuple[tuple[float, float], ...]:
        return (
            self.left_eye,
            self.right_eye,
            self.nose,
            self.left_mouth,
            self.right_mouth,
        )

    @property
    def as_array(self) -> np.ndarray:
        return np.asarray(
            self.points,
            dtype=np.float32,
        )


@dataclass(frozen=True)
class FaceDetection:

    x1: float
    y1: float
    x2: float
    y2: float

    confidence: float

    landmarks: FacialLandmarks | None = None

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.x1 + self.x2) / 2.0,
            (self.y1 + self.y2) / 2.0,
        )

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (
            self.x1,
            self.y1,
            self.x2,
            self.y2,
        )


@dataclass(frozen=True)
class FaceDetectionResult:

    detections: tuple[FaceDetection, ...]

    original_width: int
    original_height: int

    inference_width: int
    inference_height: int

    @property
    def face_count(self) -> int:
        return len(self.detections)


class ScrfdDetector:

    STRIDES = (8, 16, 32)

    NUM_ANCHORS = 2

    NUM_LANDMARKS = 5

    LANDMARK_FEATURES = 10

    def __init__(
        self,
        runtime: ScrfdRuntime | None = None,
        preprocessor: ImagePreprocessor | None = None,
        score_threshold: float | None = None,
        nms_threshold: float | None = None,
        max_detections: int = 1000,
    ):

        self.runtime = runtime or ScrfdRuntime()

        self.preprocessor = (
            preprocessor or ImagePreprocessor()
        )

        self.score_threshold = (
            score_threshold
            if score_threshold is not None
            else settings.scrfd_score_threshold
        )

        self.nms_threshold = (
            nms_threshold
            if nms_threshold is not None
            else settings.scrfd_nms_threshold
        )

        self.max_detections = max_detections

        self._validate_configuration()

    def _validate_configuration(self):

        if not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError(
                "Score threshold must be between 0 and 1."
            )

        if not 0.0 <= self.nms_threshold <= 1.0:
            raise ValueError(
                "NMS threshold must be between 0 and 1."
            )

        if self.max_detections <= 0:
            raise ValueError(
                "Maximum detections must be greater than zero."
            )

    def load(self):
        return self.runtime.load()

    @staticmethod
    def _generate_anchor_centers(
        input_height: int,
        input_width: int,
        stride: int,
        num_anchors: int = 2,
    ) -> np.ndarray:

        if (
            input_height % stride != 0
            or input_width % stride != 0
        ):
            raise FaceDetectionError(
                "Input dimensions must be divisible by stride."
            )

        height = input_height // stride
        width = input_width // stride

        x_coordinates = np.arange(
            width,
            dtype=np.float32,
        )

        y_coordinates = np.arange(
            height,
            dtype=np.float32,
        )

        grid_x, grid_y = np.meshgrid(
            x_coordinates,
            y_coordinates,
        )

        centers = np.stack(
            [grid_x, grid_y],
            axis=-1,
        )

        centers = centers.reshape(-1, 2)

        centers *= stride

        centers = np.repeat(
            centers,
            num_anchors,
            axis=0,
        )

        return centers.astype(np.float32)

    @staticmethod
    def _reshape_output(
        output: np.ndarray,
        expected_features: int,
        output_name: str,
    ) -> np.ndarray:

        if not isinstance(output, np.ndarray):
            raise FaceDetectionError(
                f"{output_name} must be a NumPy array."
            )

        if not np.isfinite(output).all():
            raise FaceDetectionError(
                f"{output_name} contains invalid values."
            )

        if output.ndim == 3:

            if output.shape[0] != 1:
                raise FaceDetectionError(
                    f"{output_name} must have batch size 1."
                )

            output = output[0]

        elif output.ndim != 2:

            raise FaceDetectionError(
                f"Unexpected {output_name} shape: {output.shape}"
            )

        if output.shape[1] != expected_features:
            raise FaceDetectionError(
                f"{output_name} expected {expected_features} "
                f"features, received {output.shape[1]}."
            )

        return output.astype(
            np.float32,
            copy=False,
        )

    def _decode_stride(
        self,
        score_output,
        bbox_output,
        stride,
        input_height,
        input_width,
        landmark_output=None,
    ):

        scores = self._reshape_output(
            score_output,
            1,
            f"score_{stride}",
        ).reshape(-1)

        bbox_predictions = self._reshape_output(
            bbox_output,
            4,
            f"bbox_{stride}",
        )

        anchor_centers = self._generate_anchor_centers(
            input_height,
            input_width,
            stride,
            self.NUM_ANCHORS,
        )

        if len(scores) != len(anchor_centers):
            raise FaceDetectionError(
                f"Score count mismatch at stride {stride}."
            )

        if len(bbox_predictions) != len(anchor_centers):
            raise FaceDetectionError(
                f"BBox count mismatch at stride {stride}."
            )

        if np.any(scores < 0) or np.any(scores > 1):
            raise FaceDetectionError(
                "SCRFD scores must be between 0 and 1."
            )

        candidate_indices = np.flatnonzero(
            scores >= self.score_threshold
        )

        if len(candidate_indices) == 0:

            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
            )

        selected_scores = scores[candidate_indices]

        selected_centers = anchor_centers[
            candidate_indices
        ]

        selected_distances = (
            bbox_predictions[candidate_indices] * stride
        )

        if np.any(selected_distances < 0):
            raise FaceDetectionError(
                "Negative bounding-box distances detected."
            )

        x1 = (
            selected_centers[:, 0]
            - selected_distances[:, 0]
        )

        y1 = (
            selected_centers[:, 1]
            - selected_distances[:, 1]
        )

        x2 = (
            selected_centers[:, 0]
            + selected_distances[:, 2]
        )

        y2 = (
            selected_centers[:, 1]
            + selected_distances[:, 3]
        )

        boxes = np.column_stack(
            [x1, y1, x2, y2]
        ).astype(np.float32)

        landmarks = np.empty(
            (len(candidate_indices), 5, 2),
            dtype=np.float32,
        )

        if landmark_output is not None:

            landmark_predictions = self._reshape_output(
                landmark_output,
                self.LANDMARK_FEATURES,
                f"kps_{stride}",
            )

            if len(landmark_predictions) != len(anchor_centers):
                raise FaceDetectionError(
                    f"Landmark count mismatch at stride {stride}."
                )

            selected_landmarks = landmark_predictions[
                candidate_indices
            ].reshape(-1, 5, 2)

            landmarks = (
                selected_centers[:, None, :]
                + selected_landmarks * stride
            )

        else:
            landmarks.fill(np.nan)

        return (
            boxes,
            selected_scores.astype(np.float32),
            landmarks,
        )

    def _decode_outputs(
        self,
        outputs,
        output_names,
        input_height,
        input_width,
    ):

        if len(outputs) != len(output_names):
            raise FaceDetectionError(
                "Runtime output count mismatch."
            )

        output_map = dict(
            zip(output_names, outputs)
        )

        required_names = []

        for stride in self.STRIDES:
            required_names.extend(
                [
                    f"score_{stride}",
                    f"bbox_{stride}",
                    f"kps_{stride}",
                ]
            )

        missing = [
            name
            for name in required_names
            if name not in output_map
        ]

        if missing:
            raise FaceDetectionError(
                f"SCRFD outputs are missing: {missing}"
            )

        all_boxes = []
        all_scores = []
        all_landmarks = []

        for stride in self.STRIDES:

            boxes, scores, landmarks = self._decode_stride(
                score_output=output_map[f"score_{stride}"],
                bbox_output=output_map[f"bbox_{stride}"],
                landmark_output=output_map[f"kps_{stride}"],
                stride=stride,
                input_height=input_height,
                input_width=input_width,
            )

            if len(boxes):

                all_boxes.append(boxes)
                all_scores.append(scores)
                all_landmarks.append(landmarks)

        if not all_boxes:

            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
            )

        return (
            np.concatenate(all_boxes, axis=0),
            np.concatenate(all_scores, axis=0),
            np.concatenate(all_landmarks, axis=0),
        )

    def _apply_nms(
        self,
        boxes,
        scores,
    ):

        if len(boxes) == 0:
            return np.empty((0,), dtype=np.int64)

        xywh_boxes = [
            [
                float(x1),
                float(y1),
                float(x2 - x1),
                float(y2 - y1),
            ]
            for x1, y1, x2, y2 in boxes
        ]

        indices = cv2.dnn.NMSBoxes(
            xywh_boxes,
            scores.tolist(),
            self.score_threshold,
            self.nms_threshold,
        )

        if indices is None or len(indices) == 0:
            return np.empty((0,), dtype=np.int64)

        return np.asarray(
            indices,
            dtype=np.int64,
        ).reshape(-1)

    @staticmethod
    def _create_landmarks(
        points: np.ndarray,
        original_width: int,
        original_height: int,
    ) -> FacialLandmarks | None:

        if points.shape != (5, 2):
            raise FaceDetectionError(
                "Expected exactly five facial landmarks."
            )

        if not np.isfinite(points).all():
            return None

        points = points.copy()

        points[:, 0] = np.clip(
            points[:, 0],
            0,
            original_width,
        )

        points[:, 1] = np.clip(
            points[:, 1],
            0,
            original_height,
        )

        return FacialLandmarks(
            left_eye=tuple(map(float, points[0])),
            right_eye=tuple(map(float, points[1])),
            nose=tuple(map(float, points[2])),
            left_mouth=tuple(map(float, points[3])),
            right_mouth=tuple(map(float, points[4])),
        )

    def detect(
        self,
        loaded_image: LoadedImage,
    ) -> FaceDetectionResult:

        if not self.runtime.is_loaded:
            raise RuntimeError(
                "SCRFD model is not loaded. Call load() first."
            )

        preprocessed = self.preprocessor.preprocess(
            loaded_image
        )

        outputs = self.runtime.run(
            preprocessed.tensor
        )

        metadata = self.runtime.get_metadata()

        boxes, scores, landmarks = self._decode_outputs(
            outputs=outputs,
            output_names=metadata.output_names,
            input_height=preprocessed.input_height,
            input_width=preprocessed.input_width,
        )

        if len(boxes) == 0:

            return FaceDetectionResult(
                detections=(),
                original_width=preprocessed.original_width,
                original_height=preprocessed.original_height,
                inference_width=preprocessed.input_width,
                inference_height=preprocessed.input_height,
            )

        keep_indices = self._apply_nms(
            boxes,
            scores,
        )

        boxes = boxes[keep_indices]
        scores = scores[keep_indices]
        landmarks = landmarks[keep_indices]

        order = np.argsort(scores)[::-1]

        order = order[:self.max_detections]

        boxes = boxes[order]
        scores = scores[order]
        landmarks = landmarks[order]

        scale = preprocessed.scale

        detections = []

        for box, score, landmark_points in zip(
            boxes,
            scores,
            landmarks,
        ):

            x1, y1, x2, y2 = box

            x1 = (
                x1 - preprocessed.pad_left
            ) / scale

            y1 = (
                y1 - preprocessed.pad_top
            ) / scale

            x2 = (
                x2 - preprocessed.pad_left
            ) / scale

            y2 = (
                y2 - preprocessed.pad_top
            ) / scale

            x1 = float(np.clip(
                x1, 0, preprocessed.original_width
            ))

            y1 = float(np.clip(
                y1, 0, preprocessed.original_height
            ))

            x2 = float(np.clip(
                x2, 0, preprocessed.original_width
            ))

            y2 = float(np.clip(
                y2, 0, preprocessed.original_height
            ))

            if x2 <= x1 or y2 <= y1:
                continue

            original_landmarks = (
                landmark_points
                - np.array(
                    [
                        preprocessed.pad_left,
                        preprocessed.pad_top,
                    ],
                    dtype=np.float32,
                )
            ) / scale

            facial_landmarks = self._create_landmarks(
                original_landmarks,
                preprocessed.original_width,
                preprocessed.original_height,
            )

            detections.append(
                FaceDetection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=float(score),
                    landmarks=facial_landmarks,
                )
            )

        return FaceDetectionResult(
            detections=tuple(detections),
            original_width=preprocessed.original_width,
            original_height=preprocessed.original_height,
            inference_width=preprocessed.input_width,
            inference_height=preprocessed.input_height,
        )