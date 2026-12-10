from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from backend.config import settings


class ArcFaceRuntimeError(Exception):
    """Base exception for ArcFace runtime failures."""


@dataclass(frozen=True)
class ArcFaceModelMetadata:

    model_path: Path

    input_name: str
    input_shape: tuple[Any, ...]
    input_type: str

    output_name: str
    output_shape: tuple[Any, ...]

    providers: tuple[str, ...]


class ArcFaceRuntime:

    def __init__(
        self,
        model_path: Path | str | None = None,
        cpu_threads: int | None = None,
    ):

        self.model_path = Path(
            model_path or settings.arcface_model_path
        )

        self.cpu_threads = (
            cpu_threads
            if cpu_threads is not None
            else settings.arcface_cpu_threads
        )

        if self.cpu_threads <= 0:
            raise ValueError(
                "CPU thread count must be greater than zero."
            )

        self._session = None
        self._metadata = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self) -> ArcFaceModelMetadata:

        if self.is_loaded:
            return self.get_metadata()

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"ArcFace model not found: {self.model_path}"
            )

        if self.model_path.suffix.lower() != ".onnx":
            raise ValueError(
                "ArcFace model must be an ONNX file."
            )

        if self.model_path.stat().st_size == 0:
            raise ValueError(
                "ArcFace model file is empty."
            )

        available_providers = ort.get_available_providers()

        if "CPUExecutionProvider" not in available_providers:
            raise ArcFaceRuntimeError(
                "ONNX Runtime CPUExecutionProvider is unavailable."
            )

        session_options = ort.SessionOptions()

        session_options.intra_op_num_threads = self.cpu_threads
        session_options.inter_op_num_threads = 1

        session_options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        try:

            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )

        except Exception as exc:

            raise ArcFaceRuntimeError(
                f"Failed to initialize ArcFace model: {exc}"
            ) from exc

        actual_providers = tuple(
            session.get_providers()
        )

        if "CPUExecutionProvider" not in actual_providers:
            raise ArcFaceRuntimeError(
                "ArcFace session is not using CPUExecutionProvider."
            )

        inputs = session.get_inputs()
        outputs = session.get_outputs()

        if len(inputs) != 1:
            raise ArcFaceRuntimeError(
                f"Expected one model input, found {len(inputs)}."
            )

        if len(outputs) != 1:
            raise ArcFaceRuntimeError(
                f"Expected one model output, found {len(outputs)}."
            )

        model_input = inputs[0]
        model_output = outputs[0]

        if model_input.type != "tensor(float)":
            raise ArcFaceRuntimeError(
                f"Expected float32 input, got {model_input.type}."
            )

        if model_output.type != "tensor(float)":
            raise ArcFaceRuntimeError(
                f"Expected float32 output, got {model_output.type}."
            )

        input_shape = tuple(model_input.shape)
        output_shape = tuple(model_output.shape)

        if len(input_shape) != 4:
            raise ArcFaceRuntimeError(
                f"Expected NCHW input, got {input_shape}."
            )

        if len(output_shape) != 2:
            raise ArcFaceRuntimeError(
                f"Expected [batch, embedding_dimension] output, "
                f"got {output_shape}."
            )

        expected_height = settings.arcface_input_height
        expected_width = settings.arcface_input_width
        expected_dimension = settings.arcface_embedding_dimension

        if (
            isinstance(input_shape[1], int)
            and input_shape[1] != 3
        ):
            raise ArcFaceRuntimeError(
                "ArcFace model must accept three input channels."
            )

        if (
            isinstance(input_shape[2], int)
            and input_shape[2] != expected_height
        ):
            raise ArcFaceRuntimeError(
                f"Unexpected model input height: {input_shape[2]}."
            )

        if (
            isinstance(input_shape[3], int)
            and input_shape[3] != expected_width
        ):
            raise ArcFaceRuntimeError(
                f"Unexpected model input width: {input_shape[3]}."
            )

        if (
            isinstance(output_shape[1], int)
            and output_shape[1] != expected_dimension
        ):
            raise ArcFaceRuntimeError(
                f"Expected {expected_dimension}-dimensional embeddings, "
                f"got {output_shape[1]}."
            )

        self._session = session

        self._metadata = ArcFaceModelMetadata(
            model_path=self.model_path.resolve(),
            input_name=model_input.name,
            input_shape=input_shape,
            input_type=model_input.type,
            output_name=model_output.name,
            output_shape=output_shape,
            providers=actual_providers,
        )

        return self._metadata

    def get_metadata(self) -> ArcFaceModelMetadata:

        if self._metadata is None:
            raise ArcFaceRuntimeError(
                "ArcFace model has not been loaded."
            )

        return self._metadata

    def run(self, input_tensor: np.ndarray) -> list[np.ndarray]:

        if not self.is_loaded:
            raise ArcFaceRuntimeError(
                "ArcFace runtime is not initialized. Call load() first."
            )

        if not isinstance(input_tensor, np.ndarray):
            raise ValueError(
                "Input must be a NumPy ndarray."
            )

        if input_tensor.dtype != np.float32:
            raise ValueError(
                "ArcFace input must use float32."
            )

        if input_tensor.ndim != 4:
            raise ValueError(
                "Input must have shape [batch, channels, height, width]."
            )

        if input_tensor.shape[0] <= 0:
            raise ValueError(
                "Input batch cannot be empty."
            )

        if input_tensor.shape[1] != 3:
            raise ValueError(
                "ArcFace input must contain exactly three channels."
            )

        if not np.isfinite(input_tensor).all():
            raise ValueError(
                "Input contains NaN or infinite values."
            )

        metadata = self.get_metadata()

        for index, expected in enumerate(metadata.input_shape):

            if (
                isinstance(expected, int)
                and expected > 0
                and input_tensor.shape[index] != expected
            ):
                raise ValueError(
                    f"Input dimension {index} mismatch: "
                    f"expected {expected}, "
                    f"received {input_tensor.shape[index]}."
                )

        input_tensor = np.ascontiguousarray(
            input_tensor,
            dtype=np.float32,
        )

        try:

            outputs = self._session.run(
                [metadata.output_name],
                {
                    metadata.input_name: input_tensor
                },
            )

        except Exception as exc:

            raise ArcFaceRuntimeError(
                f"ArcFace inference failed: {exc}"
            ) from exc

        if not outputs:
            raise ArcFaceRuntimeError(
                "ArcFace inference returned no outputs."
            )

        return outputs