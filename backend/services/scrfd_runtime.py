from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from backend.config import settings


@dataclass(frozen=True)
class ScrfdModelMetadata:
    model_path: Path
    input_name: str
    input_shape: tuple[Any, ...]
    input_type: str
    output_names: tuple[str, ...]
    providers: tuple[str, ...]


class ScrfdRuntime:

    def __init__(
        self,
        model_path: Path | str | None = None,
        cpu_threads: int | None = None,
    ):

        self.model_path = Path(
            model_path or settings.scrfd_model_path
        )

        self.cpu_threads = (
            cpu_threads
            if cpu_threads is not None
            else settings.scrfd_cpu_threads
        )

        if self.cpu_threads <= 0:
            raise ValueError("CPU thread count must be greater than zero.")

        self._session = None
        self._metadata: ScrfdModelMetadata | None = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self) -> ScrfdModelMetadata:

        if self.is_loaded:
            return self.get_metadata()

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"SCRFD model not found: {self.model_path}"
            )

        if self.model_path.suffix.lower() != ".onnx":
            raise ValueError(
                "SCRFD model must be an ONNX file."
            )

        if self.model_path.stat().st_size == 0:
            raise ValueError(
                "SCRFD model file is empty."
            )

        available_providers = ort.get_available_providers()

        if "CPUExecutionProvider" not in available_providers:
            raise RuntimeError(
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
            raise RuntimeError(
                f"Failed to initialize SCRFD ONNX model: {exc}"
            ) from exc

        actual_providers = tuple(session.get_providers())

        if "CPUExecutionProvider" not in actual_providers:
            raise RuntimeError(
                "SCRFD session was not initialized with CPUExecutionProvider."
            )

        inputs = session.get_inputs()
        outputs = session.get_outputs()

        if len(inputs) != 1:
            raise RuntimeError(
                f"Expected one SCRFD input, found {len(inputs)}."
            )

        if not outputs:
            raise RuntimeError(
                "SCRFD model does not contain any outputs."
            )

        model_input = inputs[0]

        if model_input.type != "tensor(float)":
            raise RuntimeError(
                f"Expected float32 model input, got {model_input.type}."
            )

        input_shape = tuple(model_input.shape)

        if len(input_shape) != 4:
            raise RuntimeError(
                f"Expected a 4-dimensional image input, got {input_shape}."
            )

        channel_dimension = input_shape[1]

        if isinstance(channel_dimension, int) and channel_dimension != 3:
            raise RuntimeError(
                f"Expected 3-channel input, got {channel_dimension}."
            )

        self._session = session

        self._metadata = ScrfdModelMetadata(
            model_path=self.model_path.resolve(),
            input_name=model_input.name,
            input_shape=input_shape,
            input_type=model_input.type,
            output_names=tuple(
                output.name for output in outputs
            ),
            providers=actual_providers,
        )

        return self._metadata

    def get_metadata(self) -> ScrfdModelMetadata:

        if self._metadata is None:
            raise RuntimeError(
                "SCRFD model has not been loaded."
            )

        return self._metadata

    def run(self, input_tensor: np.ndarray) -> list[np.ndarray]:

        if not self.is_loaded:
            raise RuntimeError(
                "SCRFD runtime is not initialized. Call load() first."
            )

        if not isinstance(input_tensor, np.ndarray):
            raise ValueError(
                "Input must be a NumPy ndarray."
            )

        if input_tensor.dtype != np.float32:
            raise ValueError(
                "SCRFD input tensor must use float32."
            )

        if input_tensor.ndim != 4:
            raise ValueError(
                "SCRFD input must have shape [batch, channels, height, width]."
            )

        if input_tensor.shape[1] != 3:
            raise ValueError(
                "SCRFD input must contain exactly 3 channels."
            )

        if not np.isfinite(input_tensor).all():
            raise ValueError(
                "SCRFD input contains NaN or infinite values."
            )

        metadata = self.get_metadata()

        for index, expected_dimension in enumerate(metadata.input_shape):

            if (
                isinstance(expected_dimension, int)
                and expected_dimension > 0
                and input_tensor.shape[index] != expected_dimension
            ):
                raise ValueError(
                    f"Input dimension {index} mismatch: "
                    f"expected {expected_dimension}, "
                    f"received {input_tensor.shape[index]}."
                )

        input_tensor = np.ascontiguousarray(input_tensor)

        outputs = self._session.run(
            list(metadata.output_names),
            {
                metadata.input_name: input_tensor
            },
        )

        return outputs