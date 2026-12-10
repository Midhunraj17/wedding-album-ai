from pathlib import Path

import numpy as np
import onnx
import pytest

from onnx import TensorProto, helper

from backend.services.scrfd_runtime import ScrfdRuntime


def create_test_onnx_model(model_path: Path) -> Path:

    input_info = helper.make_tensor_value_info(
        "input",
        TensorProto.FLOAT,
        [1, 3, 8, 8],
    )

    output_info = helper.make_tensor_value_info(
        "output",
        TensorProto.FLOAT,
        [1, 3, 8, 8],
    )

    identity_node = helper.make_node(
        "Identity",
        inputs=["input"],
        outputs=["output"],
    )

    graph = helper.make_graph(
        [identity_node],
        "scrfd_runtime_test",
        [input_info],
        [output_info],
    )

    model = helper.make_model(
        graph,
        producer_name="wedding-album-ai-tests",
        opset_imports=[
            helper.make_opsetid("", 17)
        ],
    )

    model.ir_version = 9

    onnx.checker.check_model(model)

    onnx.save(model, str(model_path))

    return model_path


def test_loads_onnx_model_with_cpu_provider(tmp_path):

    model_path = create_test_onnx_model(
        tmp_path / "test_model.onnx"
    )

    runtime = ScrfdRuntime(model_path=model_path)

    metadata = runtime.load()

    assert runtime.is_loaded

    assert "CPUExecutionProvider" in metadata.providers

    assert metadata.input_name == "input"

    assert metadata.output_names == ("output",)


def test_runs_onnx_inference(tmp_path):

    model_path = create_test_onnx_model(
        tmp_path / "test_model.onnx"
    )

    runtime = ScrfdRuntime(model_path=model_path)

    runtime.load()

    input_tensor = np.random.rand(
        1, 3, 8, 8
    ).astype(np.float32)

    outputs = runtime.run(input_tensor)

    assert len(outputs) == 1

    assert outputs[0].shape == input_tensor.shape

    np.testing.assert_allclose(
        outputs[0],
        input_tensor,
    )


def test_missing_model_raises_error(tmp_path):

    model_path = tmp_path / "missing_model.onnx"

    runtime = ScrfdRuntime(model_path=model_path)

    with pytest.raises(FileNotFoundError):
        runtime.load()


def test_empty_model_file_raises_error(tmp_path):

    model_path = tmp_path / "empty_model.onnx"

    model_path.write_bytes(b"")

    runtime = ScrfdRuntime(model_path=model_path)

    with pytest.raises(ValueError):
        runtime.load()


def test_non_onnx_file_raises_error(tmp_path):

    model_path = tmp_path / "invalid_model.bin"

    model_path.write_bytes(b"test")

    runtime = ScrfdRuntime(model_path=model_path)

    with pytest.raises(ValueError):
        runtime.load()


def test_inference_before_loading_raises_error(tmp_path):

    model_path = create_test_onnx_model(
        tmp_path / "test_model.onnx"
    )

    runtime = ScrfdRuntime(model_path=model_path)

    input_tensor = np.zeros(
        (1, 3, 8, 8),
        dtype=np.float32,
    )

    with pytest.raises(RuntimeError):
        runtime.run(input_tensor)


def test_invalid_tensor_rank_raises_error(tmp_path):

    model_path = create_test_onnx_model(
        tmp_path / "test_model.onnx"
    )

    runtime = ScrfdRuntime(model_path=model_path)

    runtime.load()

    invalid_tensor = np.zeros(
        (3, 8, 8),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        runtime.run(invalid_tensor)


def test_nan_tensor_raises_error(tmp_path):

    model_path = create_test_onnx_model(
        tmp_path / "test_model.onnx"
    )

    runtime = ScrfdRuntime(model_path=model_path)

    runtime.load()

    invalid_tensor = np.full(
        (1, 3, 8, 8),
        np.nan,
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        runtime.run(invalid_tensor)


def test_wrong_channel_count_raises_error(tmp_path):

    model_path = create_test_onnx_model(
        tmp_path / "test_model.onnx"
    )

    runtime = ScrfdRuntime(model_path=model_path)

    runtime.load()

    invalid_tensor = np.zeros(
        (1, 1, 8, 8),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        runtime.run(invalid_tensor)


def test_wrong_static_input_dimensions_raise_error(tmp_path):

    model_path = create_test_onnx_model(
        tmp_path / "test_model.onnx"
    )

    runtime = ScrfdRuntime(model_path=model_path)

    runtime.load()

    invalid_tensor = np.zeros(
        (1, 3, 16, 16),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        runtime.run(invalid_tensor)