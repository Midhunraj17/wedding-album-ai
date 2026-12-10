from pathlib import Path

import numpy as np
import onnx
import pytest

from onnx import TensorProto, helper

from backend.services.arcface_runtime import (
    ArcFaceRuntime,
    ArcFaceRuntimeError,
)


def create_test_model(path: Path):

    input_info = helper.make_tensor_value_info(
        "input",
        TensorProto.FLOAT,
        [1, 3, 112, 112],
    )

    output_info = helper.make_tensor_value_info(
        "output",
        TensorProto.FLOAT,
        [1, 512],
    )

    initial_value = np.ones(
        (1, 512),
        dtype=np.float32,
    )

    constant = helper.make_tensor(
        "constant",
        TensorProto.FLOAT,
        [1, 512],
        initial_value.flatten().tolist(),
    )

    node = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["output"],
        value=constant,
    )

    graph = helper.make_graph(
        [node],
        "arcface_test",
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

    onnx.save(model, str(path))

    return path


def test_loads_model_with_cpu_provider(tmp_path):

    model_path = create_test_model(
        tmp_path / "arcface.onnx"
    )

    runtime = ArcFaceRuntime(
        model_path=model_path
    )

    metadata = runtime.load()

    assert runtime.is_loaded

    assert "CPUExecutionProvider" in metadata.providers

    assert metadata.input_name == "input"

    assert metadata.output_name == "output"

    assert metadata.output_shape == (1, 512)


def test_runs_inference(tmp_path):

    model_path = create_test_model(
        tmp_path / "arcface.onnx"
    )

    runtime = ArcFaceRuntime(
        model_path=model_path
    )

    runtime.load()

    tensor = np.zeros(
        (1, 3, 112, 112),
        dtype=np.float32,
    )

    outputs = runtime.run(tensor)

    assert len(outputs) == 1

    assert outputs[0].shape == (1, 512)

    assert np.all(outputs[0] == 1.0)


def test_missing_model_raises_error(tmp_path):

    runtime = ArcFaceRuntime(
        model_path=tmp_path / "missing.onnx"
    )

    with pytest.raises(FileNotFoundError):
        runtime.load()


def test_empty_model_raises_error(tmp_path):

    path = tmp_path / "empty.onnx"

    path.write_bytes(b"")

    runtime = ArcFaceRuntime(
        model_path=path
    )

    with pytest.raises(ValueError):
        runtime.load()


def test_non_onnx_file_raises_error(tmp_path):

    path = tmp_path / "model.bin"

    path.write_bytes(b"invalid")

    runtime = ArcFaceRuntime(
        model_path=path
    )

    with pytest.raises(ValueError):
        runtime.load()


def test_inference_before_loading_raises_error(tmp_path):

    runtime = ArcFaceRuntime(
        model_path=tmp_path / "missing.onnx"
    )

    tensor = np.zeros(
        (1, 3, 112, 112),
        dtype=np.float32,
    )

    with pytest.raises(ArcFaceRuntimeError):
        runtime.run(tensor)


def test_wrong_input_shape_raises_error(tmp_path):

    model_path = create_test_model(
        tmp_path / "arcface.onnx"
    )

    runtime = ArcFaceRuntime(
        model_path=model_path
    )

    runtime.load()

    tensor = np.zeros(
        (1, 3, 224, 224),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        runtime.run(tensor)


def test_wrong_dtype_raises_error(tmp_path):

    model_path = create_test_model(
        tmp_path / "arcface.onnx"
    )

    runtime = ArcFaceRuntime(
        model_path=model_path
    )

    runtime.load()

    tensor = np.zeros(
        (1, 3, 112, 112),
        dtype=np.float64,
    )

    with pytest.raises(ValueError):
        runtime.run(tensor)


def test_nan_input_raises_error(tmp_path):

    model_path = create_test_model(
        tmp_path / "arcface.onnx"
    )

    runtime = ArcFaceRuntime(
        model_path=model_path
    )

    runtime.load()

    tensor = np.full(
        (1, 3, 112, 112),
        np.nan,
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        runtime.run(tensor)