"""Dynamic INT8 ONNX export for edge acoustic inference."""

from __future__ import annotations

import copy
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import Tensor, nn

from mariphony_ai.models.foundation import FoundationModel


@dataclass(frozen=True, slots=True)
class ONNXExportResult:
    """Validated ONNX artifact and numerical parity measurement."""

    path: Path
    quantized_int8: bool
    maximum_absolute_error: float
    file_size_bytes: int


class _FoundationInference(nn.Module):
    """Keep only public inference tensors in the exported graph."""

    def __init__(self, model: FoundationModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, spectrogram: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        output = self.model(spectrogram, mask_ratio=0.0)
        return output.class_logits, output.embedding, output.biodiversity_score


def export_foundation_onnx(
    model: FoundationModel,
    output_path: str | Path,
    *,
    example_shape: tuple[int, int, int] = (1, 128, 256),
    quantize_int8: bool = True,
    opset_version: int = 17,
    parity_atol: float = 0.08,
    parity_rtol: float = 0.08,
) -> ONNXExportResult:
    """Export a dynamically shaped inference graph, optionally weight-INT8 quantized.

    Dynamic quantization targets ONNX ``MatMul``/``Gemm`` weights (transformer
    and prediction heads). Export is verified using ONNX Runtime against the
    source PyTorch model on the supplied example batch. Unsupported source
    operators, invalid artifacts, or excessive numerical drift raise errors.
    """
    if len(example_shape) != 3 or any(dimension < 1 for dimension in example_shape):
        raise ValueError("example_shape must be positive (batch, frequency, time)")
    if opset_version < 17:
        raise ValueError("opset_version must be at least 17")
    if parity_atol < 0.0 or parity_rtol < 0.0:
        raise ValueError("parity tolerances must be nonnegative")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_model = copy.deepcopy(model).to(device="cpu").eval()
    export_model = _FoundationInference(source_model).eval()
    example = torch.randn(example_shape, dtype=torch.float32)
    reference = _run_torch(export_model, example)

    with tempfile.NamedTemporaryFile(
        prefix=".foundation-fp32-",
        suffix=".onnx",
        dir=destination.parent,
        delete=False,
    ) as temporary_file:
        float_model_path = Path(temporary_file.name)
    with tempfile.NamedTemporaryFile(
        prefix=".foundation-stage-",
        suffix=".onnx",
        dir=destination.parent,
        delete=False,
    ) as temporary_file:
        staged_path = Path(temporary_file.name)
    try:
        torch.onnx.export(
            export_model,
            (example,),
            str(float_model_path),
            input_names=["spectrogram"],
            output_names=["class_logits", "embedding", "biodiversity_score"],
            dynamic_axes={
                "spectrogram": {
                    0: "batch",
                    1: "frequency_bins",
                    2: "time_frames",
                },
                "class_logits": {0: "batch"},
                "embedding": {0: "batch"},
                "biodiversity_score": {0: "batch"},
            },
            opset_version=opset_version,
            dynamo=False,
        )
        if quantize_int8:
            quantize_dynamic(
                model_input=str(float_model_path),
                model_output=str(staged_path),
                weight_type=QuantType.QInt8,
                per_channel=True,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
        else:
            float_model_path.replace(staged_path)

        model_proto = onnx.load(str(staged_path), load_external_data=True)
        onnx.checker.check_model(model_proto)
        session = ort.InferenceSession(
            str(staged_path),
            providers=["CPUExecutionProvider"],
        )
        actual = session.run(
            ["class_logits", "embedding", "biodiversity_score"],
            {"spectrogram": example.numpy()},
        )
        maximum_error = _assert_parity(
            reference,
            actual,
            atol=parity_atol,
            rtol=parity_rtol,
        )
        staged_path.replace(destination)
        return ONNXExportResult(
            path=destination,
            quantized_int8=quantize_int8,
            maximum_absolute_error=maximum_error,
            file_size_bytes=destination.stat().st_size,
        )
    finally:
        if float_model_path.exists():
            float_model_path.unlink()
        if staged_path.exists():
            staged_path.unlink()


def _run_torch(model: nn.Module, spectrogram: Tensor) -> tuple[np.ndarray, ...]:
    """Run model inference and convert outputs to NumPy arrays."""
    with torch.inference_mode():
        return tuple(output.detach().cpu().numpy() for output in model(spectrogram))


def _assert_parity(
    expected: tuple[np.ndarray, ...],
    actual: list[np.ndarray],
    *,
    atol: float,
    rtol: float,
) -> float:
    """Raise for non-finite or out-of-tolerance ONNX outputs."""
    if len(expected) != len(actual):
        raise RuntimeError("ONNX Runtime returned a different number of outputs")
    maximum_error = 0.0
    for reference_output, onnx_output in zip(expected, actual, strict=True):
        if reference_output.shape != onnx_output.shape:
            raise RuntimeError("ONNX Runtime output shape differs from PyTorch")
        if not np.all(np.isfinite(onnx_output)):
            raise RuntimeError("ONNX Runtime returned non-finite output values")
        maximum_error = max(
            maximum_error,
            float(np.max(np.abs(reference_output - onnx_output), initial=0.0)),
        )
        np.testing.assert_allclose(
            onnx_output,
            reference_output,
            atol=atol,
            rtol=rtol,
            err_msg="ONNX Runtime output is outside the configured PyTorch parity tolerance",
        )
    return maximum_error
