"""ONNX dynamic INT8 export and numerical parity checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from mariphony_ai.export.edge_onnx import export_foundation_onnx
from mariphony_ai.models.foundation import FoundationConfig, FoundationModel


def test_dynamic_int8_onnx_export_matches_torch(tmp_path: Path) -> None:
    """A small foundation model exports to a checked, numerically close ONNX."""
    torch.manual_seed(0)
    model = FoundationModel(
        FoundationConfig(
            num_taxa=3,
            patch_size_frequency=4,
            patch_size_time=4,
            model_width=16,
            encoder_layers=1,
            attention_heads=4,
            embedding_size=8,
        )
    )
    result = export_foundation_onnx(
        model,
        tmp_path / "foundation.int8.onnx",
        example_shape=(1, 24, 40),
        quantize_int8=True,
    )
    assert result.path.is_file()
    assert result.quantized_int8
    assert result.file_size_bytes > 0
    assert result.maximum_absolute_error < 0.08

    session = ort.InferenceSession(str(result.path), providers=["CPUExecutionProvider"])
    outputs = session.run(
        None,
        {"spectrogram": np.ones((2, 28, 44), dtype=np.float32)},
    )
    assert outputs[0].shape == (2, 3)
    assert outputs[1].shape == (2, 8)
    assert outputs[2].shape == (2,)
