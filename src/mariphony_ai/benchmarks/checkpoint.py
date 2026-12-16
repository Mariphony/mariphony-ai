"""Versioned safetensors/torch checkpoint serialization with SHA-256 and model cards.

Provides reproducible, integrity-verified checkpoint bundles pairing either
``safetensors`` (zero-pickle default) or ``torch`` weights with a validated
JSON model card recording architecture, calibration temperature, datasets,
and benchmark metrics.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import torch
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch import Tensor

from mariphony_ai.models.foundation import FoundationConfig, FoundationModel

CheckpointFormat = Literal["safetensors", "torch"]


class ModelCardMetadata(BaseModel):
    """Structured model card persisted alongside a versioned weight file."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=64)
    architecture: str = Field(default="MariphonyFoundationMAE")
    weights_filename: str = Field(min_length=1)
    weights_format: CheckpointFormat = "safetensors"
    sha256: str = Field(min_length=64, max_length=64)
    created_utc: datetime
    temperature: float = Field(default=1.0, gt=0.0)
    datasets: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    foundation_config: FoundationConfig


class CheckpointBundle(BaseModel):
    """Paths and verified metadata for a saved checkpoint bundle."""

    model_config = ConfigDict(extra="forbid")

    weights_path: Path
    card_path: Path
    card: ModelCardMetadata


def compute_file_sha256(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_versioned_checkpoint(
    model: FoundationModel,
    directory: str | Path,
    *,
    model_name: str = "mariphony-foundation",
    version: str = "0.2.0",
    weights_format: CheckpointFormat = "safetensors",
    temperature: float = 1.0,
    datasets: list[str] | None = None,
    metrics: dict[str, float] | None = None,
) -> CheckpointBundle:
    """Save model weights with SHA-256 checksum and a JSON model card.

    Parameters
    ----------
    model : FoundationModel
        Foundation model instance to serialize.
    directory : str | pathlib.Path
        Output directory where weights and ``.card.json`` are written.
    model_name : str, default="mariphony-foundation"
        Logical checkpoint identifier.
    version : str, default="0.2.0"
        Semantic version tag embedded in filenames and model card.
    weights_format : {"safetensors", "torch"}, default="safetensors"
        Serialization format. ``"safetensors"`` avoids pickle entirely.
    temperature : float, default=1.0
        Fitted post-hoc temperature scaling factor.
    datasets : list[str] | None, default=None
        Dataset identifiers used for training/evaluation.
    metrics : dict[str, float] | None, default=None
        Benchmark metrics recorded on the model card.

    Returns
    -------
    CheckpointBundle
        Paths and validated model card metadata.
    """
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_name}-v{version}"
    ext = "safetensors" if weights_format == "safetensors" else "pt"
    weights_path = out_dir / f"{stem}.{ext}"
    card_path = out_dir / f"{stem}.card.json"

    state_cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if weights_format == "safetensors":
        save_safetensors(state_cpu, str(weights_path))
    else:
        torch.save(state_cpu, weights_path)

    digest = compute_file_sha256(weights_path)
    card = ModelCardMetadata(
        model_name=model_name,
        version=version,
        weights_filename=weights_path.name,
        weights_format=weights_format,
        sha256=digest,
        created_utc=datetime.now(tz=UTC),
        temperature=float(temperature),
        datasets=list(datasets or []),
        metrics={k: float(v) for k, v in (metrics or {}).items()},
        foundation_config=model.config,
    )
    card_path.write_text(
        json.dumps(card.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return CheckpointBundle(weights_path=weights_path, card_path=card_path, card=card)


def load_versioned_checkpoint(
    card_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    verify_sha256: bool = True,
) -> tuple[FoundationModel, ModelCardMetadata]:
    """Load a versioned checkpoint bundle and verify its SHA-256 digest.

    Parameters
    ----------
    card_path : str | pathlib.Path
        Path to the ``.card.json`` model card file.
    map_location : str | torch.device, default="cpu"
        Target device for loaded tensors.
    verify_sha256 : bool, default=True
        Verify weights SHA-256 against the model card before deserializing.

    Returns
    -------
    tuple[FoundationModel, ModelCardMetadata]
        Restored foundation model in ``eval()`` mode and its model card.
    """
    card_file = Path(card_path)
    raw = json.loads(card_file.read_text(encoding="utf-8"))
    card = ModelCardMetadata.model_validate(raw)
    weights_path = card_file.parent / card.weights_filename
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint weights file missing: {weights_path}")

    if verify_sha256:
        actual = compute_file_sha256(weights_path)
        if actual != card.sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {weights_path.name}: expected {card.sha256}, got {actual}"
            )

    if card.weights_format == "safetensors":
        device_str = str(map_location)
        state = load_safetensors(str(weights_path), device=device_str)
    else:
        loaded = torch.load(weights_path, map_location=map_location, weights_only=True)
        if not isinstance(loaded, dict):
            raise ValueError("torch checkpoint root must be a state_dict mapping")
        state = cast(dict[str, Tensor], loaded)

    model = FoundationModel(card.foundation_config)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, card
