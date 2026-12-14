"""Masked spectrogram autoencoder and multi-taxa acoustic representation model."""

from __future__ import annotations

from math import log
from pathlib import Path
from typing import NamedTuple, cast

import torch
import torch.nn.functional as functional
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor, nn


class FoundationConfig(BaseModel):
    """Serializable configuration for the lightweight foundation encoder."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    num_taxa: int = Field(ge=2)
    patch_size_frequency: int = Field(default=8, ge=1)
    patch_size_time: int = Field(default=8, ge=1)
    model_width: int = Field(default=128, ge=8)
    encoder_layers: int = Field(default=4, ge=1, le=24)
    attention_heads: int = Field(default=4, ge=1)
    embedding_size: int = Field(default=64, ge=2)

    @model_validator(mode="after")
    def _check_attention_width(self) -> FoundationConfig:
        if self.model_width % self.attention_heads:
            raise ValueError("model_width must be divisible by attention_heads")
        if self.model_width % 2:
            raise ValueError("model_width must be even for sinusoidal positions")
        return self


class FoundationOutput(NamedTuple):
    """Autoencoder reconstruction and supervised/discovery representations."""

    reconstruction: Tensor
    class_logits: Tensor
    embedding: Tensor
    biodiversity_score: Tensor
    masked_pixels: Tensor


class _DynamicSelfAttention(nn.Module):
    """Multi-head self-attention with shape-dynamic ONNX-compatible reshapes."""

    def __init__(self, model_width: int, attention_heads: int) -> None:
        super().__init__()
        self.model_width = model_width
        self.attention_heads = attention_heads
        self.head_width = model_width // attention_heads
        self.qkv = nn.Linear(model_width, model_width * 3)
        self.output_projection = nn.Linear(model_width, model_width)

    def forward(self, tokens: Tensor) -> Tensor:
        batch, token_count, _ = tokens.shape
        qkv = self.qkv(tokens).reshape(
            batch,
            token_count,
            3,
            self.attention_heads,
            self.head_width,
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = torch.matmul(query, key.transpose(-2, -1))
        attention = (attention * (self.head_width**-0.5)).softmax(dim=-1)
        context = torch.matmul(attention, value)
        context = context.transpose(1, 2).reshape(
            batch,
            token_count,
            self.model_width,
        )
        return cast(Tensor, self.output_projection(context))


class _TransformerBlock(nn.Module):
    """Pre-normalized transformer block using dynamic self-attention."""

    def __init__(self, config: FoundationConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.model_width)
        self.attention = _DynamicSelfAttention(
            config.model_width,
            config.attention_heads,
        )
        self.attention_dropout = nn.Dropout(0.1)
        self.feed_forward_norm = nn.LayerNorm(config.model_width)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.model_width, config.model_width * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(config.model_width * 4, config.model_width),
        )
        self.feed_forward_dropout = nn.Dropout(0.1)

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = tokens + self.attention_dropout(self.attention(self.attention_norm(tokens)))
        return cast(
            Tensor,
            tokens + self.feed_forward_dropout(self.feed_forward(self.feed_forward_norm(tokens))),
        )


class FoundationModel(nn.Module):
    """Patch-masked spectrogram autoencoder with taxon and embedding heads.

    Input is a linear or log-scaled spectrogram shaped ``(batch, frequency,
    time)``. Random patch masking is active when ``mask_ratio`` is positive;
    pass zero for deterministic inference and ONNX export.
    """

    def __init__(self, config: FoundationConfig) -> None:
        super().__init__()
        self.config = config
        self.num_taxa = config.num_taxa
        patch = (config.patch_size_frequency, config.patch_size_time)
        patch_values = patch[0] * patch[1]
        self.patch_embed = nn.Conv2d(
            in_channels=1,
            out_channels=config.model_width,
            kernel_size=patch,
            stride=patch,
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.model_width))
        self.encoder = nn.Sequential(
            *(_TransformerBlock(config) for _ in range(config.encoder_layers))
        )
        self.decoder_norm = nn.LayerNorm(config.model_width)
        self.patch_decoder = nn.Linear(config.model_width, patch_values)
        self.classifier = nn.Linear(config.model_width, config.num_taxa)
        self.embedding_projection = nn.Linear(config.model_width, config.embedding_size)
        self.biodiversity_head = nn.Sequential(
            nn.Linear(config.embedding_size, 1),
            nn.Sigmoid(),
        )
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(
        self,
        spectrogram: Tensor,
        *,
        mask_ratio: float = 0.0,
    ) -> FoundationOutput:
        """Encode a spectrogram and reconstruct the masked patch content."""
        if spectrogram.ndim == 4:
            if spectrogram.shape[1] != 1:
                raise ValueError("4-D spectrogram input must have one channel")
            inputs = spectrogram[:, 0]
        elif spectrogram.ndim == 3:
            inputs = spectrogram
        else:
            raise ValueError("spectrogram must have shape (batch, frequency, time)")
        if not torch.onnx.is_in_onnx_export():
            if inputs.shape[0] < 1 or inputs.shape[1] < 1 or inputs.shape[2] < 1:
                raise ValueError(
                    "spectrogram batch, frequency, and time dimensions must be non-empty"
                )
            if not torch.is_floating_point(inputs) or not torch.isfinite(inputs).all():
                raise ValueError("spectrogram values must be finite floating-point values")
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError("mask_ratio must lie in [0, 1)")

        batch, frequency_bins, time_frames = inputs.shape
        patch_frequency = self.config.patch_size_frequency
        patch_time = self.config.patch_size_time
        padded_frequency = frequency_bins + (-frequency_bins % patch_frequency)
        padded_time = time_frames + (-time_frames % patch_time)
        padded = functional.pad(
            inputs.unsqueeze(1),
            (0, padded_time - time_frames, 0, padded_frequency - frequency_bins),
        )
        patch_grid = self.patch_embed(padded)
        grid_frequency, grid_time = patch_grid.shape[-2:]
        tokens = patch_grid.flatten(2).transpose(1, 2)
        position = _sinusoidal_positions(
            tokens.shape[1],
            self.config.model_width,
            tokens.device,
            tokens.dtype,
        )
        tokens = tokens + position.unsqueeze(0)
        mask = self._patch_mask(batch, tokens.shape[1], mask_ratio, tokens.device)
        masked_tokens = torch.where(
            mask.unsqueeze(-1),
            self.mask_token.expand(batch, tokens.shape[1], -1),
            tokens,
        )
        encoded = self.encoder(masked_tokens)
        pooled = encoded.mean(dim=1)
        embedding = functional.normalize(self.embedding_projection(pooled), p=2, dim=-1)
        logits = self.classifier(pooled)
        biodiversity_score = self.biodiversity_head(embedding).squeeze(-1)

        patch_values = self.patch_decoder(self.decoder_norm(encoded))
        reconstruction = (
            patch_values.reshape(
                batch,
                grid_frequency,
                grid_time,
                patch_frequency,
                patch_time,
            )
            .permute(0, 1, 3, 2, 4)
            .reshape(batch, padded_frequency, padded_time)
        )[:, :frequency_bins, :time_frames]
        pixel_mask = (
            mask.reshape(batch, grid_frequency, grid_time)
            .repeat_interleave(patch_frequency, dim=1)
            .repeat_interleave(patch_time, dim=2)
        )[:, :frequency_bins, :time_frames]
        return FoundationOutput(
            reconstruction=reconstruction,
            class_logits=logits,
            embedding=embedding,
            biodiversity_score=biodiversity_score,
            masked_pixels=pixel_mask,
        )

    @staticmethod
    def _patch_mask(
        batch: int,
        token_count: int,
        mask_ratio: float,
        device: torch.device,
    ) -> Tensor:
        """Sample independent random patch masks per example."""
        if mask_ratio == 0.0:
            return torch.zeros((batch, token_count), dtype=torch.bool, device=device)
        mask_count = min(token_count - 1, int(token_count * mask_ratio))
        random_order = torch.rand(batch, token_count, device=device).argsort(dim=1)
        mask = torch.zeros((batch, token_count), dtype=torch.bool, device=device)
        mask.scatter_(1, random_order[:, :mask_count], True)
        return mask

    def save_checkpoint(self, path: str | Path) -> Path:
        """Write weights and validated architecture settings for API loading."""
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.config.model_dump(mode="json"),
                "state_dict": self.state_dict(),
            },
            checkpoint_path,
        )
        return checkpoint_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> FoundationModel:
        """Load a model checkpoint saved by :meth:`save_checkpoint`."""
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("checkpoint root must be a mapping")
        config = FoundationConfig.model_validate(checkpoint.get("config"))
        raw_state = checkpoint.get("state_dict")
        if not isinstance(raw_state, dict):
            raise ValueError("checkpoint must contain a state_dict mapping")
        model = cls(config)
        model.load_state_dict(cast(dict[str, Tensor], raw_state), strict=True)
        return model


def masked_reconstruction_loss(output: FoundationOutput, target: Tensor) -> Tensor:
    """Mean-square reconstruction loss over masked spectrogram cells only."""
    if target.ndim == 4:
        if target.shape[1] != 1:
            raise ValueError("4-D target spectrogram must have one channel")
        target = target[:, 0]
    if target.shape != output.reconstruction.shape:
        raise ValueError("target shape must match the reconstructed spectrogram")
    mask = output.masked_pixels.to(dtype=target.dtype)
    squared_error = torch.square(output.reconstruction - target) * mask
    return squared_error.sum() / mask.sum().clamp_min(1.0)


def _sinusoidal_positions(
    token_count: int,
    model_width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Create dynamic-length sinusoidal transformer positions."""
    positions = torch.arange(token_count, device=device, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, model_width, 2, device=device, dtype=torch.float32)
        * (-log(10_000.0) / model_width)
    )
    phases = positions * frequencies.unsqueeze(0)
    result = torch.zeros((token_count, model_width), device=device, dtype=torch.float32)
    result[:, 0::2] = torch.sin(phases)
    result[:, 1::2] = torch.cos(phases)
    return result.to(dtype=dtype)
