"""Time-frequency mask separator for biological, geological, and human noise."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

STEM_NAMES = ("biophony", "geophony", "anthrophony")


class SeparatorOutput(NamedTuple):
    """Nonnegative magnitude estimates and their soft masks."""

    stems: Tensor
    masks: Tensor


class AcousticStemSeparator(nn.Module):
    """Compact convolutional U-Net with mixture-consistent soft masks.

    Inputs and outputs are nonnegative magnitude spectrograms shaped
    ``(batch, frequency, time)``. The three masks sum to one per time-frequency
    cell, so their magnitude estimates sum exactly to the observed mixture.
    Complex phase reconstruction is intentionally left to the caller.
    """

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        if base_channels < 4:
            raise ValueError("base_channels must be at least four")
        self.encoder_1 = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.encoder_2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(base_channels * 3, base_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(base_channels, 3, kernel_size=1),
        )

    def forward(self, mixture_magnitude: Tensor) -> SeparatorOutput:
        """Estimate the three source magnitudes from a mixed spectrogram."""
        if mixture_magnitude.ndim == 4:
            if mixture_magnitude.shape[1] != 1:
                raise ValueError("4-D mixture input must have one channel")
            mixture = mixture_magnitude[:, 0]
        elif mixture_magnitude.ndim == 3:
            mixture = mixture_magnitude
        else:
            raise ValueError("mixture must have shape (batch, frequency, time)")
        if not mixture.is_floating_point() or not torch.isfinite(mixture).all():
            raise ValueError("mixture must contain finite floating-point values")
        if torch.any(mixture < 0.0):
            raise ValueError("magnitude spectrograms must be nonnegative")

        image = mixture.unsqueeze(1)
        shallow = self.encoder_1(image)
        deep = self.bottleneck(self.encoder_2(shallow))
        upsampled = functional.interpolate(
            deep,
            size=shallow.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        logits = self.decoder(torch.cat((shallow, upsampled), dim=1))
        masks = torch.softmax(logits, dim=1)
        stems = masks * image
        return SeparatorOutput(stems=stems, masks=masks)


def separator_objective(
    output: SeparatorOutput,
    reference_stems: Tensor,
    *,
    mixture_weight: float = 0.1,
) -> Tensor:
    """Compute source reconstruction plus a mixture-consistency penalty."""
    if reference_stems.shape != output.stems.shape:
        raise ValueError("reference_stems must match the predicted stem tensor")
    if mixture_weight < 0.0:
        raise ValueError("mixture_weight must be nonnegative")
    source_loss = torch.mean(torch.abs(output.stems - reference_stems))
    mixture = torch.sum(reference_stems, dim=1)
    estimated_mixture = torch.sum(output.stems, dim=1)
    consistency_loss = torch.mean(torch.abs(estimated_mixture - mixture))
    return source_loss + mixture_weight * consistency_loss
