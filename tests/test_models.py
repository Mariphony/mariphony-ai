"""Forward/backward and mixture consistency tests for the acoustic models."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.nn import functional

from mariphony_ai.models.foundation import (
    FoundationConfig,
    FoundationModel,
    masked_reconstruction_loss,
)
from mariphony_ai.models.separator import AcousticStemSeparator, separator_objective


def _small_foundation() -> FoundationModel:
    """Build a CPU-sized encoder configuration for tests."""
    return FoundationModel(
        FoundationConfig(
            num_taxa=4,
            patch_size_frequency=4,
            patch_size_time=4,
            model_width=16,
            encoder_layers=1,
            attention_heads=4,
            embedding_size=8,
        )
    )


def test_masked_autoencoder_classification_and_embedding_backward() -> None:
    """Masked reconstruction, taxa classification, and embedding heads train."""
    torch.manual_seed(19)
    model = _small_foundation()
    spectrogram = torch.rand(3, 31, 47)
    labels = torch.tensor([0, 2, 3])
    output = model(spectrogram, mask_ratio=0.5)

    assert output.reconstruction.shape == spectrogram.shape
    assert output.class_logits.shape == (3, 4)
    assert output.embedding.shape == (3, 8)
    assert torch.allclose(output.embedding.norm(dim=-1), torch.ones(3), atol=1e-6)
    assert output.masked_pixels.any()
    loss = (
        masked_reconstruction_loss(output, spectrogram)
        + functional.cross_entropy(output.class_logits, labels)
        + output.biodiversity_score.mean()
    )
    torch.autograd.backward(loss)
    assert model.patch_embed.weight.grad is not None
    assert model.classifier.weight.grad is not None
    assert model.embedding_projection.weight.grad is not None


def test_foundation_checkpoint_round_trips_config_and_weights(tmp_path: Path) -> None:
    """A saved architecture can be restored without unsafe pickle loading."""
    model = _small_foundation().eval()
    checkpoint_path = model.save_checkpoint(tmp_path / "foundation.pt")
    restored = FoundationModel.load_checkpoint(checkpoint_path).eval()
    sample = torch.rand(1, 24, 32)
    with torch.inference_mode():
        expected = model(sample, mask_ratio=0.0).class_logits
        actual = restored(sample, mask_ratio=0.0).class_logits
    assert torch.equal(expected, actual)


def test_separator_stems_sum_to_synthetic_multisource_mixture(
    synthetic_mixture: tuple[torch.Tensor, torch.Tensor, int],
) -> None:
    """A three-source waveform mixture runs through a trainable mask separator."""
    mixture_wave, source_waves, _ = synthetic_mixture
    window = torch.hann_window(256)
    mixture_spectrum = torch.stft(
        mixture_wave,
        n_fft=256,
        hop_length=64,
        window=window,
        return_complex=True,
    )
    source_spectra = torch.stack(
        [
            torch.stft(
                source,
                n_fft=256,
                hop_length=64,
                window=window,
                return_complex=True,
            )
            for source in source_waves
        ]
    )
    mixture_magnitude = mixture_spectrum.abs().unsqueeze(0)
    target_magnitudes = source_spectra.abs().unsqueeze(0)

    model = AcousticStemSeparator(base_channels=8)
    output = model(mixture_magnitude)
    assert output.stems.shape == (1, 3, *mixture_spectrum.shape)
    assert torch.allclose(output.masks.sum(dim=1), torch.ones_like(mixture_magnitude))
    assert torch.allclose(output.stems.sum(dim=1), mixture_magnitude, atol=1e-6)

    loss = separator_objective(output, target_magnitudes)
    torch.autograd.backward(loss)
    assert model.encoder_1[0].weight.grad is not None
