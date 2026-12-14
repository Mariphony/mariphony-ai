"""Classical ecoacoustic indices and explicit noise-bias diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class EcoacousticIndices:
    """Dimensionless indices computed from a linear-power spectrogram."""

    aci: float
    adi: float
    spectral_entropy: float
    ndsi: float


@dataclass(frozen=True, slots=True)
class AcousticBiasReport:
    """Heuristic screen for shrimp snaps and low-frequency vessel tonals."""

    snapping_shrimp_bias_score: float
    boat_noise_bias_score: float
    flags: tuple[str, ...]


def ecoacoustic_indices(
    power_spectrogram: FloatArray,
    frequency_hz: FloatArray,
    *,
    diversity_bands: int = 10,
    activity_threshold_db: float = -50.0,
    biophony_band_hz: tuple[float, float] = (2000.0, 8000.0),
    anthrophony_band_hz: tuple[float, float] = (1000.0, 2000.0),
) -> EcoacousticIndices:
    """Compute ACI, ADI, normalized spectral entropy, and NDSI.

    The input is nonnegative linear power with shape ``(frequency, time)``.
    ACI uses the sum of absolute frame-to-frame amplitude changes divided by
    the summed amplitude at each frequency. ADI counts active equal-width
    frequency bands relative to the maximum band level. Spectral entropy is
    Shannon entropy of the integrated frequency-power distribution, normalized
    to ``[0, 1]``. NDSI is ``(bio - anthro)/(bio + anthro)`` for the configured
    bands. Band choices and time resolution must be held fixed when comparing
    deployments.
    """
    power, frequencies = _validate_spectrogram(power_spectrogram, frequency_hz)
    if diversity_bands < 1:
        raise ValueError("diversity_bands must be positive")
    if not np.isfinite(activity_threshold_db) or activity_threshold_db > 0.0:
        raise ValueError("activity_threshold_db must be finite and non-positive")

    amplitude = np.sqrt(power)
    amplitude_sum = np.sum(amplitude, axis=1)
    variation = np.sum(np.abs(np.diff(amplitude, axis=1)), axis=1)
    aci_per_bin = np.divide(
        variation,
        amplitude_sum,
        out=np.zeros_like(variation),
        where=amplitude_sum > 0.0,
    )
    aci = float(np.mean(aci_per_bin))

    frequency_edges = np.linspace(frequencies[0], frequencies[-1], diversity_bands + 1)
    band_energy = _integrate_frequency_bands(power, frequencies, frequency_edges)
    max_band_energy = float(np.max(band_energy, initial=0.0))
    if max_band_energy > 0.0:
        relative_db = 10.0 * np.log10(
            np.maximum(band_energy, np.finfo(np.float64).tiny) / max_band_energy
        )
        adi = float(np.count_nonzero(relative_db >= activity_threshold_db))
    else:
        adi = 0.0

    total_by_frequency = np.sum(power, axis=1)
    total_power = float(np.sum(total_by_frequency))
    if total_power > 0.0 and len(total_by_frequency) > 1:
        probabilities = total_by_frequency / total_power
        nonzero = probabilities > 0.0
        entropy = -float(np.sum(probabilities[nonzero] * np.log(probabilities[nonzero])))
        spectral_entropy = entropy / float(np.log(len(probabilities)))
    else:
        spectral_entropy = 0.0

    bio_power = _band_energy(power, frequencies, biophony_band_hz)
    anthro_power = _band_energy(power, frequencies, anthrophony_band_hz)
    ndsi_denominator = bio_power + anthro_power
    ndsi = (bio_power - anthro_power) / ndsi_denominator if ndsi_denominator > 0.0 else 0.0
    return EcoacousticIndices(aci=aci, adi=adi, spectral_entropy=spectral_entropy, ndsi=ndsi)


def detect_snapping_shrimp_boat_bias(
    power_spectrogram: FloatArray,
    frequency_hz: FloatArray,
    *,
    shrimp_band_hz: tuple[float, float] = (2000.0, 20_000.0),
    boat_band_hz: tuple[float, float] = (20.0, 1000.0),
    flag_threshold: float = 0.5,
) -> AcousticBiasReport:
    """Screen for high-frequency impulsive snaps and narrowband low-frequency noise.

    Shrimp score combines high-band positive spectral flux with the fraction of
    high-band energy concentrated in the loudest frames. Boat score combines
    low-band energy fraction with the strongest narrowband line's share of
    low-band energy. These are interpretable screening features, not validated
    species/vessel classifiers; local labeled data should calibrate thresholds.
    """
    power, frequencies = _validate_spectrogram(power_spectrogram, frequency_hz)
    if not 0.0 <= flag_threshold <= 1.0:
        raise ValueError("flag_threshold must lie in [0, 1]")
    total_energy = float(np.sum(power))
    if total_energy <= 0.0:
        return AcousticBiasReport(0.0, 0.0, ())

    shrimp_mask = (frequencies >= shrimp_band_hz[0]) & (frequencies <= shrimp_band_hz[1])
    boat_mask = (frequencies >= boat_band_hz[0]) & (frequencies <= boat_band_hz[1])
    shrimp_power = power[shrimp_mask]
    boat_power = power[boat_mask]
    shrimp_score = 0.0
    if shrimp_power.size:
        frame_energy = np.sum(shrimp_power, axis=0)
        flux = (
            np.sum(np.maximum(np.diff(shrimp_power, axis=1), 0.0), axis=0)
            if shrimp_power.shape[1] > 1
            else np.zeros(1, dtype=np.float64)
        )
        normalized_flux = float(
            np.percentile(flux, 95) / max(float(np.mean(frame_energy)), np.finfo(np.float64).tiny)
        )
        high_band_share = float(np.sum(shrimp_power) / total_energy)
        shrimp_score = float(
            np.clip(
                (1.0 - np.exp(-normalized_flux)) * np.sqrt(high_band_share),
                0.0,
                1.0,
            )
        )
    boat_score = 0.0
    if boat_power.size:
        low_band_share = float(np.sum(boat_power) / total_energy)
        line_concentration = float(
            np.max(np.mean(boat_power, axis=1))
            / max(float(np.sum(np.mean(boat_power, axis=1))), np.finfo(np.float64).tiny)
        )
        boat_score = float(np.clip(low_band_share * line_concentration * 4.0, 0.0, 1.0))
    flags: list[str] = []
    if shrimp_score >= flag_threshold:
        flags.append("possible_snapping_shrimp_impulses")
    if boat_score >= flag_threshold:
        flags.append("possible_low_frequency_vessel_tonal")
    return AcousticBiasReport(shrimp_score, boat_score, tuple(flags))


def neural_biodiversity_embedding_score(
    embedding: Tensor,
    scoring_head: nn.Module,
) -> Tensor:
    """Evaluate a trained neural richness head on normalized embeddings.

    ``scoring_head`` must be trained against a declared biodiversity target;
    this function does not assign a hand-crafted interpretation to embedding
    coordinates.
    """
    if embedding.ndim != 2 or not torch.isfinite(embedding).all():
        raise ValueError("embedding must be a finite (batch, features) tensor")
    score = scoring_head(embedding)
    if not isinstance(score, Tensor):
        raise TypeError("scoring_head must return a tensor")
    if score.shape not in {(embedding.shape[0],), (embedding.shape[0], 1)}:
        raise ValueError("scoring_head must return one score per embedding")
    if not torch.isfinite(score).all():
        raise ValueError("scoring_head returned non-finite biodiversity scores")
    if torch.any(score < 0.0) or torch.any(score > 1.0):
        raise ValueError("scoring_head must return scores in [0, 1]")
    return score.reshape(embedding.shape[0])


def _validate_spectrogram(
    power_spectrogram: FloatArray,
    frequency_hz: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Validate linear-power spectrograms and monotonic frequency axes."""
    power = np.asarray(power_spectrogram, dtype=np.float64)
    frequencies = np.asarray(frequency_hz, dtype=np.float64)
    if power.ndim != 2 or min(power.shape) < 1:
        raise ValueError("power_spectrogram must have shape (frequency, time)")
    if frequencies.ndim != 1 or len(frequencies) != power.shape[0]:
        raise ValueError("frequency_hz must contain one value per spectrogram row")
    if not np.all(np.isfinite(power)) or np.any(power < 0.0):
        raise ValueError("power_spectrogram must be finite and nonnegative")
    if (
        not np.all(np.isfinite(frequencies))
        or np.any(frequencies < 0.0)
        or np.any(np.diff(frequencies) <= 0.0)
    ):
        raise ValueError("frequency_hz must be finite, nonnegative, and strictly increasing")
    return power, frequencies


def _integrate_frequency_bands(
    power: FloatArray,
    frequencies: FloatArray,
    edges_hz: FloatArray,
) -> FloatArray:
    """Sum energy across equal-width frequency bands."""
    band_values: list[float] = []
    for band_index in range(len(edges_hz) - 1):
        upper_inclusive = band_index == len(edges_hz) - 2
        selected = (frequencies >= edges_hz[band_index]) & (
            (frequencies <= edges_hz[band_index + 1])
            if upper_inclusive
            else (frequencies < edges_hz[band_index + 1])
        )
        band_values.append(float(np.sum(power[selected])))
    return np.asarray(band_values, dtype=np.float64)


def _band_energy(
    power: FloatArray,
    frequencies: FloatArray,
    band_hz: tuple[float, float],
) -> float:
    """Integrate discrete spectral power over a half-open frequency band."""
    lower, upper = band_hz
    if lower < 0.0 or upper <= lower:
        raise ValueError("frequency band must satisfy 0 <= lower < upper")
    selected = (frequencies >= lower) & (frequencies < upper)
    return float(np.sum(power[selected]))
