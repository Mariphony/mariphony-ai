"""Numerical tests for ecoacoustic indices, density, and met-cryo inversions."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from mariphony_ai.analytics.density import (
    effective_detection_area_km2,
    estimate_call_density,
)
from mariphony_ai.analytics.indices import (
    detect_snapping_shrimp_boat_bias,
    ecoacoustic_indices,
    neural_biodiversity_embedding_score,
)
from mariphony_ai.analytics.met_cryo import (
    estimate_surface_meteorology,
    fit_nystuen_rain_calibration,
    rainfall_rate_from_nystuen_db,
    wenz_wind_noise_level_db,
    wind_speed_from_wenz_db,
)


def test_classical_ecoacoustic_indices_and_noise_bias_detector() -> None:
    """Linear-power spectra produce bounded indices and interpretable bias flags."""
    frequencies = np.linspace(0.0, 10_000.0, 1001)
    power = np.zeros((len(frequencies), 32), dtype=np.float64)
    power[9, :] = 4.0
    power[300:450, :] = 1.0
    power[450:600, 8:16] = 8.0
    power[700:900, 20:24] = 12.0

    indices = ecoacoustic_indices(
        power,
        frequencies,
        diversity_bands=10,
        activity_threshold_db=-40.0,
    )
    assert indices.aci > 0.0
    assert 0.0 < indices.adi <= 10.0
    assert 0.0 <= indices.spectral_entropy <= 1.0
    assert -1.0 <= indices.ndsi <= 1.0
    assert indices.ndsi > 0.0

    bias = detect_snapping_shrimp_boat_bias(power, frequencies)
    assert 0.0 <= bias.snapping_shrimp_bias_score <= 1.0
    assert 0.0 <= bias.boat_noise_bias_score <= 1.0
    assert bias.flags


def test_learned_biodiversity_score_uses_a_trainable_embedding_head() -> None:
    """The embedding score comes from a differentiable learned module."""
    head = nn.Sequential(nn.Linear(8, 1), nn.Sigmoid())
    embedding = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1).requires_grad_()
    score = neural_biodiversity_embedding_score(embedding, head)
    assert score.shape == (5,)
    assert torch.all((score >= 0.0) & (score <= 1.0))
    torch.autograd.backward(score.mean())
    assert embedding.grad is not None
    assert head[0].weight.grad is not None


def test_poisson_gamma_density_posterior_has_ordered_credible_interval() -> None:
    """Integrated detection area and gamma-Poisson posterior are unit-consistent."""
    area = effective_detection_area_km2(100.0, decay_shape=2.0)
    assert area == pytest.approx(np.pi * 100.0**2 / 1_000_000.0)
    estimate = estimate_call_density(
        24,
        observation_duration_h=6.0,
        calls_per_animal_h=2.0,
        detection_scale_m=100.0,
        detection_decay_shape=2.0,
        prior_shape=1.0,
        prior_rate=1.0,
    )
    assert estimate.credible_interval_low >= 0.0
    assert estimate.credible_interval_low < estimate.animals_per_km2_median
    assert estimate.animals_per_km2_median < estimate.credible_interval_high
    assert estimate.credible_interval_high > estimate.credible_interval_low
    assert estimate.animals_per_km2_mean > 0.0


def test_wenz_and_calibrated_nystuen_equations_invert_round_trip() -> None:
    """Wenz wind and field-calibrated Nystuen rainfall recover known inputs."""
    expected_wind_knots = 12.0
    wind_level = wenz_wind_noise_level_db(1800.0, expected_wind_knots)
    wind_speed_m_s = wind_speed_from_wenz_db(wind_level, 1800.0)
    assert wind_speed_m_s == pytest.approx(expected_wind_knots * 0.5144444444)

    rainfall_rates = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 50.0])
    intercept_db = 62.0
    slope = 1.53
    sound_levels = intercept_db + slope * np.log10(rainfall_rates)
    calibration = fit_nystuen_rain_calibration(
        sound_levels,
        rainfall_rates,
        frequency_band_hz=(2000.0, 8000.0),
    )
    estimate = rainfall_rate_from_nystuen_db(
        intercept_db + slope * np.log10(10.0),
        calibration,
    )
    assert estimate == pytest.approx(10.0)
    combined = estimate_surface_meteorology(
        wind_noise_level_db=wind_level,
        wind_frequency_hz=1800.0,
        rainfall_sound_level_db=intercept_db + slope * np.log10(5.0),
        rain_calibration=calibration,
    )
    assert combined.wind_speed_m_s == pytest.approx(wind_speed_m_s)
    assert combined.rainfall_rate_mm_h == pytest.approx(5.0)
