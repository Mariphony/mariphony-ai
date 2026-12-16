"""Numerical tests for propagation augmentation and PCEN."""

from __future__ import annotations

import math

import torch
from mariphony_physics.seawater import sound_absorption_db_per_km

from mariphony_ai.augment.physics_augment import (
    PCEN,
    PhysicsDomainAugment,
    geometric_spreading_loss_db,
)


def test_propagation_attenuation_matches_spreading_and_francois_garrison() -> None:
    """A bin-centered tone obeys modeled spherical loss and absorption."""
    sample_rate_hz = 8192.0
    frequency_hz = 512.0
    time_s = torch.arange(8192, dtype=torch.float64) / sample_rate_hz
    input_signal = torch.sin(2.0 * math.pi * frequency_hz * time_s)
    distance_m = 120.0
    conditions = {
        "temperature_c": 10.0,
        "salinity_psu": 35.0,
        "depth_m": 100.0,
        "ph": 8.1,
    }

    augmented = PhysicsDomainAugment()(
        input_signal,
        sample_rate_hz=sample_rate_hz,
        distance_m=distance_m,
        **conditions,
    )
    expected_absorption = sound_absorption_db_per_km(
        frequency_hz=frequency_hz,
        **conditions,
    )
    expected_loss = geometric_spreading_loss_db(distance_m, 1.0) + (
        expected_absorption * distance_m / 1000.0
    )
    expected_ratio = 10.0 ** (-expected_loss / 20.0)
    actual_ratio = float(augmented.norm() / input_signal.norm())
    assert math.isclose(actual_ratio, expected_ratio, rel_tol=0.003)


def test_domain_shift_ph_spreading_and_ambient_noise_are_applied() -> None:
    """Changing pH changes FG loss, and ambient noise is added after propagation."""
    sample_rate_hz = 4096.0
    time_s = torch.arange(4096, dtype=torch.float64) / sample_rate_hz
    low_frequency_signal = torch.sin(2.0 * math.pi * 256.0 * time_s)
    augmenter = PhysicsDomainAugment()
    shared = {
        "sample_rate_hz": sample_rate_hz,
        "distance_m": 250_000.0,
        "temperature_c": 10.0,
        "salinity_psu": 35.0,
        "depth_m": 100.0,
    }
    future_ph = augmenter(low_frequency_signal, ph=7.7, **shared)
    baseline_ph = augmenter(low_frequency_signal, ph=8.1, **shared)
    assert future_ph.norm() > baseline_ph.norm()
    assert geometric_spreading_loss_db(100.0, 1.0, "cylindrical") == 20.0

    quiet = augmenter(
        low_frequency_signal,
        ph=8.1,
        distance_m=1.0,
        ambient_noise_rms_pa=0.0,
        **{key: value for key, value in shared.items() if key != "distance_m"},
    )
    noisy = augmenter(
        low_frequency_signal,
        ph=8.1,
        distance_m=1.0,
        ambient_noise_rms_pa=0.02,
        generator=torch.Generator().manual_seed(7),
        **{key: value for key, value in shared.items() if key != "distance_m"},
    )
    assert not torch.allclose(noisy, quiet)
    assert noisy.std() > quiet.std() * 0.9


def test_pcen_is_nearly_gain_invariant_and_differentiable() -> None:
    """PCEN compensates channel gain while retaining a gradient path."""
    torch.manual_seed(11)
    energy = torch.rand(2, 48, 80, dtype=torch.float64, requires_grad=True)
    pcen = PCEN(smoothing=0.1, alpha=1.0, delta=0.0, root=1.0, epsilon=1e-12)
    normalized = pcen(energy)
    gain_shifted = pcen(energy * 12.0)
    assert torch.allclose(normalized, gain_shifted, rtol=1e-8, atol=1e-8)
    torch.autograd.backward(normalized.mean())
    assert energy.grad is not None
    assert torch.isfinite(energy.grad).all()


def test_equal_distance_and_reference_distance_gives_zero_loss() -> None:
    sample_rate_hz = 4096.0
    time_s = torch.arange(4096, dtype=torch.float64) / sample_rate_hz
    sig = torch.sin(2.0 * math.pi * 512.0 * time_s)
    out = PhysicsDomainAugment()(
        sig,
        sample_rate_hz=sample_rate_hz,
        distance_m=500.0,
        reference_distance_m=500.0,
    )
    assert torch.allclose(out, sig, atol=1e-10)
