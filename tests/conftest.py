"""Synthetic, physically distinct underwater acoustic source fixtures."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
import torch
from scipy import signal
from torch import Tensor


@pytest.fixture(scope="session", autouse=True)
def _single_torch_thread() -> Iterator[None]:
    """Keep CPU unit tests deterministic and avoid thread oversubscription."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


@pytest.fixture
def synthetic_mixture() -> tuple[Tensor, Tensor, int]:
    """Return whale-like chirp, wave noise, vessel tone, and their mixture."""
    sample_rate_hz = 8192
    sample_count = sample_rate_hz * 2
    time_s = np.arange(sample_count, dtype=np.float64) / sample_rate_hz

    call_phase = 2.0 * np.pi * (320.0 * time_s + 0.5 * 520.0 * time_s**2)
    call_envelope = np.sin(np.pi * np.clip(time_s / 2.0, 0.0, 1.0)) ** 2
    biophony = 0.12 * np.sin(call_phase) * call_envelope

    random = np.random.default_rng(20261215)
    broadband = random.normal(0.0, 1.0, sample_count)
    surf_filter = signal.butter(4, 250.0, btype="lowpass", fs=sample_rate_hz, output="sos")
    surf = signal.sosfiltfilt(surf_filter, broadband)
    geophony = 0.04 * surf / max(float(np.std(surf)), 1e-12)

    vessel_envelope = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.4 * time_s)
    anthrophony = (
        0.08
        * vessel_envelope
        * (np.sin(2.0 * np.pi * 95.0 * time_s) + 0.35 * np.sin(2.0 * np.pi * 190.0 * time_s))
    )
    stems = np.stack((biophony, geophony, anthrophony)).astype(np.float32)
    mixture = torch.from_numpy(np.sum(stems, axis=0, dtype=np.float32))
    return mixture, torch.from_numpy(stems), sample_rate_hz
