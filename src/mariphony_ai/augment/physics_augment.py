"""Physics-informed acoustic propagation augmentation and PCEN.

Propagation amplitude follows the passive-acoustic transmission-loss convention
``TL = n*log10(r/r0) + alpha*r_km``: ``n=20`` for spherical spreading and
``n=10`` for cylindrical spreading. Seawater absorption is evaluated with the
Francois-Garrison (1982) implementation in :mod:`mariphony_physics.seawater`.
Ambient wind-noise coloration uses the Wenz/Knudsen rule-of-fives slope in its
published approximate 0.5-5 kHz range.
"""

from __future__ import annotations

from functools import lru_cache
from math import log10
from typing import Literal, cast

import numpy as np
import torch
from mariphony_physics.seawater import sound_absorption_db_per_km
from torch import Tensor, nn

SpreadingLaw = Literal["spherical", "cylindrical"]


def geometric_spreading_loss_db(
    distance_m: float,
    reference_distance_m: float,
    law: SpreadingLaw = "spherical",
) -> float:
    """Return relative geometric spreading loss in decibels.

    Spherical loss is ``20 log10(r/r0)`` for a point source in a free field.
    Cylindrical loss is ``10 log10(r/r0)`` for idealized energy confined to a
    waveguide. These are ideal reference laws, not corrections for boundaries,
    source directivity, or reverberation.
    """
    if not np.isfinite(distance_m) or distance_m <= 0.0:
        raise ValueError("distance_m must be finite and greater than zero")
    if not np.isfinite(reference_distance_m) or reference_distance_m <= 0.0:
        raise ValueError("reference_distance_m must be finite and greater than zero")
    if law not in {"spherical", "cylindrical"}:
        raise ValueError(f"unsupported spreading law: {law}")
    exponent = 20.0 if law == "spherical" else 10.0
    return exponent * log10(distance_m / reference_distance_m)


@lru_cache(maxsize=32)
def _absorption_lookup(
    temperature_c: float,
    salinity_psu: float,
    depth_m: float,
    ph: float,
    nyquist_hz: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Cache a frequency-resolved Francois-Garrison curve for one water state."""
    lookup_hz = np.geomspace(200.0, nyquist_hz, num=256)
    absorption_db_km = tuple(
        sound_absorption_db_per_km(
            temperature_c=(
                max(0.0, temperature_c)
                if float(frequency_hz) > 500_000.0
                else min(22.0, temperature_c)
            ),
            salinity_psu=(
                salinity_psu
                if float(frequency_hz) > 500_000.0
                else min(35.0, max(30.0, salinity_psu))
            ),
            depth_m=depth_m if float(frequency_hz) > 500_000.0 else min(3500.0, depth_m),
            frequency_hz=float(frequency_hz),
            ph=ph,
        )
        for frequency_hz in lookup_hz
    )
    return tuple(float(value) for value in lookup_hz), absorption_db_km


class PhysicsDomainAugment(nn.Module):
    """Apply frequency-dependent propagation, spreading, and ambient noise.

    Waveforms use pressure-equivalent sample units. The processor remains
    differentiable with respect to the input waveform; environmental transfer
    functions are treated as sampled physical parameters.
    """

    def forward(
        self,
        waveform_pa: Tensor,
        *,
        sample_rate_hz: float,
        distance_m: float,
        reference_distance_m: float = 1.0,
        temperature_c: float = 10.0,
        salinity_psu: float = 35.0,
        depth_m: float = 100.0,
        ph: float = 8.1,
        spreading: SpreadingLaw = "spherical",
        ambient_noise: Tensor | None = None,
        ambient_noise_rms_pa: float = 0.0,
        wind_speed_knots: float = 10.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Propagate a waveform through a specified seawater domain.

        ``waveform_pa`` has time on the last dimension and may have arbitrary
        leading batch/channel dimensions. The optional measured ambient trace
        must have the same shape. Otherwise, when ``ambient_noise_rms_pa`` is
        nonzero, a Wenz-shaped noise realization is generated and scaled to
        that RMS at the reference wind of 10 knots.
        """
        if waveform_pa.ndim < 1 or waveform_pa.shape[-1] < 2:
            raise ValueError("waveform_pa must have at least two samples on its last axis")
        if not waveform_pa.is_floating_point():
            raise ValueError("waveform_pa must have a floating-point dtype")
        if not torch.isfinite(waveform_pa).all():
            raise ValueError("waveform_pa must contain finite values")
        if not np.isfinite(sample_rate_hz) or sample_rate_hz < 400.0:
            raise ValueError("sample_rate_hz must be finite and at least 400 Hz")
        nyquist_hz = sample_rate_hz / 2.0
        if nyquist_hz > 1_000_000.0:
            raise ValueError("Nyquist frequency exceeds the Francois-Garrison model range")
        if not np.isfinite(ambient_noise_rms_pa) or ambient_noise_rms_pa < 0.0:
            raise ValueError("ambient_noise_rms_pa must be finite and non-negative")
        if not np.isfinite(wind_speed_knots) or not 2.5 <= wind_speed_knots <= 40.0:
            raise ValueError("wind_speed_knots must lie in the Wenz approximation range [2.5, 40]")

        spreading_loss = geometric_spreading_loss_db(
            distance_m,
            reference_distance_m,
            spreading,
        )
        grid_hz, alpha_db_km = _absorption_lookup(
            float(temperature_c),
            float(salinity_psu),
            float(depth_m),
            float(ph),
            float(nyquist_hz),
        )
        bins_hz = np.fft.rfftfreq(waveform_pa.shape[-1], d=1.0 / sample_rate_hz)
        absorption_at_bins = np.interp(
            bins_hz,
            np.asarray(grid_hz),
            np.asarray(alpha_db_km),
            left=0.0,
            right=alpha_db_km[-1],
        )
        absorption_at_bins[bins_hz < 200.0] = 0.0
        path_distance_km = (distance_m - reference_distance_m) / 1000.0
        total_loss_db = spreading_loss + absorption_at_bins * path_distance_km
        amplitude_gain = torch.as_tensor(
            np.power(10.0, -total_loss_db / 20.0),
            dtype=waveform_pa.dtype,
            device=waveform_pa.device,
        )
        spectrum = torch.fft.rfft(waveform_pa, dim=-1)
        propagated = cast(
            Tensor,
            torch.fft.irfft(
                spectrum * amplitude_gain,
                n=waveform_pa.shape[-1],
                dim=-1,
            ),
        )

        if ambient_noise is not None:
            if ambient_noise.shape != waveform_pa.shape:
                raise ValueError("ambient_noise must have the same shape as waveform_pa")
            if not torch.isfinite(ambient_noise).all():
                raise ValueError("ambient_noise must contain finite values")
            propagated = propagated + ambient_noise.to(
                device=waveform_pa.device,
                dtype=waveform_pa.dtype,
            )
        elif ambient_noise_rms_pa > 0.0:
            propagated = propagated + self._wind_noise(
                waveform_pa,
                sample_rate_hz,
                ambient_noise_rms_pa,
                wind_speed_knots,
                generator,
            )
        return propagated

    @staticmethod
    def _wind_noise(
        waveform: Tensor,
        sample_rate_hz: float,
        reference_rms_pa: float,
        wind_speed_knots: float,
        generator: torch.Generator | None,
    ) -> Tensor:
        """Generate band-limited noise shaped by the Wenz wind-noise slope."""
        sample_count = waveform.shape[-1]
        white_noise = torch.randn(
            waveform.shape,
            dtype=waveform.dtype,
            device=waveform.device,
            generator=generator,
        )
        spectrum = torch.fft.rfft(white_noise, dim=-1)
        frequencies_hz = torch.fft.rfftfreq(
            sample_count,
            d=1.0 / sample_rate_hz,
            device=waveform.device,
        )
        frequency_khz = frequencies_hz.clamp(min=0.5e3, max=5.0e3) / 1000.0
        wenz_relative_db = -(50.0 / 3.0) * torch.log10(frequency_khz)
        wind_level_db = (50.0 / 3.0) * log10(wind_speed_knots / 5.0)
        reference_wind_db = (50.0 / 3.0) * log10(10.0 / 5.0)
        spectral_shape = torch.pow(10.0, wenz_relative_db / 20.0)
        colored = torch.fft.irfft(spectrum * spectral_shape, n=sample_count, dim=-1)
        rms = torch.sqrt(torch.mean(torch.square(colored), dim=-1, keepdim=True))
        target_rms = reference_rms_pa * 10.0 ** ((wind_level_db - reference_wind_db) / 20.0)
        return cast(
            Tensor,
            colored * (target_rms / rms.clamp_min(torch.finfo(waveform.dtype).eps)),
        )


class PCEN(nn.Module):
    """Per-Channel Energy Normalization for channel/basin-robust features.

    Implements ``((E / (eps + M)^alpha + delta)^root - delta^root)`` where
    ``M`` is a causal first-order smoother of the input energy. The recurrence
    is evaluated over the final time axis and is fully differentiable.
    """

    def __init__(
        self,
        *,
        smoothing: float = 0.025,
        alpha: float = 0.98,
        delta: float = 2.0,
        root: float = 0.5,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if not 0.0 < smoothing <= 1.0:
            raise ValueError("smoothing must lie in (0, 1]")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must lie in [0, 1]")
        if delta < 0.0 or root <= 0.0 or epsilon <= 0.0:
            raise ValueError("delta must be non-negative and root/epsilon positive")
        self.smoothing = smoothing
        self.alpha = alpha
        self.delta = delta
        self.root = root
        self.epsilon = epsilon

    def forward(self, energy: Tensor) -> Tensor:
        """Normalize nonnegative energy shaped ``(..., frequency, time)``."""
        if energy.ndim < 1 or energy.shape[-1] < 1:
            raise ValueError("energy must have a non-empty time axis")
        if not energy.is_floating_point():
            raise ValueError("energy must use a floating-point dtype")
        if not torch.isfinite(energy).all() or torch.any(energy < 0.0):
            raise ValueError("energy must contain finite nonnegative values")

        smoother = energy[..., 0]
        smoothed_frames = [smoother]
        for frame_index in range(1, energy.shape[-1]):
            smoother = (1.0 - self.smoothing) * smoother + self.smoothing * energy[..., frame_index]
            smoothed_frames.append(smoother)
        smooth_energy = torch.stack(smoothed_frames, dim=-1)
        gain = torch.pow(self.epsilon + smooth_energy, -self.alpha)
        pcen = torch.pow(energy * gain + self.delta, self.root) - self.delta**self.root
        return cast(Tensor, pcen)
