"""Acoustic estimates of surface wind and rainfall from ambient sound.

The wind inversion uses the approximate Wenz/Knudsen "rule of fives":
``NL = 51.02 - (50/3)*(log10(f_kHz)-log10(U_knots/5))``. It is an empirical
wind-generated noise approximation, not a full Wenz spectrum including
shipping, turbulence, depth, or site effects.

Rainfall uses Nystuen's band-level power law ``SPL = a0 + b*log10(R)``,
inverted as ``R = 10**((SPL-a0)/b)``. Its intercept and slope depend on
frequency band, sensor response, sea state, and rain type; coefficients must
be fitted to local gauge/acoustic pairs before operational use.

References
----------
Wenz, G. M. (1962), “Acoustic ambient noise in the ocean: spectra and
sources,” J. Acoust. Soc. Am. 34, 1936-1956.
Knudsen, V. O., Alford, R. S., and Emling, J. W. (1948), “Underwater ambient
noise,” J. Mar. Res. 7, 410-429.
Nystuen, J. A. (2001), “Listening to raindrops from underwater: An acoustic
disdrometer,” J. Atmos. Oceanic Technol. 18(10), 1640-1657; Nystuen, J. A.
and Amitai, E. (2003), J. Geophys. Res. 108(D8), 8378,
doi:10.1029/2001JD001481.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import linregress

_KNOT_TO_M_S = 0.5144444444444445
_WENZ_LEVEL_AT_REFERENCE = 51.02
_WENZ_DECADES_PER_LOG_WIND = 50.0 / 3.0


class NystuenRainCalibration(BaseModel):
    """Local Nystuen regression and its empirically supported rain interval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    intercept_db: float
    slope_db_per_decade: float = Field(gt=0.0)
    min_rain_rate_mm_h: float = Field(gt=0.0)
    max_rain_rate_mm_h: float = Field(gt=0.0)
    r_squared: float = Field(ge=0.0, le=1.0)
    frequency_band_hz: tuple[float, float] = (1000.0, 10_000.0)
    level_reference: Literal["dB re 1 uPa^2/Hz"] = "dB re 1 uPa^2/Hz"


class MeteorologyEstimate(BaseModel):
    """Wind and rainfall estimate derived from one acoustic observation."""

    wind_speed_m_s: float = Field(ge=0.0)
    rainfall_rate_mm_h: float = Field(ge=0.0)
    wind_model_frequency_hz: float = Field(gt=0.0)
    rainfall_calibration_band_hz: tuple[float, float]
    rainfall_calibration_r_squared: float = Field(ge=0.0, le=1.0)


def wenz_wind_noise_level_db(
    frequency_hz: float,
    wind_speed_knots: float,
) -> float:
    """Estimate wind-driven ambient spectral level in dB re 1 µPa²/Hz.

    The approximation is restricted to ``0.5 <= f <= 5 kHz`` and
    ``2.5 <= U <= 40 knots``. It does not separate wind from shipping or rain.
    """
    if not np.isfinite(frequency_hz) or not 500.0 <= frequency_hz <= 5000.0:
        raise ValueError("frequency_hz must lie in the Wenz approximation band [500, 5000]")
    if not np.isfinite(wind_speed_knots) or not 2.5 <= wind_speed_knots <= 40.0:
        raise ValueError("wind_speed_knots must lie in the approximation range [2.5, 40]")
    frequency_khz = frequency_hz / 1000.0
    return float(
        _WENZ_LEVEL_AT_REFERENCE
        - _WENZ_DECADES_PER_LOG_WIND * (np.log10(frequency_khz) - np.log10(wind_speed_knots / 5.0))
    )


def wind_speed_from_wenz_db(
    noise_level_db: float,
    frequency_hz: float,
) -> float:
    """Invert the Wenz/Knudsen wind-noise rule to surface speed in m/s.

    The inversion is only accepted when it yields a wind within the
    approximation's 2.5-40 knot range; values outside it would be
    extrapolations, not measured estimates.
    """
    if not np.isfinite(noise_level_db):
        raise ValueError("noise_level_db must be finite")
    if not np.isfinite(frequency_hz) or not 500.0 <= frequency_hz <= 5000.0:
        raise ValueError("frequency_hz must lie in the Wenz approximation band [500, 5000]")
    frequency_khz = frequency_hz / 1000.0
    log_wind_over_five = (
        np.log10(frequency_khz)
        - (_WENZ_LEVEL_AT_REFERENCE - noise_level_db) / _WENZ_DECADES_PER_LOG_WIND
    )
    wind_speed_knots = 5.0 * 10.0**log_wind_over_five
    if not 2.5 <= wind_speed_knots <= 40.0:
        raise ValueError("inferred wind lies outside the Wenz approximation range [2.5, 40] knots")
    return float(wind_speed_knots * _KNOT_TO_M_S)


def fit_nystuen_rain_calibration(
    sound_level_db: list[float] | np.ndarray,
    rain_rate_mm_h: list[float] | np.ndarray,
    *,
    frequency_band_hz: tuple[float, float] = (1000.0, 10_000.0),
) -> NystuenRainCalibration:
    """Fit ``SPL = a0 + b log10(R)`` from local gauge/acoustic observations."""
    levels = np.asarray(sound_level_db, dtype=np.float64)
    rates = np.asarray(rain_rate_mm_h, dtype=np.float64)
    if levels.ndim != 1 or rates.ndim != 1 or levels.shape != rates.shape or len(levels) < 3:
        raise ValueError("calibration requires at least three paired one-dimensional samples")
    if not np.all(np.isfinite(levels)) or not np.all(np.isfinite(rates)):
        raise ValueError("calibration observations must be finite")
    if np.any(rates <= 0.0):
        raise ValueError("rain rates must be greater than zero for logarithmic calibration")
    if np.ptp(rates) <= 0.0:
        raise ValueError("calibration rain rates must span a nonzero interval")
    lower, upper = frequency_band_hz
    if (
        not np.isfinite(lower)
        or not np.isfinite(upper)
        or lower < 1000.0
        or upper > 10_000.0
        or upper <= lower
    ):
        raise ValueError("Nystuen calibration band must lie within 1-10 kHz")
    regression = linregress(np.log10(rates), levels)
    if regression.slope <= 0.0:
        raise ValueError("fitted Nystuen slope must be positive")
    return NystuenRainCalibration(
        intercept_db=float(regression.intercept),
        slope_db_per_decade=float(regression.slope),
        min_rain_rate_mm_h=float(np.min(rates)),
        max_rain_rate_mm_h=float(np.max(rates)),
        r_squared=float(regression.rvalue**2),
        frequency_band_hz=frequency_band_hz,
    )


def rainfall_rate_from_nystuen_db(
    sound_level_db: float,
    calibration: NystuenRainCalibration,
) -> float:
    """Invert locally calibrated Nystuen band level into rain rate in mm/h."""
    if not np.isfinite(sound_level_db):
        raise ValueError("sound_level_db must be finite")
    rate = 10.0 ** ((sound_level_db - calibration.intercept_db) / calibration.slope_db_per_decade)
    if not calibration.min_rain_rate_mm_h <= rate <= calibration.max_rain_rate_mm_h:
        raise ValueError("inferred rainfall rate is outside the calibration interval")
    return float(rate)


def estimate_surface_meteorology(
    *,
    wind_noise_level_db: float,
    wind_frequency_hz: float,
    rainfall_sound_level_db: float,
    rain_calibration: NystuenRainCalibration,
) -> MeteorologyEstimate:
    """Estimate surface wind and rainfall from separate calibrated sound bands."""
    return MeteorologyEstimate(
        wind_speed_m_s=wind_speed_from_wenz_db(
            wind_noise_level_db,
            wind_frequency_hz,
        ),
        rainfall_rate_mm_h=rainfall_rate_from_nystuen_db(
            rainfall_sound_level_db,
            rain_calibration,
        ),
        wind_model_frequency_hz=wind_frequency_hz,
        rainfall_calibration_band_hz=rain_calibration.frequency_band_hz,
        rainfall_calibration_r_squared=rain_calibration.r_squared,
    )
