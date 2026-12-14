"""Bayesian call-rate density estimation with an integrated detection function."""

from __future__ import annotations

from math import gamma, pi

from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import gamma as gamma_distribution


class DensityEstimate(BaseModel):
    """Posterior density summary in animals per square kilometre."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    animals_per_km2_mean: float = Field(ge=0.0)
    animals_per_km2_median: float = Field(ge=0.0)
    credible_interval_low: float = Field(ge=0.0)
    credible_interval_high: float = Field(ge=0.0)
    credible_level: float = Field(gt=0.0, lt=1.0)
    effective_detection_area_km2: float = Field(gt=0.0)
    posterior_shape: float = Field(gt=0.0)
    posterior_rate: float = Field(gt=0.0)


def effective_detection_area_km2(
    detection_scale_m: float,
    decay_shape: float = 2.0,
) -> float:
    """Integrate radial detection ``p(r)=exp(-(r/r0)^shape)`` over a plane.

    The result is ``pi*r0^2*Gamma(1+2/shape)`` square metres, converted to
    square kilometres. ``detection_scale_m`` is the e-folding range, not a
    hard cutoff. The radially symmetric model assumes an unobstructed,
    horizontally homogeneous detection field.
    """
    if detection_scale_m <= 0.0:
        raise ValueError("detection_scale_m must be greater than zero")
    if decay_shape <= 0.0:
        raise ValueError("decay_shape must be greater than zero")
    area_m2 = pi * detection_scale_m**2 * gamma(1.0 + 2.0 / decay_shape)
    return area_m2 / 1_000_000.0


def estimate_call_density(
    call_count: int,
    *,
    observation_duration_h: float,
    calls_per_animal_h: float,
    detection_scale_m: float,
    detection_decay_shape: float = 2.0,
    prior_shape: float = 0.5,
    prior_rate: float = 0.5,
    credible_level: float = 0.95,
) -> DensityEstimate:
    """Estimate animal density from a Poisson call count and detection model.

    If ``D`` is density in animals/km², ``A_eff`` the integrated detection area,
    ``T`` recording time in hours, and ``q`` mean calls per animal-hour, the
    observation model is ``K | D ~ Poisson(D*A_eff*T*q)``. A Gamma(shape, rate)
    prior is conjugate, yielding posterior parameters ``a+K`` and ``b+A_eff*T*q``.
    The call rate and detection scale should come from independent field
    calibration; posterior intervals do not account for their uncertainty.
    """
    if isinstance(call_count, bool) or call_count < 0:
        raise ValueError("call_count must be a non-negative integer")
    if not isinstance(call_count, int):
        raise ValueError("call_count must be a non-negative integer")
    if observation_duration_h <= 0.0:
        raise ValueError("observation_duration_h must be greater than zero")
    if calls_per_animal_h <= 0.0:
        raise ValueError("calls_per_animal_h must be greater than zero")
    if prior_shape <= 0.0 or prior_rate <= 0.0:
        raise ValueError("Gamma prior shape and rate must be greater than zero")
    if not 0.0 < credible_level < 1.0:
        raise ValueError("credible_level must lie strictly between zero and one")

    area_km2 = effective_detection_area_km2(
        detection_scale_m,
        detection_decay_shape,
    )
    exposure = area_km2 * observation_duration_h * calls_per_animal_h
    posterior_shape = prior_shape + call_count
    posterior_rate = prior_rate + exposure
    tail_probability = (1.0 - credible_level) / 2.0
    lower = gamma_distribution.ppf(
        tail_probability,
        a=posterior_shape,
        scale=1.0 / posterior_rate,
    )
    median = gamma_distribution.ppf(
        0.5,
        a=posterior_shape,
        scale=1.0 / posterior_rate,
    )
    upper = gamma_distribution.ppf(
        1.0 - tail_probability,
        a=posterior_shape,
        scale=1.0 / posterior_rate,
    )
    return DensityEstimate(
        animals_per_km2_mean=posterior_shape / posterior_rate,
        animals_per_km2_median=float(median),
        credible_interval_low=float(lower),
        credible_interval_high=float(upper),
        credible_level=credible_level,
        effective_detection_area_km2=area_km2,
        posterior_shape=posterior_shape,
        posterior_rate=posterior_rate,
    )
