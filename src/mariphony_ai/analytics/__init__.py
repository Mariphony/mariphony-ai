"""Classical and learned ocean acoustic analytics."""

from mariphony_ai.analytics.density import (
    DensityEstimate,
    effective_detection_area_km2,
    estimate_call_density,
)
from mariphony_ai.analytics.indices import (
    AcousticBiasReport,
    EcoacousticIndices,
    detect_snapping_shrimp_boat_bias,
    ecoacoustic_indices,
    neural_biodiversity_embedding_score,
)
from mariphony_ai.analytics.met_cryo import (
    MeteorologyEstimate,
    NystuenRainCalibration,
    estimate_surface_meteorology,
    fit_nystuen_rain_calibration,
    rainfall_rate_from_nystuen_db,
    wenz_wind_noise_level_db,
    wind_speed_from_wenz_db,
)

__all__ = [
    "AcousticBiasReport",
    "DensityEstimate",
    "EcoacousticIndices",
    "MeteorologyEstimate",
    "NystuenRainCalibration",
    "detect_snapping_shrimp_boat_bias",
    "ecoacoustic_indices",
    "effective_detection_area_km2",
    "estimate_call_density",
    "estimate_surface_meteorology",
    "fit_nystuen_rain_calibration",
    "neural_biodiversity_embedding_score",
    "rainfall_rate_from_nystuen_db",
    "wenz_wind_noise_level_db",
    "wind_speed_from_wenz_db",
]
