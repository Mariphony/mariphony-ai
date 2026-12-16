# mariphony-ai

**Physics-informed marine bioacoustic self-supervised foundation model, 3-stem source separator, Bayesian density estimator, acoustic meteorology inverter, and INT8 ONNX edge exporter.**

Marine bioacoustic ML models often overfit to local hydrophone coloration, break under shifting ocean pH/propagation conditions, or conflate snapping-shrimp and vessel noise with biodiversity indices. `mariphony-ai` couples `mariphony-physics` propagation and pH domain-shift augmentation with Per-Channel Energy Normalization (PCEN), a Masked Spectrogram Autoencoder backbone, 3-stem (`biophony / geophony / anthrophony`) separation, Gamma–Poisson population density inference, Wenz/Nystuen weather inversion, and INT8 quantized ONNX export for edge deployment on `mariphony-hw`.

---

## Visual Overview

### Live AI Workbench
![AI Workbench showing Gamma-Poisson posterior, ecoacoustic indices with bias flags, and 3-stem source mixer](docs/assets/ai-workbench.png)
*Live `mariphony-studio` AI Workbench connected to `mariphony-ai :8002`: Gamma–Poisson density posterior with 95% credible interval, ecoacoustic index bias screening (snapping shrimp / vessel contamination), acoustic meteorology, and 3-stem playback mixer.*

### Acoustic Meteorology & 3-Stem Energy Partition
![Wenz ambient wind noise spectra and 3-stem bio/geo/anthro separation overview](docs/assets/wenz_meteorology_inversion.png)
*Calibrated Wenz wind-speed inversion curves (`500 Hz–5 kHz`) alongside broadband energy partitioning across Biophony, Geophony, and Anthrophony stems.*

---

## Architecture

```mermaid
flowchart LR
    PHY["mariphony-physics<br/>Propagation & pH Shift"] --> AUG["augment/physics_augment.py<br/>PCEN + Acoustic Augmentation"]
    AUG --> SSL["models/foundation.py<br/>Masked Spectrogram Autoencoder"]
    SSL --> SEP["models/separator.py<br/>3-Stem Bio / Geo / Anthro"]
    SSL --> ONNX["export/edge_onnx.py<br/>Dynamic INT8 ONNX Export"]
    SEP --> ANA["analytics/<br/>Ecoacoustic Indices · Density · Wenz/Nystuen"]
    SSL & ANA --> API["FastAPI :8002<br/>/health · /v1/inference/annotations"]
```

---

## Quickstart & API

```bash
uv sync --extra dev
uv run pytest -q

# Start AI inference service on port 8002
uv run uvicorn api.main:app --host 127.0.0.1 --port 8002
```

| Endpoint / Module | Purpose |
| :--- | :--- |
| `GET /health` | Reports service status and `inference_ready` checkpoint availability |
| `POST /v1/inference/annotations` | Scores spectrogram frames and returns `mariphony-spec` acoustic annotations |
| `mariphony_ai.analytics.density` | Conjugate Gamma–Poisson passive acoustic animal density estimator |
| `mariphony_ai.analytics.met_cryo` | Wenz wind-speed and Nystuen rainfall-rate acoustic inversion |
| `mariphony_ai.export.edge_onnx` | Exports quantized INT8 ONNX graphs matching PyTorch inference for `mariphony-hw` |

---

## Scientific References

| Implemented Module / Algorithm | Reference |
| :--- | :--- |
| Per-Channel Energy Normalization (`PCEN`) front-end | Lostanlen, V., Salamon, J., Cartwright, M., McFee, B., Farnsworth, A., Kelling, S., & Bello, J. P. (2019). Per-Channel Energy Normalization: Why and How. *IEEE Signal Processing Letters*, 26(1), 39–43. https://doi.org/10.1109/LSP.2018.2878620 |
| Passive acoustic animal density estimation (`analytics/density.py`) | Marques, T. A., Thomas, L., Martin, S. W., Mellinger, D. K., Ward, J. A., Moretti, D. J., Harris, D., & Tyack, P. L. (2013). Estimating animal population density using passive acoustics. *Biological Reviews*, 88(2), 287–309. https://doi.org/10.1111/brv.12001 |
| Ambient ocean noise spectra & wind inversion (`wenz_wind_noise_level_db`) | Wenz, G. M. (1962). Acoustic Ambient Noise in the Ocean: Spectra and Sources. *The Journal of the Acoustical Society of America*, 34(12), 1936–1956. https://doi.org/10.1121/1.1909155 |
| Underwater rainfall acoustics (`rainfall_rate_from_nystuen_db`) | Nystuen, J. A. (1986). Rainfall measurements using underwater ambient noise. *The Journal of the Acoustical Society of America*, 79(4), 972–982. https://doi.org/10.1121/1.393695 |
| Global biological sound library & multi-taxa ontology | Parsons, M. J. G., et al. (2022). Sounding the Call for a Global Library of Underwater Biological Sounds. *Frontiers in Ecology and Evolution*, 10, 810156. https://doi.org/10.3389/fevo.2022.810156 |
| Physics-informed seawater absorption & pH domain-shift augmentation | Francois, R. E., & Garrison, G. R. (1982). *JASA*, 72(3), 896–907 (https://doi.org/10.1121/1.388170) & 72(6), 1879–1890 (https://doi.org/10.1121/1.388673); Hester, K. C., et al. (2008). *Geophysical Research Letters*, 35(19), L19601 (https://doi.org/10.1029/2008GL034913). |

---

## Mariphony Ecosystem

Part of the 8-repository [**Mariphony**](https://github.com/Mariphony) ecosystem:
[`mariphony-spec`](https://github.com/Mariphony/mariphony-spec) ·
[`mariphony-physics`](https://github.com/Mariphony/mariphony-physics) ·
[`mariphony-vault`](https://github.com/Mariphony/mariphony-vault) ·
[**`mariphony-ai`**](https://github.com/Mariphony/mariphony-ai) ·
[`mariphony-twin`](https://github.com/Mariphony/mariphony-twin) ·
[`mariphony-policy`](https://github.com/Mariphony/mariphony-policy) ·
[`mariphony-hw`](https://github.com/Mariphony/mariphony-hw) ·
[`mariphony-studio`](https://github.com/Mariphony/mariphony-studio)

## License

Licensed under the [Apache License 2.0](LICENSE).
