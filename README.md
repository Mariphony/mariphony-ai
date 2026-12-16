# mariphony-ai

<p>
  <img src="https://img.shields.io/badge/release-v0.1.1-0F0F12?style=flat-square&labelColor=09090B&color=38BDF8" alt="v0.1.1" />
  <img src="https://img.shields.io/badge/service-FastAPI%20%3A8002-0F0F12?style=flat-square&labelColor=09090B&color=A78BFA" alt="FastAPI :8002" />
  <img src="https://img.shields.io/badge/edge-INT8%20ONNX-0F0F12?style=flat-square&labelColor=09090B&color=10B981" alt="INT8 ONNX" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-0F0F12?style=flat-square&labelColor=09090B&color=A1A1AA" alt="Apache-2.0" />
</p>

**Physics-informed marine bioacoustic SSL foundation model, 3-stem source separator, Gamma–Poisson density estimator, Wenz/Nystuen acoustic meteorology, and INT8 ONNX edge exporter.**

![AI Workbench showing Gamma-Poisson posterior, ecoacoustic indices, and 3-stem mixer](docs/assets/ai-workbench.png)

Marine bioacoustic ML models often break under shifting ocean pH/propagation conditions or conflate snapping-shrimp and vessel noise with biodiversity. `mariphony-ai` couples `mariphony-physics` domain-shift augmentation with Per-Channel Energy Normalization (PCEN), a Masked Spectrogram Autoencoder backbone, 3-stem separation, Bayesian density inference, and quantized INT8 ONNX export for `mariphony-hw`.

---

## Scientific Figures & Live Demo

![Wenz ambient wind noise spectra and 3-stem bio/geo/anthro separation overview](docs/assets/wenz_meteorology_inversion.png)
*Calibrated Wenz wind-speed inversion curves (`500 Hz–5 kHz`) alongside broadband energy partitioning across Biophony, Geophony, and Anthrophony stems.*

![Live Sound Vault & AI Workbench Demo](docs/assets/demo-vault-ai.gif)

---

## Quickstart & API

```bash
uv sync --extra dev
uv run pytest -q
uv run uvicorn api.main:app --host 127.0.0.1 --port 8002
```

<details>
<summary><strong>REST API Endpoints &amp; Python Modules (<code>:8002</code>)</strong></summary>

| Endpoint / Module | Purpose |
| :--- | :--- |
| `GET /health` | Service status and `inference_ready` checkpoint availability |
| `POST /v1/inference/annotations` | Scores spectrogram frames and returns `mariphony-spec` annotations |
| `mariphony_ai.analytics.density` | Conjugate Gamma–Poisson passive acoustic animal density estimator |
| `mariphony_ai.analytics.met_cryo` | Wenz wind-speed and Nystuen rainfall-rate acoustic inversion |
| `mariphony_ai.export.edge_onnx` | Exports quantized INT8 ONNX graphs verified against PyTorch inference |

</details>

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

**Mariphony Ecosystem:** [`mariphony-spec`](https://github.com/Mariphony/mariphony-spec) · [`mariphony-physics`](https://github.com/Mariphony/mariphony-physics) · [`mariphony-vault`](https://github.com/Mariphony/mariphony-vault) · [**`mariphony-ai`**](https://github.com/Mariphony/mariphony-ai) · [`mariphony-twin`](https://github.com/Mariphony/mariphony-twin) · [`mariphony-policy`](https://github.com/Mariphony/mariphony-policy) · [`mariphony-hw`](https://github.com/Mariphony/mariphony-hw) · [`mariphony-studio`](https://github.com/Mariphony/mariphony-studio) · [Apache-2.0](LICENSE)
