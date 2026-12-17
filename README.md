# mariphony-ai

<p>
  <img src="https://img.shields.io/badge/release-v0.2.0--dev-0F0F12?style=flat-square&labelColor=09090B&color=38BDF8" alt="v0.2.0-dev" /> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25317151.svg)](https://doi.org/10.5281/zenodo.25317151)
  <img src="https://img.shields.io/badge/service-FastAPI%20%3A8002-0F0F12?style=flat-square&labelColor=09090B&color=A78BFA" alt="FastAPI :8002" />
  <img src="https://img.shields.io/badge/uncertainty-TempScaling%20%2B%20MC--Dropout-0F0F12?style=flat-square&labelColor=09090B&color=F59E0B" alt="Calibrated Uncertainty" />
  <img src="https://img.shields.io/badge/edge-INT8%20ONNX%20%2F%20safetensors-0F0F12?style=flat-square&labelColor=09090B&color=10B981" alt="INT8 ONNX / safetensors" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-0F0F12?style=flat-square&labelColor=09090B&color=A1A1AA" alt="Apache-2.0" />
</p>

**Physics-informed marine bioacoustic SSL foundation model, post-hoc Temperature Scaling + MC-Dropout OOD detection, reproducible `mariphony-vault` benchmark suite (F1 / AUROC / ECE / SI-SDR / MAE), 3-stem source separator, versioned `safetensors` checkpoints, and INT8 ONNX edge exporter.**

![AI Workbench showing Gamma-Poisson posterior, ecoacoustic indices, and 3-stem mixer](docs/assets/ai-workbench.png)

Marine bioacoustic ML models often break under shifting ocean pH/propagation conditions, emit overconfident raw logits on uncataloged mystery sounds, or conflate snapping-shrimp and vessel noise with biodiversity. `mariphony-ai` couples `mariphony-physics` domain-shift augmentation and `mariphony-vault` HMD/PCEN pipelines with a Masked Spectrogram Autoencoder backbone, post-hoc Temperature Scaling + MC-Dropout `is_ood_mystery` flagging, 3-stem separation, versioned SHA-256 `safetensors` checkpoints, and quantized INT8 ONNX export for `mariphony-hw`.

---

## Scientific Figures & Benchmarks

![Reliability diagram showing Temperature Scaling ECE reduction and MC-Dropout OOD entropy](docs/assets/benchmark_calibration_reliability.png)
*Post-hoc Temperature Scaling (`Guo et al., 2017`) reduces Expected Calibration Error (ECE) while preserving accuracy, paired with MC-Dropout normalized entropy for `is_ood_mystery` flagging.*

![3-stem SI-SDR separation benchmark and Wenz/Nystuen meteorology MAE](docs/assets/separation_sisdr_benchmark.png)
*3-stem source separation evaluated via Scale-Invariant SDR (`Le Roux et al., 2019`) alongside Wenz wind-speed and Nystuen rainfall inversion MAE.*

![Wenz ambient wind noise spectra and 3-stem bio/geo/anthro separation overview](docs/assets/wenz_meteorology_inversion.png)
*Calibrated Wenz wind-speed inversion curves (`500 Hz–5 kHz`) alongside broadband energy partitioning across Biophony, Geophony, and Anthrophony stems.*

![Live Sound Vault & AI Workbench Demo](docs/assets/demo-vault-ai.gif)

---

## Quickstart, Benchmark CLI & API

```bash
uv sync --extra dev
uv run pytest -q
uv run uvicorn api.main:app --host 127.0.0.1 --port 8002

# Run reproducible offline benchmark (macro F1, AUROC, ECE, SI-SDR, meteorology MAE)
uv run mariphony-ai benchmark --dataset reefset
uv run mariphony-ai benchmark --dataset all --output benchmark_report.json
```

<details>
<summary><strong>REST API Endpoints &amp; Python Modules (<code>:8002</code>)</strong></summary>

| Endpoint / Module | Purpose |
| :--- | :--- |
| `GET /health` | Service status and `inference_ready` checkpoint availability |
| `POST /v1/inference/annotations` | Returns temperature-calibrated probabilities, `epistemic_uncertainty`, `is_ood_mystery`, and `mariphony-spec` annotations |
| `mariphony_ai.models.calibration` | Post-hoc Temperature Scaling (`TemperatureScaler`), `expected_calibration_error`, and `mc_dropout_predict` |
| `mariphony_ai.benchmarks.runner` | Reproducible F1 / AUROC / ECE / SI-SDR / MAE benchmark suite (`reefset`, `shipsear`, `watkins`) |
| `mariphony_ai.benchmarks.checkpoint` | Versioned `safetensors`/PyTorch checkpoint save/load with SHA-256 verification and JSON model cards |
| `mariphony_ai.analytics.density` | Conjugate Gamma–Poisson passive acoustic animal density estimator |
| `mariphony_ai.analytics.met_cryo` | Wenz wind-speed and Nystuen rainfall-rate acoustic inversion |
| `mariphony_ai.export.edge_onnx` | Exports quantized INT8 ONNX graphs verified against PyTorch inference |

</details>

---

## Scientific References & Citation

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata (CFF 1.2.0).

| Implemented Module / Algorithm | Reference |
| :--- | :--- |
| Per-Channel Energy Normalization (`PCEN`) front-end | Lostanlen, V., Salamon, J., Cartwright, M., McFee, B., Farnsworth, A., Kelling, S., & Bello, J. P. (2019). Per-Channel Energy Normalization: Why and How. *IEEE Signal Processing Letters*, 26(1), 39–43. https://doi.org/10.1109/LSP.2018.2878620 |
| Scale-Invariant SDR (`scale_invariant_sdr`) | Le Roux, J., Wisdom, S., Erdogan, H., & Hershey, J. R. (2019). SDR – Half-baked or Well Done? *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 626–630. https://doi.org/10.1109/ICASSP.2019.8683855 |
| Post-hoc Temperature Scaling & ECE (`models/calibration.py`) | Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML)*, PMLR 70, 1321–1330. https://doi.org/10.48550/arXiv.1706.04599 |
| Passive acoustic animal density estimation (`analytics/density.py`) | Marques, T. A., Thomas, L., Martin, S. W., Mellinger, D. K., Ward, J. A., Moretti, D. J., Harris, D., & Tyack, P. L. (2013). Estimating animal population density using passive acoustics. *Biological Reviews*, 88(2), 287–309. https://doi.org/10.1111/brv.12001 |
| ReefSet coral reef bioacoustics benchmark (`reefset`) | Williams, B., Lamont, T. A. C., Chapuis, L., Harding, H. R., May, E. B., Prasetya, M. E., Seraphim, M. J., Jompa, J., Smith, D. J., Janetski, N., Radford, A. N., & Simpson, S. D. (2025). ReefSet: A curated dataset for coral reef bioacoustics. *Philosophical Transactions of the Royal Society B*, 380, 20240280. https://doi.org/10.1098/rstb.2024.0280 |
| ShipsEar vessel noise benchmark (`shipsear`) | Santos-Domínguez, D., Torres-Guijarro, S., Cardenal-López, A., & Pena-Gimenez, A. (2016). ShipsEar: An underwater vessel noise database. *Applied Acoustics*, 113, 64–69. https://doi.org/10.1016/j.apacoust.2016.06.008 |
| Ambient ocean noise spectra & wind inversion (`wenz_wind_noise_level_db`) | Wenz, G. M. (1962). Acoustic Ambient Noise in the Ocean: Spectra and Sources. *The Journal of the Acoustical Society of America*, 34(12), 1936–1956. https://doi.org/10.1121/1.1909155 |
| Underwater rainfall acoustics (`rainfall_rate_from_nystuen_db`) | Nystuen, J. A. (1986). Rainfall measurements using underwater ambient noise. *The Journal of the Acoustical Society of America*, 79(4), 972–982. https://doi.org/10.1121/1.393695 |
| Global biological sound library & multi-taxa ontology | Parsons, M. J. G., et al. (2022). Sounding the Call for a Global Library of Underwater Biological Sounds. *Frontiers in Ecology and Evolution*, 10, 810156. https://doi.org/10.3389/fevo.2022.810156 |
| Physics-informed seawater absorption & pH domain-shift augmentation | Francois, R. E., & Garrison, G. R. (1982). *JASA*, 72(3), 896–907 (https://doi.org/10.1121/1.388170) & 72(6), 1879–1890 (https://doi.org/10.1121/1.388673); Hester, K. C., et al. (2008). *Geophysical Research Letters*, 35(19), L19601 (https://doi.org/10.1029/2008GL034913). |

---

**Mariphony Ecosystem:** [`mariphony-spec`](https://github.com/Mariphony/mariphony-spec) · [`mariphony-physics`](https://github.com/Mariphony/mariphony-physics) · [`mariphony-vault`](https://github.com/Mariphony/mariphony-vault) · [**`mariphony-ai`**](https://github.com/Mariphony/mariphony-ai) · [`mariphony-twin`](https://github.com/Mariphony/mariphony-twin) · [`mariphony-policy`](https://github.com/Mariphony/mariphony-policy) · [`mariphony-hw`](https://github.com/Mariphony/mariphony-hw) · [`mariphony-studio`](https://github.com/Mariphony/mariphony-studio) · [Apache-2.0](LICENSE)
