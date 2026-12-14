# mariphony-ai

Physics-informed machine-learning tools for underwater acoustic recordings.
The package builds on the sibling `mariphony-spec`, `mariphony-physics`, and
`mariphony-vault` projects.

## Development

Install the package and development checks with Python 3.11:

```powershell
uv sync --extra dev
uv run pytest
uv run mypy
uv run ruff check .
```

Run the inference API with `uv run uvicorn api.main:app --reload`. OpenAPI
documentation is available at `/docs`. Set `MARIPHONY_AI_CHECKPOINT` to a
checkpoint created by `FoundationModel.save_checkpoint()` to enable inference;
without a trained checkpoint the API remains available but returns HTTP 503
for inference requests.

`met_cryo` requires deployment-specific rainfall calibration coefficients.
This is intentional: the Nystuen sound-level/rain-rate regression depends on
frequency band, site, sensor, and rainfall class, so an uncalibrated universal
rainfall rate is not reported.