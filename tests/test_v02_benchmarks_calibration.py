"""Tests for v0.2.0 calibration, MC-Dropout OOD, checkpoints, SI-SDR, and benchmarks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch
from api.main import create_app

from mariphony_ai.benchmarks.checkpoint import (
    load_versioned_checkpoint,
    save_versioned_checkpoint,
)
from mariphony_ai.benchmarks.runner import (
    BenchmarkConfig,
    run_benchmark,
    scale_invariant_sdr,
)
from mariphony_ai.cli import main as cli_main
from mariphony_ai.models.calibration import (
    TemperatureScaler,
    expected_calibration_error,
    mc_dropout_predict,
)
from mariphony_ai.models.foundation import FoundationConfig, FoundationModel


def _tiny_model(seed: int = 7) -> FoundationModel:
    torch.manual_seed(seed)
    return FoundationModel(
        FoundationConfig(
            num_taxa=3,
            patch_size_frequency=4,
            patch_size_time=4,
            model_width=16,
            encoder_layers=1,
            attention_heads=4,
            embedding_size=8,
        )
    )


def test_temperature_scaling_reduces_nll_and_ece_on_overconfident_logits() -> None:
    rng = np.random.default_rng(123)
    n = 300
    labels = rng.integers(0, 3, size=n)
    # Overconfident logits (sharp 6x scale with ~25% label noise)
    base_logits = rng.normal(0.0, 1.0, size=(n, 3))
    for i in range(n):
        if rng.random() < 0.75:
            base_logits[i, labels[i]] += 2.2
        else:
            base_logits[i, (labels[i] + 1) % 3] += 2.0
    overconfident_logits = base_logits * 4.5

    raw_probs = TemperatureScaler(1.0).calibrate_logits(overconfident_logits)
    raw_metrics = expected_calibration_error(raw_probs, labels, n_bins=10)

    scaler = TemperatureScaler()
    fitted_t = scaler.fit(overconfident_logits, labels)
    cal_probs = scaler.calibrate_logits(overconfident_logits)
    cal_metrics = expected_calibration_error(cal_probs, labels, n_bins=10)

    assert fitted_t > 1.5
    assert cal_metrics.nll < raw_metrics.nll
    assert cal_metrics.ece < raw_metrics.ece
    # Class predictions must be strictly invariant under positive temperature scaling
    np.testing.assert_array_equal(np.argmax(raw_probs, axis=1), np.argmax(cal_probs, axis=1))


def test_mc_dropout_predict_reports_uncertainty_and_ood_flag() -> None:
    model = _tiny_model(seed=11)
    spec = torch.randn(1, 16, 16)
    pred_high_temp = mc_dropout_predict(
        model,
        spec,
        temperature=10.0,
        n_samples=8,
        ood_entropy_threshold=0.75,
        seed=42,
    )
    assert abs(sum(pred_high_temp.calibrated_probabilities) - 1.0) < 1e-6
    assert 0.0 <= pred_high_temp.predictive_entropy <= 1.0
    assert pred_high_temp.epistemic_uncertainty >= 0.0
    assert pred_high_temp.is_ood_mystery is True
    assert pred_high_temp.mc_samples == 8


@pytest.mark.parametrize("weights_format", ["safetensors", "torch"])
def test_versioned_checkpoint_roundtrip_and_sha256_tamper_detection(
    tmp_path: Path,
    weights_format: str,
) -> None:
    model = _tiny_model(seed=19)
    bundle = save_versioned_checkpoint(
        model,
        tmp_path,
        model_name="reef-mae",
        version="0.2.0",
        weights_format="safetensors" if weights_format == "safetensors" else "torch",
        temperature=1.42,
        datasets=["reefset", "watkins"],
        metrics={"macro_f1": 0.91, "ece_calibrated": 0.04},
    )
    assert bundle.weights_path.is_file()
    assert bundle.card_path.is_file()

    restored, card = load_versioned_checkpoint(bundle.card_path)
    assert card.temperature == pytest.approx(1.42)
    assert card.datasets == ["reefset", "watkins"]
    assert card.metrics["macro_f1"] == pytest.approx(0.91)

    sample = torch.ones(1, 16, 16)
    model.eval()
    with torch.inference_mode():
        orig_logits = model(sample, mask_ratio=0.0).class_logits
        rest_logits = restored(sample, mask_ratio=0.0).class_logits
    torch.testing.assert_close(orig_logits, rest_logits)

    # Corrupting 1 byte must trigger SHA-256 verification failure
    raw_bytes = bytearray(bundle.weights_path.read_bytes())
    raw_bytes[0] ^= 0xFF
    bundle.weights_path.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_versioned_checkpoint(bundle.card_path)


def test_scale_invariant_sdr_identities() -> None:
    t = np.linspace(0.0, 1.0, 512)
    target = np.sin(2.0 * np.pi * 12.0 * t)
    # Scaling by 5x must preserve near-infinite SI-SDR
    sdr_scaled = scale_invariant_sdr(5.0 * target, target)
    assert sdr_scaled > 70.0

    # Adding noise degrades SI-SDR monotonically
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 1.0, size=target.shape)
    sdr_low_noise = scale_invariant_sdr(target + 0.1 * noise, target)
    sdr_high_noise = scale_invariant_sdr(target + 0.8 * noise, target)
    assert sdr_low_noise > sdr_high_noise


def test_offline_benchmark_runner_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = run_benchmark(
        BenchmarkConfig(
            dataset="reefset",
            live=False,
            seed=42,
            n_samples_per_class=6,
            train_epochs=6,
            separator_epochs=5,
        )
    )
    assert report.dataset == "reefset"
    assert report.dataset_doi == "10.1098/rstb.2024.0280"
    assert report.mode == "offline_fixture"
    assert report.input_frontend == "hmd_pcen"
    assert 0.0 <= report.classification.macro_f1 <= 1.0
    assert 0.0 <= report.classification.macro_auroc <= 1.0
    assert report.classification.temperature > 0.0
    assert set(report.separation.si_sdr_db_by_stem.keys()) == {
        "biophony",
        "geophony",
        "anthrophony",
    }
    assert report.meteorology.wind_mae_m_s < 1.0
    assert report.meteorology.rainfall_mae_mm_h < 2.0

    out_file = tmp_path / "bench.json"
    code = cli_main(["benchmark", "--dataset", "shipsear", "--output", str(out_file)])
    assert code == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["dataset"] == "shipsear"
    assert cli_out["dataset_doi"] == "10.1016/j.apacoust.2016.06.008"
    assert out_file.is_file()


def test_api_returns_calibrated_probabilities_and_ood_fields() -> None:
    application = create_app(_tiny_model(seed=5), temperature=1.5, mc_samples=6)
    payload = {
        "spectrogram": [[float((f + t) % 5) for t in range(16)] for f in range(16)],
        "start_time_s": 0.0,
        "duration_s": 1.0,
        "min_frequency_hz": 100.0,
        "max_frequency_hz": 1000.0,
        "taxon_codes": [
            "BIO.MYSTERY.COASTAL.FISH_LIKE",
            "GEO.OCEAN.WAVES",
            "ANT.SHIPPING.AIS",
        ],
        "max_annotations": 2,
    }

    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post("/v1/inference/annotations", json=payload)

    resp = asyncio.run(send())
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["temperature"] == pytest.approx(1.5)
    assert abs(sum(body["calibrated_probabilities"].values()) - 1.0) < 1e-5
    assert 0.0 <= body["predictive_entropy"] <= 1.0
    assert body["epistemic_uncertainty"] >= 0.0
    assert isinstance(body["is_ood_mystery"], bool)
