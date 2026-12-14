"""API tests for trained inference and ontology-backed annotation output."""

from __future__ import annotations

import asyncio

import httpx
from api.main import create_app
from fastapi import FastAPI

from mariphony_ai.models.foundation import FoundationConfig, FoundationModel


def _small_model() -> FoundationModel:
    """Construct a deterministic test-only architecture."""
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


def _payload() -> dict[str, object]:
    """Build an ontology-coded spectrogram request."""
    return {
        "spectrogram": [
            [float((frequency + frame) % 7) for frame in range(24)] for frequency in range(16)
        ],
        "start_time_s": 1.5,
        "duration_s": 0.75,
        "min_frequency_hz": 200.0,
        "max_frequency_hz": 1200.0,
        "taxon_codes": [
            "BIO.MYSTERY.COASTAL.FISH_LIKE",
            "GEO.OCEAN.WAVES",
            "ANT.SHIPPING.AIS",
        ],
        "sound_type": "classified_acoustic_event",
        "behavioral_context": "unresolved",
        "max_annotations": 2,
    }


def _request(
    application: FastAPI,
    method: str,
    path: str,
    *,
    payload: dict[str, object] | None = None,
) -> httpx.Response:
    """Issue a request through ASGI without Starlette's deprecated TestClient."""

    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.request(method, path, json=payload)

    return asyncio.run(send())


def test_inference_returns_spec_annotations_and_learned_embedding() -> None:
    """Configured model inference produces validated AcousticAnnotation records."""
    application = create_app(_small_model())
    health = _request(application, "GET", "/health")
    assert health.json() == {"status": "ok", "inference_ready": True}
    response = _request(
        application,
        "POST",
        "/v1/inference/annotations",
        payload=_payload(),
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert len(result["annotations"]) == 2
    assert len(result["embedding"]) == 8
    assert 0.0 <= result["biodiversity_score"] <= 1.0
    codes = _payload()["taxon_codes"]
    assert isinstance(codes, list)
    for annotation in result["annotations"]:
        assert annotation["annotator_type"] == "ai_model"
        assert annotation["start_time_s"] == 1.5
        assert annotation["end_time_s"] == 2.25
        assert annotation["taxon_id"] in codes


def test_inference_is_explicitly_unavailable_without_a_checkpoint() -> None:
    """An unconfigured deployment never emits random, success-shaped labels."""
    application = create_app()
    assert _request(application, "GET", "/health").json()["inference_ready"] is False
    response = _request(
        application,
        "POST",
        "/v1/inference/annotations",
        payload=_payload(),
    )
    assert response.status_code == 503
    assert "trained" in response.json()["detail"]
