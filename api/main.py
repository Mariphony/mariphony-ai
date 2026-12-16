"""HTTP inference API for trained Mariphony acoustic foundation models."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from mariphony_spec.ontology.loader import is_valid_code
from mariphony_spec.schemas.recording import AcousticAnnotation, AnnotatorType
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mariphony_ai.models.foundation import FoundationModel

_MAX_SPECTROGRAM_CELLS = 1_048_576


class APIHealth(BaseModel):
    """Service readiness state."""

    status: str
    inference_ready: bool


class InferenceRequest(BaseModel):
    """A spectrogram and its class-code mapping for one model inference."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    spectrogram: list[list[float]] = Field(min_length=1)
    start_time_s: float = Field(ge=0.0)
    duration_s: float = Field(gt=0.0)
    min_frequency_hz: float = Field(ge=0.0)
    max_frequency_hz: float = Field(gt=0.0)
    taxon_codes: list[str] = Field(min_length=2, max_length=512)
    sound_type: str = Field(default="acoustic_event", min_length=1, max_length=128)
    behavioral_context: str = Field(default="unknown", min_length=1, max_length=256)
    max_annotations: int = Field(default=3, ge=1, le=10)

    @field_validator("taxon_codes")
    @classmethod
    def _validate_taxon_codes(cls, codes: list[str]) -> list[str]:
        if len(set(codes)) != len(codes):
            raise ValueError("taxon_codes must not contain duplicates")
        for code in codes:
            if not is_valid_code(code):
                raise ValueError(f"unregistered ontology code: {code}")
        return codes

    @model_validator(mode="after")
    def _validate_ranges_and_matrix(self) -> InferenceRequest:
        if self.max_frequency_hz <= self.min_frequency_hz:
            raise ValueError("max_frequency_hz must exceed min_frequency_hz")
        time_count = len(self.spectrogram[0])
        if time_count < 1 or any(len(row) != time_count for row in self.spectrogram):
            raise ValueError("spectrogram rows must have equal, nonzero time length")
        if len(self.spectrogram) * time_count > _MAX_SPECTROGRAM_CELLS:
            raise ValueError("spectrogram exceeds the API input size limit")
        return self


class InferenceResponse(BaseModel):
    """Top predicted annotations, normalized embedding, and learned score."""

    annotations: list[AcousticAnnotation]
    embedding: list[float]
    biodiversity_score: float = Field(ge=0.0, le=1.0)


def create_app(model: FoundationModel | None = None) -> FastAPI:
    """Create the inference API, loading configured weights when available.

    If no model is passed, ``MARIPHONY_AI_CHECKPOINT`` may name a checkpoint
    produced by :meth:`FoundationModel.save_checkpoint`. Without either, the
    API starts normally and reports inference as unavailable.
    """
    checkpoint_path = os.environ.get("MARIPHONY_AI_CHECKPOINT")
    if model is None and checkpoint_path:
        model = FoundationModel.load_checkpoint(Path(checkpoint_path), map_location="cpu")
    if model is not None:
        model.eval()
    inference_model = model

    application = FastAPI(
        title="Mariphony AI API",
        description="Physics-informed underwater acoustic inference.",
        version="0.1.0",
    )
    cors_raw = os.environ.get(
        "MARIPHONY_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )
    cors_origins = [origin.strip() for origin in cors_raw.split(",") if origin.strip()]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=APIHealth, tags=["service"])
    def health() -> APIHealth:
        """Report process and model readiness."""
        return APIHealth(
            status="ok",
            inference_ready=inference_model is not None,
        )

    @application.post(
        "/v1/inference/annotations",
        response_model=InferenceResponse,
        tags=["inference"],
    )
    def infer_annotations(payload: InferenceRequest) -> InferenceResponse:
        """Classify a spectrogram and return ontology-validated annotations."""
        if inference_model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "inference model is not configured; provide a trained MARIPHONY_AI_CHECKPOINT"
                ),
            )
        if len(payload.taxon_codes) != inference_model.num_taxa:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"taxon_codes has {len(payload.taxon_codes)} entries but the "
                    f"model expects {inference_model.num_taxa}"
                ),
            )

        values = torch.tensor(payload.spectrogram, dtype=torch.float32).unsqueeze(0)
        with torch.inference_mode():
            output = inference_model(values, mask_ratio=0.0)
            probabilities = torch.softmax(output.class_logits, dim=-1)[0]
            annotation_count = min(payload.max_annotations, inference_model.num_taxa)
            confidence, indices = torch.topk(probabilities, k=annotation_count)
        annotations = [
            AcousticAnnotation(
                start_time_s=payload.start_time_s,
                end_time_s=payload.start_time_s + payload.duration_s,
                min_frequency_hz=payload.min_frequency_hz,
                max_frequency_hz=payload.max_frequency_hz,
                taxon_id=payload.taxon_codes[int(class_index)],
                sound_type=payload.sound_type,
                behavioral_context=payload.behavioral_context,
                confidence_score=float(score),
                annotator_type=AnnotatorType.AI_MODEL,
            )
            for class_index, score in zip(
                indices.tolist(),
                confidence.tolist(),
                strict=True,
            )
        ]
        return InferenceResponse(
            annotations=annotations,
            embedding=output.embedding[0].tolist(),
            biodiversity_score=float(output.biodiversity_score[0]),
        )

    return application


app = create_app()
