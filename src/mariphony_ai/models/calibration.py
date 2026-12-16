"""Post-hoc temperature scaling, ECE reliability metrics, and MC-Dropout OOD detection.

Implements post-hoc confidence calibration via single-parameter Temperature Scaling
(Guo et al., 2017) and Monte Carlo Dropout epistemic uncertainty estimation for
identifying out-of-distribution (``is_ood_mystery``) marine acoustic events.

References
----------
Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern
Neural Networks. *Proceedings of the 34th International Conference on Machine Learning
(ICML)*, PMLR 70, 1321-1330. https://doi.org/10.48550/arXiv.1706.04599
"""

from __future__ import annotations

import math

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import minimize_scalar
from torch import Tensor, nn

from mariphony_ai.models.foundation import FoundationModel

_EPS = 1e-12


class CalibrationMetrics(BaseModel):
    """Reliability and proper-scoring metrics for probabilistic classifiers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ece: float = Field(ge=0.0, le=1.0)
    mce: float = Field(ge=0.0, le=1.0)
    nll: float = Field(ge=0.0)
    brier_score: float = Field(ge=0.0)
    bin_edges: list[float]
    bin_confidences: list[float]
    bin_accuracies: list[float]
    bin_counts: list[int]


class UncertaintyPrediction(BaseModel):
    """Calibrated predictive probabilities, epistemic uncertainty, and OOD flag."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    calibrated_probabilities: list[float]
    temperature: float = Field(gt=0.0)
    predictive_entropy: float = Field(ge=0.0, le=1.0)
    epistemic_uncertainty: float = Field(ge=0.0)
    is_ood_mystery: bool
    embedding: list[float]
    biodiversity_score: float = Field(ge=0.0, le=1.0)
    mc_samples: int = Field(ge=1)


def _softmax_numpy(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return np.asarray(exp_vals / np.sum(exp_vals, axis=-1, keepdims=True), dtype=np.float64)


def expected_calibration_error(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int = 15,
) -> CalibrationMetrics:
    """Compute Expected Calibration Error (ECE), MCE, NLL, and Brier score.

    Parameters
    ----------
    probabilities : numpy.ndarray
        Predicted class probabilities of shape ``(n_samples, n_classes)``.
    labels : numpy.ndarray
        Integer ground-truth class indices of shape ``(n_samples,)``.
    n_bins : int, default=15
        Number of equal-width confidence bins in ``[0, 1]``.

    Returns
    -------
    CalibrationMetrics
        Summary calibration metrics and per-bin reliability curve values.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[0] < 1 or probs.shape[1] < 2:
        raise ValueError("probabilities must have shape (n_samples >= 1, n_classes >= 2)")
    if y.ndim != 1 or y.shape[0] != probs.shape[0]:
        raise ValueError("labels must be 1-D with length matching probabilities")
    if np.any(y < 0) or np.any(y >= probs.shape[1]):
        raise ValueError("labels contain out-of-range class indices")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")

    n_samples, n_classes = probs.shape
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_conf: list[float] = []
    bin_acc: list[float] = []
    bin_cnt: list[int] = []

    for idx in range(n_bins):
        lo = edges[idx]
        hi = edges[idx + 1]
        in_bin = (
            (confidences >= lo) & (confidences <= hi)
            if idx == 0
            else (confidences > lo) & (confidences <= hi)
        )
        count = int(np.sum(in_bin))
        bin_cnt.append(count)
        if count > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(accuracies[in_bin]))
            gap = abs(avg_acc - avg_conf)
            ece += (count / n_samples) * gap
            mce = max(mce, gap)
            bin_conf.append(avg_conf)
            bin_acc.append(avg_acc)
        else:
            bin_conf.append(float(0.5 * (lo + hi)))
            bin_acc.append(0.0)

    true_probs = np.clip(probs[np.arange(n_samples), y], _EPS, 1.0)
    nll = float(-np.mean(np.log(true_probs)))

    one_hot = np.eye(n_classes, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    return CalibrationMetrics(
        ece=float(min(max(ece, 0.0), 1.0)),
        mce=float(min(max(mce, 0.0), 1.0)),
        nll=max(nll, 0.0),
        brier_score=max(brier, 0.0),
        bin_edges=[float(e) for e in edges.tolist()],
        bin_confidences=bin_conf,
        bin_accuracies=bin_acc,
        bin_counts=bin_cnt,
    )


class TemperatureScaler:
    """Post-hoc single-parameter temperature scaling calibrator (Guo et al., 2017).

    Divides raw logits ``z`` by a positive scalar ``T`` fitted on a held-out
    validation split by minimizing Negative Log-Likelihood (NLL). Accuracy and
    class rankings are strictly invariant under ``T > 0``.
    """

    def __init__(self, temperature: float = 1.0) -> None:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be a finite positive float")
        self.temperature: float = float(temperature)

    def fit(
        self,
        logits: np.ndarray | Tensor,
        labels: np.ndarray | Tensor,
        *,
        bounds: tuple[float, float] = (0.05, 25.0),
    ) -> float:
        """Fit optimal temperature ``T`` by minimizing validation NLL."""
        z = (
            logits.detach().cpu().numpy().astype(np.float64)
            if isinstance(logits, Tensor)
            else np.asarray(logits, dtype=np.float64)
        )
        y = (
            labels.detach().cpu().numpy().astype(np.int64)
            if isinstance(labels, Tensor)
            else np.asarray(labels, dtype=np.int64)
        )
        if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 2:
            raise ValueError("logits must have shape (n_samples >= 2, n_classes >= 2)")
        if y.ndim != 1 or y.shape[0] != z.shape[0]:
            raise ValueError("labels must be 1-D with length matching logits")

        def _nll_for_log_t(log_t: float) -> float:
            temp = math.exp(log_t)
            probs = _softmax_numpy(z / temp)
            picked = np.clip(probs[np.arange(z.shape[0]), y], _EPS, 1.0)
            return float(-np.mean(np.log(picked)))

        res = minimize_scalar(
            _nll_for_log_t,
            bounds=(math.log(bounds[0]), math.log(bounds[1])),
            method="bounded",
        )
        self.temperature = float(math.exp(float(res.x)))
        return self.temperature

    def calibrate_logits(self, logits: np.ndarray) -> np.ndarray:
        """Apply temperature scaling and return calibrated class probabilities."""
        z = np.asarray(logits, dtype=np.float64)
        return _softmax_numpy(z / self.temperature)

    def calibrate_tensor(self, logits: Tensor) -> Tensor:
        """Apply temperature scaling to a PyTorch logit tensor."""
        return torch.softmax(logits / self.temperature, dim=-1)


def _enable_dropout_only(module: nn.Module) -> list[tuple[nn.Dropout, bool]]:
    """Enable only ``nn.Dropout`` layers for MC-Dropout while preserving prior state."""
    prior: list[tuple[nn.Dropout, bool]] = []
    for child in module.modules():
        if isinstance(child, nn.Dropout):
            prior.append((child, child.training))
            child.train(True)
    return prior


def _restore_dropout(prior: list[tuple[nn.Dropout, bool]]) -> None:
    """Restore original training flags on all ``nn.Dropout`` layers."""
    for layer, was_training in prior:
        layer.train(was_training)


def mc_dropout_predict(
    model: FoundationModel,
    spectrogram: Tensor,
    *,
    temperature: float = 1.0,
    n_samples: int = 8,
    ood_entropy_threshold: float = 0.78,
    ood_uncertainty_threshold: float = 0.08,
    seed: int | None = None,
) -> UncertaintyPrediction:
    """Run MC-Dropout + Temperature Scaling for calibrated inference and OOD flagging.

    Parameters
    ----------
    model : FoundationModel
        Trained foundation model whose ``nn.Dropout`` blocks provide stochastic passes.
    spectrogram : torch.Tensor
        Single spectrogram tensor shaped ``(1, F, T)`` or ``(F, T)``.
    temperature : float, default=1.0
        Post-hoc temperature scaling factor ``T > 0``.
    n_samples : int, default=8
        Number of stochastic MC-Dropout forward passes.
    ood_entropy_threshold : float, default=0.78
        Normalized predictive entropy threshold in ``[0, 1]`` for ``is_ood_mystery``.
    ood_uncertainty_threshold : float, default=0.08
        Mutual-information epistemic uncertainty threshold (nats) for ``is_ood_mystery``.
    seed : int | None, default=None
        Optional RNG seed for reproducible stochastic dropout passes.

    Returns
    -------
    UncertaintyPrediction
        Calibrated mean probabilities, normalized entropy, mutual-information epistemic
        uncertainty, and ``is_ood_mystery`` flag.
    """
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be a finite positive float")
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if spectrogram.ndim == 2:
        batch_input = spectrogram.unsqueeze(0)
    elif spectrogram.ndim == 3 and spectrogram.shape[0] == 1:
        batch_input = spectrogram
    else:
        raise ValueError("spectrogram must have shape (F, T) or (1, F, T)")

    was_training = model.training
    model.eval()
    prior_dropout = _enable_dropout_only(model) if n_samples > 1 else []
    prob_samples: list[np.ndarray] = []
    embeddings: list[np.ndarray] = []
    bio_scores: list[float] = []

    try:
        with torch.inference_mode():
            if seed is not None:
                cpu_state = torch.random.get_rng_state()
                torch.manual_seed(seed)
            else:
                cpu_state = None
            try:
                for _ in range(n_samples):
                    out = model(batch_input, mask_ratio=0.0)
                    probs = torch.softmax(out.class_logits / temperature, dim=-1)[0]
                    prob_samples.append(probs.detach().cpu().numpy().astype(np.float64))
                    embeddings.append(out.embedding[0].detach().cpu().numpy().astype(np.float64))
                    bio_scores.append(float(out.biodiversity_score[0].detach().cpu().item()))
            finally:
                if cpu_state is not None:
                    torch.random.set_rng_state(cpu_state)
    finally:
        _restore_dropout(prior_dropout)
        model.train(was_training)

    stacked = np.stack(prob_samples, axis=0)  # (S, C)
    mean_probs = np.mean(stacked, axis=0)
    mean_probs = np.clip(mean_probs, _EPS, 1.0)
    mean_probs = mean_probs / float(np.sum(mean_probs))

    # Predictive entropy H[y | x] (nats) and normalized entropy in [0, 1]
    h_pred = float(-np.sum(mean_probs * np.log(mean_probs)))
    max_entropy = math.log(float(mean_probs.size))
    norm_entropy = float(min(max(h_pred / max_entropy, 0.0), 1.0))

    # Expected conditional entropy E_w[H[y | x, w]] and mutual information (epistemic)
    clipped_samples = np.clip(stacked, _EPS, 1.0)
    sample_entropies = -np.sum(clipped_samples * np.log(clipped_samples), axis=1)
    epistemic = float(max(h_pred - float(np.mean(sample_entropies)), 0.0))

    is_ood = bool(norm_entropy >= ood_entropy_threshold or epistemic >= ood_uncertainty_threshold)

    mean_emb = np.mean(np.stack(embeddings, axis=0), axis=0)
    emb_norm = float(np.linalg.norm(mean_emb))
    if emb_norm > 0.0:
        mean_emb = mean_emb / emb_norm

    return UncertaintyPrediction(
        calibrated_probabilities=[float(p) for p in mean_probs.tolist()],
        temperature=float(temperature),
        predictive_entropy=norm_entropy,
        epistemic_uncertainty=epistemic,
        is_ood_mystery=is_ood,
        embedding=[float(v) for v in mean_emb.tolist()],
        biodiversity_score=float(min(max(float(np.mean(bio_scores)), 0.0), 1.0)),
        mc_samples=n_samples,
    )
