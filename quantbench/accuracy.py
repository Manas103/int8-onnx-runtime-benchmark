"""Accuracy metrics and FP32-vs-INT8 deltas.

Classification accuracy here is deliberately framework-agnostic: it takes raw
logit/probability rows and integer labels as plain Python/NumPy data so the
metric code can be tested without ONNX Runtime or torch present.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class AccuracyReport:
    """Top-1 / top-5 accuracy over an evaluation set."""

    num_samples: int
    top1: float
    top5: float

    def as_row(self) -> dict[str, float | int]:
        return {
            "num_samples": self.num_samples,
            "top1": round(self.top1, 4),
            "top5": round(self.top5, 4),
        }


@dataclass(frozen=True)
class AccuracyDelta:
    """Accuracy of a candidate (e.g. INT8) relative to a reference (FP32)."""

    top1_delta: float
    top5_delta: float
    # Fraction of samples whose argmax label flipped vs the reference run.
    top1_agreement: float


def topk_accuracy(logits: np.ndarray, labels: Sequence[int], k: int) -> float:
    """Top-k accuracy: fraction of rows whose true label is in the top-k.

    ``logits`` is ``(N, C)``; ``labels`` is length ``N`` of class indices.
    """
    logits = np.asarray(logits)
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D (N, C), got shape {logits.shape}")
    n, c = logits.shape
    labels = np.asarray(list(labels), dtype=np.int64)
    if labels.shape[0] != n:
        raise ValueError(
            f"labels length {labels.shape[0]} != number of rows {n}"
        )
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if n == 0:
        return 0.0
    kk = min(k, c)
    # argpartition is O(N*C); we only need the unordered top-kk indices per row.
    topk = np.argpartition(-logits, kth=kk - 1, axis=1)[:, :kk]
    hits = (topk == labels[:, None]).any(axis=1)
    return float(hits.mean())


def accuracy_report(logits: np.ndarray, labels: Sequence[int]) -> AccuracyReport:
    """Build a top-1/top-5 :class:`AccuracyReport`."""
    logits = np.asarray(logits)
    n = int(logits.shape[0]) if logits.ndim == 2 else 0
    return AccuracyReport(
        num_samples=n,
        top1=topk_accuracy(logits, labels, 1),
        top5=topk_accuracy(logits, labels, 5),
    )


def predictions_agree(
    ref_logits: np.ndarray, cand_logits: np.ndarray
) -> float:
    """Fraction of rows where ref and candidate share the same argmax label.

    This is a stricter signal than a top-1 accuracy delta: two runs can post the
    same headline top-1 while disagreeing on *which* samples they get right.
    """
    ref_logits = np.asarray(ref_logits)
    cand_logits = np.asarray(cand_logits)
    if ref_logits.shape != cand_logits.shape:
        raise ValueError(
            f"shape mismatch: {ref_logits.shape} vs {cand_logits.shape}"
        )
    if ref_logits.ndim != 2:
        raise ValueError("logits must be 2-D (N, C)")
    if ref_logits.shape[0] == 0:
        return 1.0
    ref_arg = ref_logits.argmax(axis=1)
    cand_arg = cand_logits.argmax(axis=1)
    return float((ref_arg == cand_arg).mean())


def accuracy_delta(
    reference: AccuracyReport,
    candidate: AccuracyReport,
    ref_logits: np.ndarray | None = None,
    cand_logits: np.ndarray | None = None,
) -> AccuracyDelta:
    """Delta of ``candidate`` minus ``reference``.

    Negative deltas mean the candidate lost accuracy. When both logit matrices
    are supplied we also compute per-sample argmax agreement.
    """
    agreement = float("nan")
    if ref_logits is not None and cand_logits is not None:
        agreement = predictions_agree(ref_logits, cand_logits)
    return AccuracyDelta(
        top1_delta=candidate.top1 - reference.top1,
        top5_delta=candidate.top5 - reference.top5,
        top1_agreement=agreement,
    )
