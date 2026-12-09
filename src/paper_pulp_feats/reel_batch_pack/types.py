"""Frozen public data contracts shared by stateless and streaming packers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ReelInferenceVector:
    """Batch-invariant feature vector and risk score for a single paper reel."""

    reel_id: str
    valid_steps: int
    padded_steps: int
    channel_means: dict[str, float]
    channel_stds: dict[str, float]
    normalized_means: dict[str, float]
    break_risk_logit: float
    break_risk_prob: float
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
