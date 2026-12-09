"""Shared channel definitions and locked per-reel normalization baselines.

Kept in a leaf module so that the stateless ``batch_packer`` and the stateful
``streaming_packer`` can share constants without circular imports.
"""

from __future__ import annotations

import math

PACKED_CHANNELS: tuple[str, ...] = (
    "headbox_consistency_pct",
    "vacuum_box_kpa",
    "nip_line_pressure_kn_m",
    "sheet_dryness_pct",
    "wire_speed_m_min",
)

# Single-reel locked reference statistics: normalization must never be shared
# across reels, and these baselines are part of the frozen feature contract.
CHANNEL_REFERENCE_STATS: dict[str, tuple[float, float]] = {
    "headbox_consistency_pct": (0.85, 0.18),
    "vacuum_box_kpa": (-28.0, 8.5),
    "nip_line_pressure_kn_m": (65.0, 18.0),
    "sheet_dryness_pct": (42.0, 4.5),
    "wire_speed_m_min": (880.0, 220.0),
}


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid with +/-60 clamp."""
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)
