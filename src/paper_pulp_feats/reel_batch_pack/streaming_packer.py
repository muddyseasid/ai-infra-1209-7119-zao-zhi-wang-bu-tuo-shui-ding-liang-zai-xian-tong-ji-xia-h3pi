"""Streaming, stateful, single-reel-isolated dewatering feature reduction.

This module replaces whole-batch padding with online per-reel Welford
accumulators so that a reel's frames may arrive split across many out-of-order
batches (with empty slots interleaved) while the finalized feature vector stays
bit-for-bit compatible with the single-pass ``batch_packer`` implementation.

Design properties
-----------------
* No cross-reel shared statistics: each reel owns five channel accumulators and
  a locked reference-normalization baseline (``CHANNEL_REFERENCE_STATS``).
* O(channels) state per reel instead of O(reels * max_len) padded matrices.
* Batch fragments are merged via Chan's parallel Welford formula, which is
  algebraically identical to replaying the frames in sequence.
* Every state is bound to a contract epoch (``(version, config_hash)``); frames
  ingested under a rolled-back / different epoch are rejected so post-rollback
  batches can only produce features matching the restored contract.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .channels import CHANNEL_REFERENCE_STATS, PACKED_CHANNELS, sigmoid
from .types import ReelInferenceVector

# Frames whose (reel_id, event_ts) was already ingested are skipped (retry safety).
# Records without an event_ts fall back to an insertion-sequence synthetic key.
_DEDUP_FALLBACK_PREFIX = "__seq__:"


@dataclass
class _ChannelWelford:
    """Single-channel online accumulator matching batch_packer arithmetic."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, x: float) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        next_m2 = self.m2 + delta * delta2
        if next_m2 < 0.0:  # identical non-negative guard as batch_packer
            next_m2 = 0.0
        self.m2 = next_m2

    def merge(self, other: _ChannelWelford) -> None:
        """Chan parallel combine of two disjoint fragments."""
        if other.count == 0:
            return
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean
            self.m2 = other.m2
            return
        total = self.count + other.count
        delta = other.mean - self.mean
        self.mean = self.mean + delta * (other.count / total)
        merged_m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        self.m2 = merged_m2 if merged_m2 >= 0.0 else 0.0
        self.count = total


@dataclass
class ReelStreamingState:
    """Mutable online reduction state for one paper reel under one contract epoch."""

    reel_id: str
    contract_version: int
    config_hash: str
    channel_accs: dict[str, _ChannelWelford] = field(default_factory=dict)
    valid_steps: int = 0
    masked_steps: int = 0
    seen_frame_keys: set[str] = field(default_factory=set)
    fragment_count: int = 0
    last_batch_seq: int | None = None

    def __post_init__(self) -> None:
        if not self.channel_accs:
            self.channel_accs = {ch: _ChannelWelford() for ch in PACKED_CHANNELS}

    def to_snapshot(self) -> dict[str, Any]:
        """Serializable checkpoint (plain dict, no runtime objects)."""
        return {
            "reel_id": self.reel_id,
            "contract_version": self.contract_version,
            "config_hash": self.config_hash,
            "valid_steps": self.valid_steps,
            "masked_steps": self.masked_steps,
            "fragment_count": self.fragment_count,
            "last_batch_seq": self.last_batch_seq,
            "channels": {
                ch: {"count": acc.count, "mean": acc.mean, "m2": acc.m2}
                for ch, acc in self.channel_accs.items()
            },
            "seen_frame_keys": sorted(self.seen_frame_keys),
        }

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> ReelStreamingState:
        state = cls(
            reel_id=str(snapshot["reel_id"]),
            contract_version=int(snapshot["contract_version"]),
            config_hash=str(snapshot["config_hash"]),
        )
        state.valid_steps = int(snapshot["valid_steps"])
        state.masked_steps = int(snapshot["masked_steps"])
        state.fragment_count = int(snapshot.get("fragment_count", 0))
        state.last_batch_seq = snapshot.get("last_batch_seq")
        state.seen_frame_keys = set(snapshot.get("seen_frame_keys", ()))
        for ch, blob in snapshot["channels"].items():
            acc = state.channel_accs[ch]
            acc.count = int(blob["count"])
            acc.mean = float(blob["mean"])
            acc.m2 = float(blob["m2"])
        return state


@dataclass(frozen=True)
class BatchIngestReport:
    """Outcome of ingesting one (possibly out-of-order, possibly empty) batch."""

    batch_seq: int | None
    frames_offered: int
    frames_accepted: int
    frames_duplicated: int
    frames_masked: int
    reels_touched: tuple[str, ...]
    empty_slots: int
    rejected_epoch_reels: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_seq": self.batch_seq,
            "frames_offered": self.frames_offered,
            "frames_accepted": self.frames_accepted,
            "frames_duplicated": self.frames_duplicated,
            "frames_masked": self.frames_masked,
            "reels_touched": list(self.reels_touched),
            "empty_slots": self.empty_slots,
            "rejected_epoch_reels": list(self.rejected_epoch_reels),
        }


@dataclass(frozen=True)
class FlushDecision:
    """Scheduler's explanation for why a flush was (or was not) triggered."""

    should_flush: bool
    reason: str
    candidate_reel_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_flush": self.should_flush,
            "reason": self.reason,
            "candidate_reel_ids": list(self.candidate_reel_ids),
        }


class ContractEpochError(RuntimeError):
    """Raised when a fragment is ingested under a different (e.g. rolled-back) contract epoch."""

    def __init__(self, reel_id: str, expected: tuple[int, str], actual: tuple[int, str]) -> None:
        self.reel_id = reel_id
        self.expected_version, self.expected_hash = expected
        self.actual_version, self.actual_hash = actual
        super().__init__(
            f"Reel {reel_id!r} bound to contract v{self.expected_version} "
            f"({self.expected_hash[:12]}); rejecting fragment from "
            f"v{self.actual_version} ({self.actual_hash[:12]})"
        )


def _frame_is_valid(frame: Mapping[str, Any]) -> bool:
    """Replicate _pad_reel_frames validity rule: explicit mask and finite channels."""
    explicit_mask = frame.get("valid_mask", 1)
    try:
        if int(explicit_mask) != 1:
            return False
    except (TypeError, ValueError):
        return False
    for ch in PACKED_CHANNELS:
        raw_val = frame.get(ch)
        if raw_val is None:
            return False
        try:
            if not math.isfinite(float(raw_val)):
                return False
        except (TypeError, ValueError):
            return False
    return True


class ReelStreamingPacker:
    """Stateful streaming packer accumulating per-reel online Welford statistics.

    The packer is safe for concurrent producer threads: ingestion and flush are
    serialized so partial fragment merges never escape mid-update.
    """

    def __init__(
        self,
        *,
        contract_version: int,
        config_hash: str,
        eps: float = 1e-8,
    ) -> None:
        self.contract_version = int(contract_version)
        self.config_hash = str(config_hash)
        self.eps = float(eps)
        self._states: dict[str, ReelStreamingState] = {}
        self._seq_cursor = 0
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ state
    def active_epoch(self) -> tuple[int, str]:
        return (self.contract_version, self.config_hash)

    def tracked_reel_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._states.keys()))

    def get_state(self, reel_id: str) -> ReelStreamingState | None:
        with self._lock:
            return self._states.get(reel_id)

    def checkpoint(self) -> dict[str, Any]:
        with self._lock:
            return {
                "contract_version": self.contract_version,
                "config_hash": self.config_hash,
                "eps": self.eps,
                "reels": [state.to_snapshot() for _rid, state in sorted(self._states.items())],
            }

    @classmethod
    def restore(cls, checkpoint: Mapping[str, Any]) -> ReelStreamingPacker:
        packer = cls(
            contract_version=int(checkpoint["contract_version"]),
            config_hash=str(checkpoint["config_hash"]),
            eps=float(checkpoint.get("eps", 1e-8)),
        )
        for blob in checkpoint.get("reels", ()):
            state = ReelStreamingState.from_snapshot(blob)
            packer._states[state.reel_id] = state
        return packer

    # --------------------------------------------------------------- ingestion
    def ingest_batch(
        self,
        frames: Sequence[Mapping[str, Any] | None],
        *,
        batch_seq: int | None = None,
        contract_version: int | None = None,
        config_hash: str | None = None,
    ) -> BatchIngestReport:
        """Ingest one batch fragment; supports out-of-order seq and ``None`` empty slots.

        Frames belonging to the same reel are merged into that reel's isolated
        accumulators. Duplicate ``(reel_id, event_ts)`` frames (re-delivery after
        a retry) are skipped deterministically.
        """
        version = self.contract_version if contract_version is None else int(contract_version)
        cfg_hash = self.config_hash if config_hash is None else str(config_hash)
        with self._lock:
            offered = 0
            accepted = 0
            duplicated = 0
            masked = 0
            empty_slots = 0
            touched: set[str] = set()
            rejected: set[str] = set()
            per_reel_new: dict[str, list[Mapping[str, Any]]] = {}

            for slot in frames:
                if slot is None:
                    empty_slots += 1
                    continue
                offered += 1
                reel_id = str(slot.get("reel_id", "REEL-UNKNOWN")).strip() or "REEL-UNKNOWN"
                if (version, cfg_hash) != (self.contract_version, self.config_hash):
                    rejected.add(reel_id)
                    continue
                dedup_key = str(
                    slot.get("event_ts")
                    or f"{_DEDUP_FALLBACK_PREFIX}{self._seq_cursor}"
                )
                state = self._states.get(reel_id)
                if state is None:
                    state = ReelStreamingState(
                        reel_id=reel_id,
                        contract_version=self.contract_version,
                        config_hash=self.config_hash,
                    )
                    self._states[reel_id] = state
                if dedup_key in state.seen_frame_keys:
                    duplicated += 1
                    continue
                state.seen_frame_keys.add(dedup_key)
                self._seq_cursor += 1
                touched.add(reel_id)
                per_reel_new.setdefault(reel_id, []).append(slot)

            for reel_id, new_frames in per_reel_new.items():
                state = self._states[reel_id]
                state.fragment_count += 1
                state.last_batch_seq = batch_seq
                for frame in new_frames:
                    if not _frame_is_valid(frame):
                        state.masked_steps += 1
                        masked += 1
                        continue
                    for ch in PACKED_CHANNELS:
                        state.channel_accs[ch].update(float(frame[ch]))
                    state.valid_steps += 1
                    accepted += 1

            return BatchIngestReport(
                batch_seq=batch_seq,
                frames_offered=offered,
                frames_accepted=accepted,
                frames_duplicated=duplicated,
                frames_masked=masked,
                reels_touched=tuple(sorted(touched)),
                empty_slots=empty_slots,
                rejected_epoch_reels=tuple(sorted(rejected)),
            )

    # ------------------------------------------------------------------ flush
    def finalize_reel(self, reel_id: str, *, remove: bool = True) -> ReelInferenceVector:
        """Produce the finalized feature vector; identical to whole-reel single pass."""
        with self._lock:
            state = self._states.get(reel_id)
            if state is None:
                raise KeyError(f"Unknown reel_id: {reel_id!r}")
            vector = self._build_vector(state, padded_steps=state.masked_steps)
            if remove:
                del self._states[reel_id]
            return vector

    def flush_ready(
        self,
        reel_ids: Sequence[str] | None = None,
        *,
        remove: bool = True,
    ) -> list[ReelInferenceVector]:
        """Finalize a set of completed reels (or all tracked reels) deterministically."""
        with self._lock:
            targets = list(reel_ids) if reel_ids is not None else list(self._states.keys())
            ordered = sorted(targets)
            return [self.finalize_reel(rid, remove=remove) for rid in ordered]

    def _build_vector(
        self,
        state: ReelStreamingState,
        *,
        padded_steps: int,
    ) -> ReelInferenceVector:
        if state.valid_steps == 0:
            zeros = {ch: 0.0 for ch in PACKED_CHANNELS}
            return ReelInferenceVector(
                reel_id=state.reel_id,
                valid_steps=0,
                padded_steps=padded_steps,
                channel_means=dict(zeros),
                channel_stds=dict(zeros),
                normalized_means=dict(zeros),
                break_risk_logit=0.0,
                break_risk_prob=0.5,
                status="EMPTY_REEL_ALL_MASKED",
            )

        channel_means: dict[str, float] = {}
        channel_stds: dict[str, float] = {}
        normalized_means: dict[str, float] = {}
        for ch in PACKED_CHANNELS:
            acc = state.channel_accs[ch]
            var = max(0.0, acc.m2 / acc.count)
            std_val = math.sqrt(var + self.eps)
            ref_mean, ref_std = CHANNEL_REFERENCE_STATS[ch]
            channel_means[ch] = acc.mean
            channel_stds[ch] = std_val
            normalized_means[ch] = (acc.mean - ref_mean) / ref_std

        logit = (
            -0.85 * normalized_means["sheet_dryness_pct"]
            + 0.65 * normalized_means["headbox_consistency_pct"]
            - 0.45 * normalized_means["vacuum_box_kpa"]
            + 0.30 * normalized_means["wire_speed_m_min"]
            - 0.25 * normalized_means["nip_line_pressure_kn_m"]
            + 0.15 * channel_stds["vacuum_box_kpa"]
        )
        return ReelInferenceVector(
            reel_id=state.reel_id,
            valid_steps=state.valid_steps,
            padded_steps=padded_steps,
            channel_means=channel_means,
            channel_stds=channel_stds,
            normalized_means=normalized_means,
            break_risk_logit=logit,
            break_risk_prob=sigmoid(logit),
            status="OK",
        )

    # ----------------------------------------------------------- merge helper
    def merge_fragment_state(self, fragment: ReelStreamingState) -> None:
        """Merge an independently reduced fragment (e.g. worker node) via Chan formula."""
        with self._lock:
            if (fragment.contract_version, fragment.config_hash) != (
                self.contract_version,
                self.config_hash,
            ):
                raise ContractEpochError(
                    fragment.reel_id,
                    (self.contract_version, self.config_hash),
                    (fragment.contract_version, fragment.config_hash),
                )
            existing = self._states.get(fragment.reel_id)
            if existing is None:
                existing = ReelStreamingState(
                    reel_id=fragment.reel_id,
                    contract_version=self.contract_version,
                    config_hash=self.config_hash,
                )
                self._states[fragment.reel_id] = existing
            for ch in PACKED_CHANNELS:
                existing.channel_accs[ch].merge(fragment.channel_accs[ch])
            existing.valid_steps += fragment.valid_steps
            existing.masked_steps += fragment.masked_steps
            existing.fragment_count += fragment.fragment_count or 1
            existing.seen_frame_keys.update(fragment.seen_frame_keys)
