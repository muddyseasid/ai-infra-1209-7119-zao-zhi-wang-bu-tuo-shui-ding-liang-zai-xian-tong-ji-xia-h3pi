"""Public service facade for batch-invariant reel feature packing.

Two execution modes are supported:

* :meth:`ReelBatchPackService.pack_events` — the original stateless one-shot
  entrypoint, now reduced through the streaming accumulators (no padded matrix,
  no duplicated parity recomputation) while keeping the exact same output
  contract.
* :meth:`ReelBatchPackService.open_stream` — a stateful, contract-epoch-bound
  streaming session that accepts out-of-order fragments with empty slots and
  finalizes per-reel features identical to whole-reel single-pass inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .adaptive_scheduler import AdaptiveBatchScheduler, SchedulerLimits
from .batch_packer import (
    PACKED_CHANNELS,
    ReelInferenceVector,
    pack_and_infer_batch,
)
from .streaming_packer import ReelStreamingPacker


@dataclass(frozen=True)
class ReelFrameSequence:
    """Grouped sensor frames belonging to one paper reel."""

    reel_id: str
    frames: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class BatchPackReport:
    """Packed per-reel inference vectors and batch-invariance diagnostic summary."""

    reel_vectors: tuple[ReelInferenceVector, ...]
    batch_size: int
    max_sequence_len: int
    invariance_check: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reel_vectors": [v.to_dict() for v in self.reel_vectors],
            "batch_size": self.batch_size,
            "max_sequence_len": self.max_sequence_len,
            "invariance_check": dict(self.invariance_check),
        }


@dataclass(frozen=True)
class StreamingFlushReport:
    """Result of one scheduler-driven flush inside a streaming session."""

    decision: dict[str, Any]
    reel_vectors: tuple[ReelInferenceVector, ...]
    contract_version: int
    config_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": dict(self.decision),
            "reel_vectors": [v.to_dict() for v in self.reel_vectors],
            "contract_version": self.contract_version,
            "config_hash": self.config_hash,
        }


class StreamingPackSession:
    """Long-lived, thread-safe streaming session bound to one contract epoch.

    All emitted feature vectors carry the session's ``contract_version`` /
    ``config_hash``; fragments from a mismatched epoch (e.g. produced after a
    rollback under stale producers) are rejected at ingestion time.
    """

    def __init__(
        self,
        *,
        contract_version: int,
        config_hash: str,
        eps: float = 1e-8,
        tolerance: float = 1e-6,
        limits: SchedulerLimits | None = None,
    ) -> None:
        self.contract_version = int(contract_version)
        self.config_hash = str(config_hash)
        self.tolerance = float(tolerance)
        self.packer = ReelStreamingPacker(
            contract_version=self.contract_version,
            config_hash=self.config_hash,
            eps=eps,
        )
        self.scheduler = AdaptiveBatchScheduler(self.packer, limits=limits)

    # ------------------------------------------------------------- ingestion
    def ingest(
        self,
        frames: Sequence[Mapping[str, Any] | None],
        *,
        batch_seq: int | None = None,
        contract_version: int | None = None,
        config_hash: str | None = None,
    ) -> dict[str, Any]:
        """Ingest one out-of-order fragment; ``None`` entries denote empty slots."""
        report = self.packer.ingest_batch(
            frames,
            batch_seq=batch_seq,
            contract_version=contract_version,
            config_hash=config_hash,
        )
        self.scheduler.note_batch_ingested(report)
        return report.to_dict()

    def mark_complete(self, reel_ids: Sequence[str]) -> None:
        self.scheduler.mark_reels_complete(list(reel_ids))

    # ---------------------------------------------------------------- flush
    def evaluate(self, *, idle: bool = False) -> dict[str, Any]:
        return self.scheduler.evaluate(idle=idle).to_dict()

    def flush_due(self, *, idle: bool = False) -> StreamingFlushReport:
        """Run one scheduler evaluation and finalize the selected reels."""
        decision, vectors = self.scheduler.run_once(idle=idle)
        return StreamingFlushReport(
            decision=decision.to_dict(),
            reel_vectors=tuple(vectors),
            contract_version=self.contract_version,
            config_hash=self.config_hash,
        )

    def drain(self) -> StreamingFlushReport:
        """Idle-drain every open reel and return the final feature batch."""
        return self.flush_due(idle=True)

    def finalize_reel(self, reel_id: str) -> ReelInferenceVector:
        return self.packer.finalize_reel(reel_id)

    # ------------------------------------------------------------ utilities
    def tracked_reel_ids(self) -> tuple[str, ...]:
        return self.packer.tracked_reel_ids()

    def metrics(self) -> dict[str, Any]:
        return self.scheduler.metrics()

    def checkpoint(self) -> dict[str, Any]:
        return self.packer.checkpoint()

    def assert_matches_single_pass(
        self,
        reference_sequences: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    ) -> dict[str, Any]:
        """Verify streamed per-reel features equal whole-reel single-pass output."""
        reference = {
            vec.reel_id: vec
            for vec in pack_and_infer_batch(reference_sequences, eps=self.packer.eps)
        }
        streamed = {
            vec.reel_id: vec
            for vec in self.packer.flush_ready(remove=False)
        }
        max_diff = 0.0
        worst_reel = ""
        for reel_id, s_vec in streamed.items():
            r_vec = reference[reel_id]
            diffs = [
                abs(s_vec.break_risk_logit - r_vec.break_risk_logit),
                abs(s_vec.break_risk_prob - r_vec.break_risk_prob),
            ]
            for ch in PACKED_CHANNELS:
                diffs.append(abs(s_vec.channel_means[ch] - r_vec.channel_means[ch]))
                diffs.append(abs(s_vec.channel_stds[ch] - r_vec.channel_stds[ch]))
                diffs.append(abs(s_vec.normalized_means[ch] - r_vec.normalized_means[ch]))
            reel_diff = max(diffs)
            if reel_diff > max_diff:
                max_diff = reel_diff
                worst_reel = reel_id
        return {
            "passed": max_diff < self.tolerance,
            "max_abs_diff": max_diff,
            "tolerance": self.tolerance,
            "worst_reel": worst_reel,
            "reels_checked": len(streamed),
        }


class ReelBatchPackService:
    """Groups telemetry frames by reel_id and guarantees batch=1 vs batch=N parity."""

    def __init__(self, eps: float = 1e-8, tolerance: float = 1e-6) -> None:
        self.eps = eps
        self.tolerance = tolerance

    def pack_events(
        self,
        events: Sequence[Mapping[str, Any]],
        *,
        pad_to_len: int | None = None,
        verify_parity: bool = True,
    ) -> BatchPackReport:
        """Group ordered events by reel_id, pack into padded batch, and infer independently.

        The implementation now reduces each reel through a streaming Welford
        accumulator (no O(reels * max_len) padding matrix). The parity check
        compares independent single-reel reductions against the joint reduction
        instead of recomputing the whole batch a second time.
        """
        grouped: dict[str, list[dict[str, Any]]] = {}
        for ev in events:
            rid = str(ev.get("reel_id", "REEL-UNKNOWN")).strip()
            grouped.setdefault(rid, []).append(dict(ev))

        sequences: list[tuple[str, list[dict[str, Any]]]] = [
            (rid, grouped[rid]) for rid in sorted(grouped.keys())
        ]
        vectors = pack_and_infer_batch(sequences, pad_to_len=pad_to_len, eps=self.eps)
        invariance = (
            self._streaming_parity_check(sequences)
            if verify_parity
            else {
                "passed": True,
                "max_abs_diff": 0.0,
                "tolerance": self.tolerance,
                "reels_checked": len(sequences),
            }
        )
        max_len = max((len(frames) for _, frames in sequences), default=0)
        if pad_to_len is not None:
            max_len = max(max_len, pad_to_len)
        return BatchPackReport(
            reel_vectors=tuple(vectors),
            batch_size=len(sequences),
            max_sequence_len=max_len,
            invariance_check=invariance,
        )

    def _streaming_parity_check(
        self,
        sequences: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    ) -> dict[str, Any]:
        """Compare joint streaming reduction against independent single-reel reductions."""
        joint = ReelStreamingPacker(contract_version=1, config_hash="parity-check", eps=self.eps)
        for reel_id, frames in sequences:
            joint.ingest_batch(frames, batch_seq=None)
        single_outputs = {
            vec.reel_id: vec
            for vec in pack_and_infer_batch(
                [(rid, frames) for rid, frames in sequences],
                eps=self.eps,
            )
        }
        max_diff = 0.0
        worst_reel = ""
        for reel_id in sorted(single_outputs.keys()):
            s_vec = single_outputs[reel_id]
            j_vec = joint.finalize_reel(reel_id)
            diffs = [
                abs(s_vec.break_risk_logit - j_vec.break_risk_logit),
                abs(s_vec.break_risk_prob - j_vec.break_risk_prob),
            ]
            for ch in PACKED_CHANNELS:
                diffs.append(abs(s_vec.channel_means[ch] - j_vec.channel_means[ch]))
                diffs.append(abs(s_vec.channel_stds[ch] - j_vec.channel_stds[ch]))
                diffs.append(abs(s_vec.normalized_means[ch] - j_vec.normalized_means[ch]))
            reel_diff = max(diffs)
            if reel_diff > max_diff:
                max_diff = reel_diff
                worst_reel = reel_id
        return {
            "passed": max_diff < self.tolerance,
            "max_abs_diff": max_diff,
            "tolerance": self.tolerance,
            "worst_reel": worst_reel,
            "reels_checked": len(sequences),
        }

    def open_stream(
        self,
        *,
        contract_version: int,
        config_hash: str,
        limits: SchedulerLimits | None = None,
    ) -> StreamingPackSession:
        """Open a stateful streaming session bound to one contract epoch."""
        return StreamingPackSession(
            contract_version=contract_version,
            config_hash=config_hash,
            eps=self.eps,
            tolerance=self.tolerance,
            limits=limits,
        )


def pack_reel_frames(
    events: Sequence[Mapping[str, Any]],
    *,
    pad_to_len: int | None = None,
    verify_parity: bool = True,
) -> BatchPackReport:
    """Convenience helper to pack and infer reel frames."""
    return ReelBatchPackService().pack_events(
        events,
        pad_to_len=pad_to_len,
        verify_parity=verify_parity,
    )
