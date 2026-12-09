"""System-controlled adaptive batching scheduler for mixed-length reel streams.

Callers no longer decide when reels should be packed together. The scheduler
observes the streaming packer's live memory pressure and per-reel readiness and
emits deterministic :class:`FlushDecision` objects describing which reels to
finalize now. Cross-grammage merging is allowed (it saves waiting time) but
guarded so that one extremely long reel cannot inflate the working set without
bound: pressure flushes always release the largest reels first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .streaming_packer import FlushDecision, ReelStreamingPacker

# Reason codes are part of the public diagnostic contract.
REASON_IDLE_FLUSH = "IDLE_NO_PENDING_FRAMES"
REASON_WAIT_BUDGET = "WAIT_BUDGET_EXCEEDED"
REASON_MEMORY_PRESSURE = "MEMORY_PRESSURE_RELIEVE_LARGEST"
REASON_REEL_COMPLETE = "REEL_DECLARED_COMPLETE"
REASON_BATCH_FULL = "BATCH_SLOT_BUDGET_FULL"
REASON_ACCUMULATING = "ACCUMULATING_WITHIN_BUDGET"
REASON_NOTHING_PENDING = "NOTHING_PENDING"


@dataclass(frozen=True)
class SchedulerLimits:
    """Tunable budgets governing when the system packs/flushes reels.

    Attributes
    ----------
    max_pending_frames:
        Hard ceiling on total retained valid+masked frames across all open reels.
        Exceeding it triggers a pressure flush of the largest reels.
    max_open_reels:
        Hard ceiling on concurrently open (partially ingested) reels.
    max_reel_wait_batches:
        A reel that has stayed open across this many ingested batches is flushed
        even without an explicit completion marker, bounding tail latency.
    target_batch_reels:
        Soft preferred number of reels per emitted feature batch.
    max_fragment_imbalance:
        Ratio between the largest and smallest open reel frame counts that is
        tolerated before pressure relief prefers splitting the long reel's batch.
    """

    max_pending_frames: int = 4096
    max_open_reels: int = 64
    max_reel_wait_batches: int = 16
    target_batch_reels: int = 8
    max_fragment_imbalance: float = 8.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_pending_frames": self.max_pending_frames,
            "max_open_reels": self.max_open_reels,
            "max_reel_wait_batches": self.max_reel_wait_batches,
            "target_batch_reels": self.target_batch_reels,
            "max_fragment_imbalance": self.max_fragment_imbalance,
        }


class AdaptiveBatchScheduler:
    """Decides flush timing from observed packer state instead of caller hints."""

    def __init__(
        self,
        packer: ReelStreamingPacker,
        *,
        limits: SchedulerLimits | None = None,
    ) -> None:
        self.packer = packer
        self.limits = limits or SchedulerLimits()
        self._batches_seen = 0
        # reel_id -> number of ingested batches since the reel first appeared
        self._reel_age_batches: dict[str, int] = {}
        self._completed_reels: set[str] = set()
        self._last_decision: FlushDecision | None = None

    # ------------------------------------------------------------- bookkeeping
    @property
    def batches_seen(self) -> int:
        return self._batches_seen

    def note_batch_ingested(self, report: Any) -> None:
        """Update aging bookkeeping from a :class:`BatchIngestReport`."""
        self._batches_seen += 1
        touched = set(getattr(report, "reels_touched", ()))
        for reel_id in touched:
            self._reel_age_batches.setdefault(reel_id, 0)
            self._reel_age_batches[reel_id] += 1
        # Forget ages of reels already flushed out of the packer.
        live = set(self.packer.tracked_reel_ids())
        for gone in [rid for rid in self._reel_age_batches if rid not in live]:
            self._reel_age_batches.pop(gone, None)
        self._completed_reels.intersection_update(live)

    def mark_reels_complete(self, reel_ids: Sequence[str]) -> None:
        """Declare reels whose fragments have all arrived; they become flush candidates."""
        live = set(self.packer.tracked_reel_ids())
        for reel_id in reel_ids:
            if reel_id in live:
                self._completed_reels.add(reel_id)

    def pending_frame_count(self) -> int:
        return sum(
            state.valid_steps + state.masked_steps
            for state in self._live_states()
        )

    def pressure_ratio(self) -> float:
        """Fraction of the frame-retention budget currently consumed."""
        if self.limits.max_pending_frames <= 0:
            return 0.0
        return self.pending_frame_count() / self.limits.max_pending_frames

    def _live_states(self) -> list:
        return [
            self.packer.get_state(rid)
            for rid in self.packer.tracked_reel_ids()
        ]

    # ---------------------------------------------------------------- decision
    def evaluate(self, *, idle: bool = False) -> FlushDecision:
        """Return the deterministic flush decision for the current moment.

        Priority order (highest first):
        1. explicitly completed reels (respecting target batch size),
        2. memory pressure / length imbalance -> flush largest reels,
        3. open-reel slot budget -> flush oldest reels,
        4. wait-budget breach -> flush aged-out reels,
        5. idle drain -> flush everything remaining,
        6. otherwise keep accumulating.
        """
        live_ids = list(self.packer.tracked_reel_ids())
        if not live_ids:
            decision = FlushDecision(False, REASON_NOTHING_PENDING, ())
            self._last_decision = decision
            return decision

        states = {rid: self.packer.get_state(rid) for rid in live_ids}

        def frame_count(rid: str) -> int:
            st = states[rid]
            return st.valid_steps + st.masked_steps

        # 1. Explicitly completed reels — emit up to target_batch_reels at a time.
        ready = sorted(rid for rid in live_ids if rid in self._completed_reels)
        if ready:
            chosen = ready[: self.limits.target_batch_reels]
            decision = FlushDecision(True, REASON_REEL_COMPLETE, tuple(chosen))
            self._last_decision = decision
            return decision

        # 2. Memory pressure: budget exhausted or severe long/short imbalance.
        total_frames = self.pending_frame_count()
        counts = {rid: frame_count(rid) for rid in live_ids}
        largest = max(counts.values())
        smallest = min(counts.values()) or 1
        imbalance = largest / smallest
        pressure = total_frames >= self.limits.max_pending_frames
        imbalance_breach = imbalance >= self.limits.max_fragment_imbalance and largest > 1
        if pressure or imbalance_breach:
            # Relieve the biggest retained reels first; cap the flush at the
            # target batch size unless pressure forces a smaller emission.
            ordered = sorted(live_ids, key=lambda rid: (-counts[rid], rid))
            take = max(1, min(self.limits.target_batch_reels, len(ordered)))
            decision = FlushDecision(True, REASON_MEMORY_PRESSURE, tuple(ordered[:take]))
            self._last_decision = decision
            return decision

        # 3. Open-reel slot budget full -> retire oldest tracked reels.
        if len(live_ids) >= self.limits.max_open_reels:
            ordered = sorted(
                live_ids,
                key=lambda rid: (self._reel_age_batches.get(rid, 0), rid),
                reverse=True,
            )
            decision = FlushDecision(
                True,
                REASON_BATCH_FULL,
                tuple(ordered[: self.limits.target_batch_reels]),
            )
            self._last_decision = decision
            return decision

        # 4. Wait budget: aged-out reels must not hold the tail any longer.
        aged = sorted(
            rid
            for rid in live_ids
            if self._reel_age_batches.get(rid, 0) >= self.limits.max_reel_wait_batches
        )
        if aged:
            decision = FlushDecision(
                True,
                REASON_WAIT_BUDGET,
                tuple(aged[: self.limits.target_batch_reels]),
            )
            self._last_decision = decision
            return decision

        # 5. Idle drain: no further frames are expected on this stream.
        if idle:
            decision = FlushDecision(True, REASON_IDLE_FLUSH, tuple(sorted(live_ids)))
            self._last_decision = decision
            return decision

        decision = FlushDecision(False, REASON_ACCUMULATING, ())
        self._last_decision = decision
        return decision

    def run_once(self, *, idle: bool = False) -> tuple[FlushDecision, list]:
        """Evaluate, and when flushing, finalize the chosen reels via the packer."""
        decision = self.evaluate(idle=idle)
        vectors = []
        if decision.should_flush:
            vectors = self.packer.flush_ready(decision.candidate_reel_ids, remove=True)
            for rid in decision.candidate_reel_ids:
                self._completed_reels.discard(rid)
                self._reel_age_batches.pop(rid, None)
        return decision, vectors

    def metrics(self) -> dict[str, Any]:
        """Observability snapshot used by memory/tail-latency benchmarks."""
        live = self.packer.tracked_reel_ids()
        total_frames = self.pending_frame_count()
        return {
            "batches_seen": self._batches_seen,
            "open_reels": len(live),
            "pending_frames": total_frames,
            "pressure_ratio": round(self.pressure_ratio(), 6),
            "completed_pending": len(self._completed_reels),
            "limits": self.limits.to_dict(),
            "last_decision": self._last_decision.to_dict() if self._last_decision else None,
        }
