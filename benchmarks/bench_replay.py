"""Benchmark: one long reel + 100 short reels replay.

Compares the legacy stateless packing path (padded matrix + double parity
reduction) against the stateful streaming path with adaptive flushing.

Metrics:
  * peak retained feature cells (memory proxy),
  * wall-clock latency including finalization,
  * tail latency: time from the last fragment arrival until all features emit.

Run: PYTHONPATH=src python3 benchmarks/bench_replay.py
"""

from __future__ import annotations

import gc
import json
import time
import tracemalloc
from typing import Any

from paper_pulp_feats.reel_batch_pack import (
    PACKED_CHANNELS,
    AdaptiveBatchScheduler,
    ReelBatchPackService,
    ReelStreamingPacker,
    SchedulerLimits,
    pack_and_infer_batch,
)

LONG_STEPS = 4_000
SHORT_COUNT = 100
SHORT_STEPS = 4


def _frame(step: int) -> dict[str, float]:
    return {
        "headbox_consistency_pct": 0.80 + 0.001 * (step % 7),
        "vacuum_box_kpa": -28.0 - 0.1 * (step % 50),
        "nip_line_pressure_kn_m": 65.0 + 0.2 * (step % 5),
        "sheet_dryness_pct": 42.0 - 0.05 * (step % 30),
        "wire_speed_m_min": 880.0 + (step % 40),
    }


def build_sequences() -> list[tuple[str, list[dict[str, Any]]]]:
    sequences = [
        (
            "REEL-LONG",
            [{"reel_id": "REEL-LONG", "event_ts": f"2026-11-18T00:{s // 60:02d}:{s % 60:02d}Z", **_frame(s)} for s in range(LONG_STEPS)],
        )
    ]
    for idx in range(SHORT_COUNT):
        frames = [
            {
                "reel_id": f"REEL-SHORT-{idx:03d}",
                "event_ts": f"2026-11-18T{idx % 24:02d}:{idx // 24:02d}:{step:02d}Z",
                **_frame(step + idx),
            }
            for step in range(SHORT_STEPS)
        ]
        sequences.append((f"REEL-SHORT-{idx:03d}", frames))
    return sequences


def legacy_run(flat_events: list[dict[str, Any]]) -> tuple[float, int, float]:
    gc.collect()
    tracemalloc.start()
    start = time.perf_counter()
    svc = ReelBatchPackService()
    report = svc.pack_events(flat_events, verify_parity=True)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    max_len = report.max_sequence_len
    padded_cells = sum(
        # each reel padded out to max_len, 5 channel floats per slot
        max(max_len, 1) * len(PACKED_CHANNELS)
        for _ in report.reel_vectors
    )
    return elapsed, padded_cells, float(peak)


def streaming_run(sequences: list[tuple[str, list[dict[str, Any]]]]) -> tuple[float, int, float, float]:
    gc.collect()
    tracemalloc.start()
    packer = ReelStreamingPacker(contract_version=1, config_hash="bench")
    sched = AdaptiveBatchScheduler(
        packer,
        limits=SchedulerLimits(
            max_pending_frames=256,
            max_open_reels=16,
            target_batch_reels=8,
            max_reel_wait_batches=4,
        ),
    )
    start = time.perf_counter()
    peak_pending = 0
    for seq, (_rid, frames) in enumerate(sequences):
        sched.note_batch_ingested(packer.ingest_batch(frames, batch_seq=seq))
        peak_pending = max(peak_pending, sched.pending_frame_count())
        sched.run_once()
    # Tail latency: everything after the final fragment arrives.
    tail_start = time.perf_counter()
    sched.run_once(idle=True)
    tail_elapsed = time.perf_counter() - tail_start
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    retained_cells = peak_pending * len(PACKED_CHANNELS)
    return elapsed, retained_cells, float(peak), tail_elapsed


def main() -> None:
    sequences = build_sequences()
    flat = [ev for _, frames in sequences for ev in frames]

    # Correctness first: streaming output must match single-pass reference.
    reference = {rid: pack_and_infer_batch([(rid, frames)])[0] for rid, frames in sequences}
    packer = ReelStreamingPacker(contract_version=1, config_hash="bench")
    for seq, (rid, frames) in enumerate(sequences):
        packer.ingest_batch(frames, batch_seq=seq)
    max_diff = 0.0
    for rid in sorted(reference):
        got = packer.finalize_reel(rid)
        want = reference[rid]
        for ch in PACKED_CHANNELS:
            max_diff = max(max_diff, abs(got.channel_means[ch] - want.channel_means[ch]))
        max_diff = max(max_diff, abs(got.break_risk_prob - want.break_risk_prob))

    legacy_time, legacy_cells, legacy_peak_bytes = legacy_run(flat)
    stream_time, stream_cells, stream_peak_bytes, tail_time = streaming_run(sequences)

    result = {
        "reels": len(sequences),
        "total_frames": len(flat),
        "correctness_max_abs_diff": max_diff,
        "legacy": {
            "elapsed_sec": round(legacy_time, 6),
            "padded_feature_cells": legacy_cells,
            "tracemalloc_peak_bytes": legacy_peak_bytes,
        },
        "streaming": {
            "elapsed_sec": round(stream_time, 6),
            "peak_retained_feature_cells": stream_cells,
            "tracemalloc_peak_bytes": stream_peak_bytes,
            "tail_drain_sec": round(tail_time, 8),
        },
        "ratios": {
            "retained_memory_ratio": round(stream_cells / legacy_cells, 6),
            "tracemalloc_peak_ratio": round(stream_peak_bytes / legacy_peak_bytes, 6),
            "latency_ratio": round(stream_time / legacy_time, 6),
            "memory_halved": stream_cells <= legacy_cells / 2,
            "latency_halved": stream_time <= legacy_time / 2,
        },
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
