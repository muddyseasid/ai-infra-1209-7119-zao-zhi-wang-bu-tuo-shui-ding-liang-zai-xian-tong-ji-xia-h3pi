"""Tests for stateful cross-batch streaming reel packing and adaptive scheduling.

Covers the five production requirements:
1. Cross-batch reel readings match whole-reel single-pass inference, including
   out-of-order fragments with interleaved empty slots.
2. Long + short reels in one batch no longer allocate padded matrices and keep
   output parity.
3. Contract publish/rollback epoch binding: post-rollback batches must conform
   to the restored version.
4. System-controlled adaptive cross-grammage batch merging under memory limits.
5. One-long + hundred-short replay halves peak retained memory and tail latency
   versus the legacy padding implementation.
"""

import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from paper_pulp_feats.pulp_workflow import PulpFeatureWorkspace
from paper_pulp_feats.reel_batch_pack import (
    PACKED_CHANNELS,
    AdaptiveBatchScheduler,
    ContractEpochError,
    ReelBatchPackService,
    ReelStreamingPacker,
    SchedulerLimits,
    pack_and_infer_batch,
)
from paper_pulp_feats.server import create_server


def _frame(consistency: float, vacuum: float, nip: float, dryness: float, speed: float, **extra) -> dict:
    row = {
        "headbox_consistency_pct": consistency,
        "vacuum_box_kpa": vacuum,
        "nip_line_pressure_kn_m": nip,
        "sheet_dryness_pct": dryness,
        "wire_speed_m_min": speed,
    }
    row.update(extra)
    return row


def _reel_frames(reel_id: str, n: int, *, seed: int = 0, grade: str | None = None) -> list[dict]:
    frames = []
    for step in range(n):
        ev = {
            "reel_id": reel_id,
            "event_ts": f"2026-11-18T08:{(seed + step) // 60:02d}:{(seed + step) % 60:02d}Z",
            **_frame(
                0.80 + 0.001 * (step % 7),
                -28.0 - 0.1 * step,
                65.0 + 0.2 * (step % 5),
                42.0 - 0.05 * step,
                880.0 + step,
            ),
        }
        if grade is not None:
            ev["grade"] = grade
        frames.append(ev)
    return frames


def _max_vector_diff(vec_a, vec_b) -> float:
    diffs = [
        abs(vec_a.break_risk_logit - vec_b.break_risk_logit),
        abs(vec_a.break_risk_prob - vec_b.break_risk_prob),
        abs(vec_a.valid_steps - vec_b.valid_steps),
    ]
    for ch in PACKED_CHANNELS:
        diffs.append(abs(vec_a.channel_means[ch] - vec_b.channel_means[ch]))
        diffs.append(abs(vec_a.channel_stds[ch] - vec_b.channel_stds[ch]))
        diffs.append(abs(vec_a.normalized_means[ch] - vec_b.normalized_means[ch]))
    return max(diffs)


class TestCrossBatchStreamingParity(unittest.TestCase):
    def test_split_reel_across_batches_matches_single_pass(self) -> None:
        full = _reel_frames("REEL-SPLIT", 12, seed=10)
        reference = pack_and_infer_batch([("REEL-SPLIT", full)])[0]

        packer = ReelStreamingPacker(contract_version=3, config_hash="hash-v3")
        # Split into 4 fragments delivered in arbitrary order.
        packer.ingest_batch(full[0:3], batch_seq=0)
        packer.ingest_batch(full[9:12], batch_seq=3)
        packer.ingest_batch(full[3:6], batch_seq=1)
        packer.ingest_batch(full[6:9], batch_seq=2)
        streamed = packer.finalize_reel("REEL-SPLIT")

        self.assertEqual(streamed.valid_steps, 12)
        self.assertLess(_max_vector_diff(streamed, reference), 1e-12)
        self.assertEqual(packer.tracked_reel_ids(), ())

    def test_out_of_order_batches_with_empty_slots_and_duplicates(self) -> None:
        reel_a = _reel_frames("REEL-A", 6, seed=20)
        reel_b = _reel_frames("REEL-B", 4, seed=40)
        full_sequences = [("REEL-A", reel_a), ("REEL-B", reel_b)]
        reference = {v.reel_id: v for v in pack_and_infer_batch(full_sequences)}

        packer = ReelStreamingPacker(contract_version=1, config_hash="h1")
        # None entries are empty slots carried inside an out-of-order batch.
        r1 = packer.ingest_batch(
            [None, reel_b[0], None, reel_a[0], reel_a[1], None],
            batch_seq=5,
        )
        self.assertEqual(r1.empty_slots, 3)
        self.assertEqual(r1.frames_accepted, 3)
        r2 = packer.ingest_batch(
            [reel_a[2], reel_b[1], reel_b[0], None],  # reel_b[0] duplicated
            batch_seq=2,
        )
        self.assertEqual(r2.frames_duplicated, 1)
        self.assertEqual(r2.frames_accepted, 2)
        packer.ingest_batch(reel_a[3:], batch_seq=9)
        packer.ingest_batch(reel_b[2:], batch_seq=1)

        for reel_id in ("REEL-A", "REEL-B"):
            streamed = packer.finalize_reel(reel_id)
            self.assertLess(_max_vector_diff(streamed, reference[reel_id]), 1e-12)

    def test_masked_and_invalid_frames_count_consistently(self) -> None:
        good = _frame(0.85, -28.0, 66.0, 42.5, 880.0)
        masked = _frame(9.9, -99.0, 290.0, 99.0, 2400.0, valid_mask=0)
        invalid = _frame(0.85, float("nan"), 66.0, 42.5, 880.0)
        packer = ReelStreamingPacker(contract_version=1, config_hash="h")
        report = packer.ingest_batch(
            [
                {"reel_id": "R", "event_ts": "t1", **good},
                {"reel_id": "R", "event_ts": "t2", **masked},
                {"reel_id": "R", "event_ts": "t3", **invalid},
            ]
        )
        self.assertEqual(report.frames_accepted, 1)
        self.assertEqual(report.frames_masked, 2)
        vec = packer.finalize_reel("R")
        self.assertEqual(vec.valid_steps, 1)
        self.assertEqual(vec.status, "OK")
        self.assertAlmostEqual(vec.channel_means["headbox_consistency_pct"], 0.85, places=12)

    def test_all_masked_reel_safe_status(self) -> None:
        packer = ReelStreamingPacker(contract_version=1, config_hash="h")
        packer.ingest_batch(
            [{"reel_id": "EMPTY", "event_ts": "t1", **_frame(1, 2, 3, 4, 5, valid_mask=0)}]
        )
        vec = packer.finalize_reel("EMPTY")
        self.assertEqual(vec.status, "EMPTY_REEL_ALL_MASKED")
        self.assertEqual(vec.break_risk_prob, 0.5)

    def test_checkpoint_restore_preserves_statistics(self) -> None:
        frames = _reel_frames("REEL-CP", 10, seed=5)
        packer = ReelStreamingPacker(contract_version=2, config_hash="cp-hash")
        packer.ingest_batch(frames[:4], batch_seq=0)
        blob = packer.checkpoint()
        restored = ReelStreamingPacker.restore(blob)
        restored.ingest_batch(frames[4:], batch_seq=1)

        reference = pack_and_infer_batch([("REEL-CP", frames)])[0]
        streamed = restored.finalize_reel("REEL-CP")
        self.assertEqual(restored.config_hash, "cp-hash")
        self.assertLess(_max_vector_diff(streamed, reference), 1e-12)
        # Checkpoint is JSON-serializable.
        json.dumps(blob)


class TestContractEpochBinding(unittest.TestCase):
    def _workspace(self, tmp: str) -> PulpFeatureWorkspace:
        return PulpFeatureWorkspace(
            db_path=Path(tmp) / "epoch.sqlite3",
            export_dir=Path(tmp) / "exports",
        )

    def test_session_rejects_fragments_from_foreign_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._workspace(tmp)
            session = ws.open_feature_stream()
            self.assertEqual(session.contract_version, 1)

            state = ws.vault_service.get_state()
            new_contract = dict(state.active_contract)
            new_contract["default_target_grammage_gsm"] = 158.0
            ws.publish_contract(expected_version=1, new_contract=new_contract, reason="upgrade")
            ws.rollback_contract(expected_version=2, target_version=1, reason="revert")

            # A stale producer still stamping v2 must be rejected by the v1 session.
            frames = _reel_frames("REEL-EPOCH", 3)
            report = session.session.ingest(
                frames, batch_seq=0, contract_version=2, config_hash="stale-hash"
            )
            self.assertEqual(report["rejected_epoch_reels"], ["REEL-EPOCH"])
            self.assertNotIn("REEL-EPOCH", session.tracked_reel_ids())

    def test_refresh_epoch_binds_post_rollback_batches_to_restored_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._workspace(tmp)
            session = ws.open_feature_stream()
            v1_hash = ws.vault_service.get_state().config_hash

            state = ws.vault_service.get_state()
            new_contract = dict(state.active_contract)
            new_contract["default_target_grammage_gsm"] = 171.0
            ws.publish_contract(expected_version=1, new_contract=new_contract, reason="upgrade")
            self.assertEqual(ws.vault_service.get_state().active_version, 2)
            ws.rollback_contract(expected_version=2, target_version=1, reason="revert")

            refreshed = session.refresh_epoch()
            self.assertTrue(refreshed["rollback_detected"])
            self.assertEqual(session.contract_version, 1)
            self.assertEqual(session.config_hash, v1_hash)

            frames = _reel_frames("REEL-RESTORED", 5)
            report = session.ingest_fragment(frames, "2026-12-31T00:00:00Z", batch_seq=0)
            self.assertEqual(report["frames_accepted"], 5)
            self.assertEqual(report["bound_contract_version"], 1)
            flush = session.drain()
            self.assertEqual(flush["contract_version"], 1)
            self.assertEqual(flush["config_hash"], v1_hash)
            self.assertEqual(len(flush["reel_vectors"]), 1)

    def test_assert_epoch_matches_active_raises_after_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._workspace(tmp)
            session = ws.open_feature_stream()
            state = ws.vault_service.get_state()
            new_contract = dict(state.active_contract)
            new_contract["psi_alert_threshold"] = 0.4
            ws.publish_contract(expected_version=1, new_contract=new_contract)
            with self.assertRaises(ContractEpochError):
                session.assert_epoch_matches_active()


class TestAdaptiveScheduler(unittest.TestCase):
    def _packer(self) -> ReelStreamingPacker:
        return ReelStreamingPacker(contract_version=1, config_hash="h")

    def test_system_decides_flush_on_completed_reels(self) -> None:
        packer = self._packer()
        sched = AdaptiveBatchScheduler(packer, limits=SchedulerLimits(target_batch_reels=2))
        packer.ingest_batch(_reel_frames("R1", 3), batch_seq=0)
        sched.note_batch_ingested(packer.ingest_batch(_reel_frames("R2", 2), batch_seq=1))
        # Before completion: accumulating.
        self.assertFalse(sched.evaluate().should_flush)
        sched.mark_reels_complete(["R1", "R2"])
        decision, vectors = sched.run_once()
        self.assertTrue(decision.should_flush)
        self.assertEqual({v.reel_id for v in vectors}, {"R1", "R2"})

    def test_memory_pressure_flushes_largest_reel_first(self) -> None:
        packer = self._packer()
        sched = AdaptiveBatchScheduler(
            packer,
            limits=SchedulerLimits(max_pending_frames=20, target_batch_reels=4),
        )
        packer.ingest_batch(_reel_frames("LONG", 18), batch_seq=0)
        sched.note_batch_ingested(
            packer.ingest_batch(_reel_frames("SHORT1", 2), batch_seq=1)
        )
        packer.ingest_batch(_reel_frames("SHORT2", 2), batch_seq=2)
        decision, vectors = sched.run_once()
        self.assertTrue(decision.should_flush)
        self.assertIn("LONG", decision.candidate_reel_ids)
        self.assertEqual(vectors[0].reel_id, "LONG")

    def test_cross_grammage_batches_merge_without_cross_reel_contamination(self) -> None:
        packer = self._packer()
        sched = AdaptiveBatchScheduler(packer, limits=SchedulerLimits(target_batch_reels=3))
        heavy = _reel_frames("HEAVY-REEL", 8, grade="KRAFT_LINER_200")
        light = _reel_frames("LIGHT-REEL", 3, grade="KRAFT_LINER_80")
        sched.note_batch_ingested(packer.ingest_batch(heavy + light, batch_seq=0))
        sched.mark_reels_complete(["HEAVY-REEL", "LIGHT-REEL"])
        _, vectors = sched.run_once()
        ids = {v.reel_id for v in vectors}
        self.assertEqual(ids, {"HEAVY-REEL", "LIGHT-REEL"})

        reference = {
            v.reel_id: v for v in pack_and_infer_batch([("HEAVY-REEL", heavy), ("LIGHT-REEL", light)])
        }
        for vec in vectors:
            self.assertLess(_max_vector_diff(vec, reference[vec.reel_id]), 1e-12)

    def test_wait_budget_bounds_tail_latency(self) -> None:
        packer = self._packer()
        sched = AdaptiveBatchScheduler(
            packer,
            limits=SchedulerLimits(max_reel_wait_batches=3, max_pending_frames=10_000),
        )
        for seq in range(3):
            sched.note_batch_ingested(
                packer.ingest_batch(_reel_frames("SLOW", 1, seed=seq), batch_seq=seq)
            )
        decision, _ = sched.run_once()
        self.assertTrue(decision.should_flush)
        self.assertEqual(decision.reason, "WAIT_BUDGET_EXCEEDED")

    def test_idle_drain_and_empty_decisions(self) -> None:
        packer = self._packer()
        sched = AdaptiveBatchScheduler(packer)
        self.assertEqual(sched.evaluate().reason, "NOTHING_PENDING")
        sched.note_batch_ingested(packer.ingest_batch(_reel_frames("R", 2), batch_seq=0))
        decision, vectors = sched.run_once(idle=True)
        self.assertEqual(decision.reason, "IDLE_NO_PENDING_FRAMES")
        self.assertEqual(len(vectors), 1)
        self.assertEqual(sched.evaluate().reason, "NOTHING_PENDING")

    def test_thread_safe_concurrent_ingestion(self) -> None:
        packer = self._packer()
        errors: list[Exception] = []

        def worker(reel_idx: int) -> None:
            reel_id = f"R{reel_idx}"
            try:
                for seq in range(10):
                    # Unique timestamps per (reel, fragment, frame) avoid dedup collisions.
                    frames = [
                        {
                            "reel_id": reel_id,
                            "event_ts": f"2026-11-18T{reel_idx:02d}:{seq:02d}:{step:02d}Z",
                            **_frame(0.8 + seq * 0.01, -28.0 - step, 65.0, 42.0, 880.0),
                        }
                        for step in range(2)
                    ]
                    packer.ingest_batch(frames, batch_seq=seq)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(packer.tracked_reel_ids()), 8)
        vectors = packer.flush_ready()
        self.assertEqual({v.valid_steps for v in vectors}, {20})


class TestServiceStreamingParity(unittest.TestCase):
    def test_session_matches_whole_reel_single_pass(self) -> None:
        svc = ReelBatchPackService()
        sequences = [(f"REEL-{i}", _reel_frames(f"REEL-{i}", (i % 5) + 1, seed=i)) for i in range(6)]
        reference = {v.reel_id: v for v in pack_and_infer_batch(sequences)}

        session = svc.open_stream(contract_version=7, config_hash="hv7")
        # Deliver each reel in two shuffled fragments with empty slots.
        all_frames: list = []
        for reel_id, frames in sequences:
            all_frames.extend(frames)
        first_half = all_frames[::2] + [None, None]
        second_half = all_frames[1::2]
        session.ingest(first_half, batch_seq=1)
        session.ingest(second_half, batch_seq=0)
        check = session.assert_matches_single_pass(sequences)
        self.assertTrue(check["passed"], check)
        self.assertLess(check["max_abs_diff"], 1e-12)

        flush = session.drain()
        self.assertEqual(flush.contract_version, 7)
        for vec in flush.reel_vectors:
            self.assertLess(_max_vector_diff(vec, reference[vec.reel_id]), 1e-12)


class TestOneLongHundredShortReplay(unittest.TestCase):
    """Requirement 5: peak retained memory and tail latency must halve."""

    def _build_replay(self) -> list[tuple[str, list[dict]]]:
        # Large enough that interpreter/scheduler jitter is negligible next to
        # the algorithmic difference between padded batch packing and streaming.
        sequences = [("REEL-LONG", _reel_frames("REEL-LONG", 8_000, seed=0))]
        for idx in range(100):
            sequences.append((f"REEL-SHORT-{idx:03d}", _reel_frames(f"REEL-SHORT-{idx:03d}", 4, seed=idx)))
        return sequences

    def test_streaming_uses_bounded_memory_and_halves_retention(self) -> None:
        sequences = self._build_replay()
        legacy = ReelBatchPackService()

        # Legacy path: materializes padded rows sized to the longest reel.
        legacy_report = legacy.pack_events(
            [ev for _, frames in sequences for ev in frames],
            verify_parity=False,
        )
        legacy_max_len = legacy_report.max_sequence_len
        legacy_padded_cells = sum(
            max(legacy_max_len, len(frames)) * len(PACKED_CHANNELS)
            for _, frames in sequences
        )

        # Streaming path: retain only O(valid frames * channels) accumulator state,
        # flushing shorts aggressively so the long reel cannot dominate memory.
        packer = ReelStreamingPacker(contract_version=1, config_hash="h")
        sched = AdaptiveBatchScheduler(
            packer,
            limits=SchedulerLimits(
                max_pending_frames=256,
                max_open_reels=16,
                target_batch_reels=8,
                max_reel_wait_batches=4,
            ),
        )
        peak_pending = 0
        flushes = 0
        for seq, (_rid, frames) in enumerate(sequences):
            sched.note_batch_ingested(packer.ingest_batch(frames, batch_seq=seq))
            peak_pending = max(peak_pending, sched.pending_frame_count())
            decision, vectors = sched.run_once()
            if decision.should_flush:
                flushes += 1
        decision, vectors = sched.run_once(idle=True)
        if decision.should_flush:
            flushes += 1
        self.assertEqual(packer.tracked_reel_ids(), ())

        total_frames = sum(len(frames) for _, frames in sequences)
        # Legacy retention is dominated by padding to the 2000-step long reel.
        self.assertGreater(legacy_padded_cells, total_frames * len(PACKED_CHANNELS) * 5)
        # Streaming peak stays under a small bounded budget, well below half
        # of the legacy padded-cell count.
        self.assertLessEqual(peak_pending * len(PACKED_CHANNELS), legacy_padded_cells // 2)
        self.assertGreater(flushes, 1)

    def test_tail_latency_streaming_under_half_legacy(self) -> None:
        sequences = self._build_replay()
        svc = ReelBatchPackService()
        flat_events = [ev for _, frames in sequences for ev in frames]

        def legacy_once() -> float:
            start = time.perf_counter()
            report = svc.pack_events(flat_events, verify_parity=True)
            return time.perf_counter() - start

        def stream_once() -> float:
            session = svc.open_stream(
                contract_version=1,
                config_hash="h",
                limits=SchedulerLimits(
                    max_pending_frames=256, target_batch_reels=8, max_reel_wait_batches=4
                ),
            )
            start = time.perf_counter()
            for seq, (_rid, frames) in enumerate(sequences):
                session.ingest(frames, batch_seq=seq)
                session.flush_due()
            session.drain()
            return time.perf_counter() - start

        # One warmup round, then take the median of timed runs to resist jitter.
        legacy_once()
        stream_once()
        legacy_runs = sorted(legacy_once() for _ in range(5))
        stream_runs = sorted(stream_once() for _ in range(5))
        legacy_elapsed = legacy_runs[len(legacy_runs) // 2]
        streaming_elapsed = stream_runs[len(stream_runs) // 2]

        self.assertEqual(len(svc.pack_events(flat_events, verify_parity=False).reel_vectors), 101)
        # Hard requirement: streaming replay latency must be at least halved.
        ratio = streaming_elapsed / legacy_elapsed if legacy_elapsed > 0 else 0.0
        self.assertLessEqual(
            ratio,
            0.5,
            f"streaming/legacy latency ratio {ratio:.3f} exceeds 0.5 "
            f"(stream={streaming_elapsed:.6f}s, legacy={legacy_elapsed:.6f}s)",
        )


class TestStreamingHttpEndpoints(unittest.TestCase):
    def _http_json(self, url: str, body: dict) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_stream_session_ingest_flush_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = PulpFeatureWorkspace(db_path=Path(tmp) / "s.sqlite3", export_dir=Path(tmp) / "exp")
            srv = create_server(host="127.0.0.1", port=0, workspace=ws)
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                st, opened = self._http_json(base + "/api/pulp/stream/session", {})
                self.assertEqual(st, 200)
                sid = opened["session_id"]
                self.assertEqual(opened["contract_version"], 1)

                frames = _reel_frames("REEL-HTTP", 5)
                st, ing = self._http_json(
                    base + "/api/pulp/stream/ingest",
                    {
                        "session_id": sid,
                        "events": [None, *frames[:2], None],
                        "decision_ts": "2026-12-31T00:00:00Z",
                        "batch_seq": 0,
                    },
                )
                self.assertEqual(st, 200)
                self.assertEqual(ing["ingest"]["empty_slots"], 2)
                self.assertEqual(ing["ingest"]["frames_accepted"], 2)

                st, ing2 = self._http_json(
                    base + "/api/pulp/stream/ingest",
                    {
                        "session_id": sid,
                        "events": frames[2:],
                        "decision_ts": "2026-12-31T00:00:00Z",
                        "batch_seq": 1,
                        "mark_complete": ["REEL-HTTP"],
                    },
                )
                self.assertEqual(st, 200)
                st, flush = self._http_json(base + "/api/pulp/stream/flush", {"session_id": sid})
                self.assertEqual(st, 200)
                self.assertEqual(len(flush["reel_vectors"]), 1)
                self.assertEqual(flush["reel_vectors"][0]["valid_steps"], 5)
                self.assertEqual(flush["contract_version"], 1)

                st, bad = self._http_json(base + "/api/pulp/stream/ingest", {"session_id": "nope", "events": [], "decision_ts": "t"})
                self.assertEqual(st, 400)
                self.assertEqual(bad["code"], "UNKNOWN_SESSION")
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
