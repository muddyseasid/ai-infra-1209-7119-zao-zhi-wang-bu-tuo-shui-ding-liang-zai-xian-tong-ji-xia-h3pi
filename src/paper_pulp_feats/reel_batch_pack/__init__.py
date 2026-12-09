"""Batch-invariant reel feature packer with isolated single-reel masking.

Public surface
--------------
Stateless one-shot packing (backward compatible):
    ``pack_and_infer_batch``, ``verify_batch_invariance``,
    ``compute_reel_inference_vector``, ``ReelBatchPackService.pack_events``.

Stateful cross-batch streaming (new):
    ``ReelStreamingPacker``, ``StreamingPackSession``,
    ``AdaptiveBatchScheduler``, ``SchedulerLimits``.
"""

from .adaptive_scheduler import (
    REASON_ACCUMULATING,
    REASON_BATCH_FULL,
    REASON_IDLE_FLUSH,
    REASON_MEMORY_PRESSURE,
    REASON_NOTHING_PENDING,
    REASON_REEL_COMPLETE,
    REASON_WAIT_BUDGET,
    AdaptiveBatchScheduler,
    FlushDecision,
    SchedulerLimits,
)
from .batch_packer import (
    CHANNEL_REFERENCE_STATS,
    PACKED_CHANNELS,
    ReelInferenceVector,
    compute_reel_inference_vector,
    pack_and_infer_batch,
    verify_batch_invariance,
)
from .service import (
    BatchPackReport,
    ReelBatchPackService,
    ReelFrameSequence,
    StreamingFlushReport,
    StreamingPackSession,
    pack_reel_frames,
)
from .streaming_packer import (
    BatchIngestReport,
    ContractEpochError,
    ReelStreamingPacker,
    ReelStreamingState,
)

__all__ = [
    "AdaptiveBatchScheduler",
    "BatchIngestReport",
    "BatchPackReport",
    "CHANNEL_REFERENCE_STATS",
    "ContractEpochError",
    "FlushDecision",
    "PACKED_CHANNELS",
    "REASON_ACCUMULATING",
    "REASON_BATCH_FULL",
    "REASON_IDLE_FLUSH",
    "REASON_MEMORY_PRESSURE",
    "REASON_NOTHING_PENDING",
    "REASON_REEL_COMPLETE",
    "REASON_WAIT_BUDGET",
    "ReelBatchPackService",
    "ReelFrameSequence",
    "ReelInferenceVector",
    "ReelStreamingPacker",
    "ReelStreamingState",
    "SchedulerLimits",
    "StreamingFlushReport",
    "StreamingPackSession",
    "compute_reel_inference_vector",
    "pack_and_infer_batch",
    "pack_reel_frames",
    "verify_batch_invariance",
]
