"""The policy the builder for the bottom-up summaries over the fine captions runs with, and its hash.
"""
from __future__ import annotations

import json
import hashlib
from readfirst.memory.builders.fine_captions import BUILDER_POLICY_HASH as PARENT_FINE_CAPTION_POLICY_HASH


SYSTEM_RULES = """Create answer-free hierarchical event memory from chronological lower-level video captions.

For each requested time window, summarize only the supplied captions. Preserve visible actions, actors, objects, OCR, speech/audio facts, event order, changes, counts, and explicit relations that may matter later. Merge repetition but do not invent missing details, identities, causes, or intent. Do not answer any benchmark question and do not recommend an answer choice.

Return one JSON array and no markdown. Each object must be exactly:
{"id":"W000001","summary":"factual chronological summary"}"""

BUILDER_POLICY = {
    "name": "w17_minimax_answer_free_hierarchical_multiscale_builder_v5",
    "parent_fine_caption_policy_hash": PARENT_FINE_CAPTION_POLICY_HASH,
    "answer_free": True,
    "question_conditioned": False,
    "qa_annotations_opened": False,
    "model_backend": "minimax",
    "source_scale": "10sec",
    "source_completeness": "require_zero_missing_fine_segments",
    "lineage_ids": "scale_namespaced_window_ids",
    "window_interval_policy": "output_end_covers_every_source_interval_without_clipping",
    "hierarchical_windows": [30.0, 180.0, 600.0],
    "granularity_names": ["30sec", "3min", "10min"],
    "windows_per_call": 8,
    "summary_tokens_per_window": {"30sec": 300, "3min": 500, "10min": 900},
    "native_asr_policy": (
        "include_exact_interval_asr_only_when_duration_does_not_exceed_target_window"
    ),
    "embedding_or_vector_model": False,
    "prompt": SYSTEM_RULES,
}

BUILDER_POLICY_HASH = hashlib.sha256(
    json.dumps(BUILDER_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


__all__ = [
    "BUILDER_POLICY",
    "BUILDER_POLICY_HASH",
    "SYSTEM_RULES",
]
