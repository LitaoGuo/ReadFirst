"""The policy the builder for the egocentric summary hierarchy runs with, and its hash.
"""
from __future__ import annotations

import json
import hashlib
from readfirst.memory.builders.ego_fine_captions import BUILDER_POLICY_HASH as PARENT_FINE_CAPTION_POLICY_HASH


SYSTEM_RULES = """Create answer-free hierarchical first-person event memory from chronological lower-level egocentric captions.

For each requested window, summarize only its supplied captions. Preserve the camera wearer's key actions and decisions, named people and their actions, objects and tools, locations, speech, task progress, explicit relations, event order, and meaningful state changes. Merge repetition and bilingual duplicates. Keep facts chronological and grounded; do not invent identity, intent, cause, frequency, or missing events. Do not answer any question and do not recommend an answer choice.

Return one JSON array and no markdown. Each object must be exactly:
{"id":"W000001","summary":"factual chronological first-person summary"}"""

BUILDER_POLICY = {
    "name": "w21_minimax_answer_free_ego_hierarchical_multiscale_v3",
    "parent_fine_caption_policy_hash": PARENT_FINE_CAPTION_POLICY_HASH,
    "answer_free": True,
    "question_conditioned": False,
    "qa_annotations_opened": False,
    "model_backend": "minimax",
    "source_scale": "30sec",
    "hierarchical_windows": [180.0, 600.0, 3600.0],
    "granularity_names": ["3min", "10min", "1h"],
    "windows_per_call": 8,
    "summary_tokens_per_window": {"3min": 360, "10min": 600, "1h": 1000},
    "stream_boundary_policy": "never_merge_across_stream_or_day",
    "lineage_ids": "scale_namespaced_window_ids",
    "window_interval_policy": "output_end_covers_every_source_interval_without_clipping",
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
