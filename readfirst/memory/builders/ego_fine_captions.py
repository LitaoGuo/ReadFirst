"""The policy the builder for the 30-second egocentric captions runs with, and its hash.
"""
from __future__ import annotations

import json
import hashlib


SYSTEM_RULES = """Normalize independent 30-second egocentric event notes into concise answer-free memory.

For each requested event, merge bilingual duplicates and redundant descriptions into one factual English first-person caption from the camera wearer's perspective. Preserve named speakers, direct speech that matters, visible actions, objects, tools, locations, interactions, event order, and explicit person-event relations. Keep different people distinct. Do not invent identity, intent, frequency, causality, or events. Do not answer any question and do not recommend an answer choice.

Return one JSON array and no markdown. Each object must be exactly:
{"id":"E000001","caption":"concise first-person event caption"}"""

BUILDER_POLICY = {
    "name": "w20_minimax_answer_free_egocentric_30sec_normalizer_v1",
    "answer_free": True,
    "question_conditioned": False,
    "qa_annotations_opened": False,
    "model_backend": "minimax",
    "source": "w9_composed_30sec_dialogue_visual_events",
    "output_language": "english",
    "perspective": "camera_wearer_first_person",
    "events_per_call": 8,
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
