"""Dense answer-free segment captions, the finest episodic layer.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from readfirst.memory.builders.fine_captions import (
    BUILDER_POLICY_HASH as CAPTION_BUILDER_POLICY_HASH,
)
from readfirst.memory.bank import _FullMemoryIndex, _record_id
from readfirst.memory.semantic import (
    BUILDER_POLICY_HASH as W11_BUILDER_POLICY_HASH,
    SemanticMemoryFactory,
    builder_profile_hash as w11_builder_profile_hash,
)
from readfirst.memory.multimodal_events import _compose_visual_event_slots


BUILDER_POLICY = {
    "name": "w14_dense_minimax_multimodal_segment_memory_builder_v1",
    "parent_builder_policy_hash": W11_BUILDER_POLICY_HASH,
    "caption_builder_policy_hash": CAPTION_BUILDER_POLICY_HASH,
    "answer_free": True,
    "retrieval_backend": "cpu_bm25_full_bank",
    "sparse_retrieval_implementation": "exact_inverted_bm25_v1",
    "embedding_or_vector_retrieval": False,
    "dense_caption_contract": "minimax_multiframe_plus_overlapping_asr",
    "caption_interval": "declared_by_builder_profile",
    "event_construction": "dense_caption_plus_overlapping_finest_episodic_text",
    "question_conditioned_preprocessing": False,
    "common_tool_protocol": [
        "search_episodic",
        "search_semantic",
        "inspect_visual",
        "zoom",
    ],
}
BUILDER_POLICY_HASH = hashlib.sha256(
    json.dumps(BUILDER_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


def builder_profile_hash(profile: dict[str, Any]) -> str:
    interval = float(profile.get("visual_memory_interval_seconds") or 10.0)
    if interval <= 0:
        raise ValueError("visual_memory_interval_seconds must be positive")
    return hashlib.sha256(
        json.dumps(
            {
                "builder_policy_hash": BUILDER_POLICY_HASH,
                "w11_source_bound_profile_hash": w11_builder_profile_hash(profile),
                "visual_memory_interval_seconds": interval,
            },
            ensure_ascii=True,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _validate_dense_caption_source(
    root_value: str, stream_key: str, expected_interval: float | None = None
) -> None:
    if not root_value:
        return
    path = Path(root_value) / f"{stream_key}.json"
    if not path.exists():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload.get("config") or {}
    required = {
        "builder_policy_hash": CAPTION_BUILDER_POLICY_HASH,
        "model_backend": "minimax",
        "answer_free": True,
        "question_conditioned": False,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"invalid W-14 dense caption source {path}: {key}")
    if expected_interval is not None and float(config.get("segment_seconds") or 0.0) != float(
        expected_interval
    ):
        raise ValueError(f"invalid W-14 dense caption source {path}: segment_seconds")


def _normalize_visual_intervals(
    records: list[dict[str, Any]], interval: float
) -> list[dict[str, Any]]:
    radius = interval / 2.0
    normalized = []
    for source in records:
        record = dict(source)
        if record.get("source") == "neutral_visual_memory":
            timestamp = max(0.0, float(record["end"]) - 30.0)
            record.update(
                {
                    "start": max(0.0, timestamp - radius),
                    "end": timestamp + radius,
                    "local_start": max(0.0, timestamp - radius),
                    "local_end": timestamp + radius,
                    "scale": f"{interval:g}sec",
                }
            )
            record["memory_id"] = _record_id(record)
        normalized.append(record)
    return normalized


class DenseSegmentMemoryFactory(SemanticMemoryFactory):
    def __init__(self, profile: dict[str, Any], resolver) -> None:
        super().__init__(profile, resolver)
        self.profile_hash = builder_profile_hash(self.profile)

    def _compile(self, stream_key: str) -> _FullMemoryIndex:
        interval = float(self.profile.get("visual_memory_interval_seconds") or 10.0)
        _validate_dense_caption_source(
            str(self.profile.get("visual_memory_dir") or ""), stream_key, interval
        )
        bank = super()._compile(stream_key)
        normalized = _normalize_visual_intervals(bank.records, interval)
        return _FullMemoryIndex(_compose_visual_event_slots(normalized))

    def coverage(self) -> dict[str, Any]:
        value = super().coverage()
        value["builder_profile_hash"] = self.profile_hash
        value["builder_policy_hash"] = BUILDER_POLICY_HASH
        return value


__all__ = [
    "BUILDER_POLICY",
    "BUILDER_POLICY_HASH",
    "DenseSegmentMemoryFactory",
    "_normalize_visual_intervals",
    "_validate_dense_caption_source",
    "builder_profile_hash",
]
