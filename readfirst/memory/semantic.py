"""Stored answer-free semantic memory.

Statements about people, relations and habits, which carry what recurs
across a recording rather than what lives at one timestamp.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from readfirst.memory.bank import _FullMemoryIndex, _record_id
from readfirst.memory.event_slots import (
    BUILDER_POLICY_HASH as W9_BUILDER_POLICY_HASH,
    EventSlotMemoryFactory,
    builder_profile_hash as w9_builder_profile_hash,
)


BUILDER_POLICY = {
    "name": "w11_answer_free_stored_semantic_memory_builder_v1",
    "parent_builder_policy_hash": W9_BUILDER_POLICY_HASH,
    "answer_free": True,
    "retrieval_backend": "cpu_bm25_full_bank",
    "embedding_or_vector_retrieval": False,
    "semantic_source": "timestamped_minimax_extraction_from_w9_event_slots",
    "semantic_visibility": "available_only_after_supporting_window_ends",
    "semantic_contract": "one_supported_subject_predicate_object_fact_per_record",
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def builder_profile_hash(profile: dict[str, Any]) -> str:
    semantic_root = str(profile.get("semantic_memory_dir") or "")
    semantic_files = []
    if semantic_root:
        root = Path(semantic_root)
        fixed_subject = str(profile.get("subject") or "").strip()
        semantic_files = (
            [root / f"{fixed_subject}.json"]
            if fixed_subject and (root / f"{fixed_subject}.json").exists()
            else sorted(root.glob("*.json")) if not fixed_subject else []
        )
    payload = {
        "builder_policy_hash": BUILDER_POLICY_HASH,
        "w9_source_bound_profile_hash": w9_builder_profile_hash(profile),
        "semantic_sources": {
            str(path.resolve()): _sha256_file(path) for path in semantic_files
        },
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=True, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _load_semantic_records(root_value: str, subject: str) -> list[dict[str, Any]]:
    if not root_value:
        return []
    path = Path(root_value) / f"{subject}.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload.get("config") or {}
    required = {
        "model_backend": "minimax",
        "answer_free": True,
        "question_conditioned": False,
        "subject": subject,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"invalid W-11 semantic source {path}: {key}")

    records = []
    for group in payload.get("results") or []:
        if not isinstance(group, dict) or group.get("error"):
            continue
        available_at = float(group.get("end") or group.get("start") or 0.0)
        local_available_at = float(
            group.get("local_end") or group.get("local_start") or 0.0
        )
        for fact in group.get("facts") or []:
            if not isinstance(fact, dict):
                continue
            subject_text = str(fact.get("subject") or "").strip()
            predicate = str(fact.get("predicate") or "").strip()
            object_text = str(fact.get("object") or "").strip()
            kind = str(fact.get("kind") or "").strip()
            evidence = [
                int(index)
                for index in fact.get("evidence") or []
                if isinstance(index, int)
            ]
            if not subject_text or not predicate or not object_text or not evidence:
                continue
            record = {
                "memory_type": "semantic",
                "stream_id": str(group.get("stream_id") or subject),
                "start": available_at,
                "end": available_at,
                "local_start": local_available_at,
                "local_end": local_available_at,
                "date": str(group.get("date") or ""),
                "text": (
                    f"{subject_text} | {predicate} | {object_text}. "
                    f"Semantic kind: {kind}."
                ),
                "source": "minimax_answer_free_semantic_fact",
                "scale": "5min_semantic",
                "media_path": "",
                "support_group_id": str(group.get("group_id") or ""),
                "support_memory_ids": list(group.get("source_memory_ids") or []),
                "support_event_indices": evidence,
            }
            record["memory_id"] = _record_id(record)
            records.append(record)
    return records


class SemanticMemoryFactory(EventSlotMemoryFactory):
    def __init__(self, profile: dict[str, Any], resolver) -> None:
        super().__init__(profile, resolver)
        self.profile_hash = builder_profile_hash(self.profile)

    def _compile(self, stream_key: str) -> _FullMemoryIndex:
        bank = super()._compile(stream_key)
        semantic = _load_semantic_records(
            str(self.profile.get("semantic_memory_dir") or ""), stream_key
        )
        if not semantic:
            return bank
        return _FullMemoryIndex([*bank.records, *semantic])

    def coverage(self) -> dict[str, Any]:
        value = super().coverage()
        value["builder_profile_hash"] = self.profile_hash
        value["builder_policy_hash"] = BUILDER_POLICY_HASH
        return value


__all__ = [
    "BUILDER_POLICY",
    "BUILDER_POLICY_HASH",
    "SemanticMemoryFactory",
    "_load_semantic_records",
    "builder_profile_hash",
]
