"""Answer-free multimodal event-slot builder.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from typing import Any

from readfirst.memory.bank import _FullMemoryIndex, _record_id
from readfirst.memory.time_projection import (
    BUILDER_POLICY_HASH as W3_BUILDER_POLICY_HASH,
    TimeProjectedMemoryFactory,
    builder_profile_hash as w3_builder_profile_hash,
)


BUILDER_POLICY = {
    "name": "w9_answer_free_composed_event_slot_builder_v1",
    "parent_builder_policy_hash": W3_BUILDER_POLICY_HASH,
    "answer_free": True,
    "retrieval_backend": "cpu_bm25_full_bank",
    "embedding_or_vector_retrieval": False,
    "event_slot_key": "stream_and_timestamp",
    "event_slot_channels": ["dialogue", "visual_event"],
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
    return hashlib.sha256(
        json.dumps(
            {
                "builder_policy_hash": BUILDER_POLICY_HASH,
                "w3_source_bound_profile_hash": w3_builder_profile_hash(profile),
            },
            ensure_ascii=True,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _compose_fine_event_slots(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    retained = []
    for record in records:
        if record.get("memory_type") == "episodic" and record.get("scale") == "30sec":
            groups[(str(record["stream_id"]), float(record["start"]))].append(record)
        else:
            retained.append(record)

    for (_, _), items in sorted(groups.items(), key=lambda item: item[0]):
        first = items[0]
        dialogue = " ".join(
            str(item.get("text") or "").strip()
            for item in items
            if item.get("source") == "transcript" and str(item.get("text") or "").strip()
        )
        visual_event = " ".join(
            str(item.get("text") or "").strip()
            for item in items
            if item.get("source") == "dense_caption" and str(item.get("text") or "").strip()
        )
        other = " ".join(
            str(item.get("text") or "").strip()
            for item in items
            if item.get("source") not in {"transcript", "dense_caption"}
            and str(item.get("text") or "").strip()
        )
        sections = []
        if dialogue:
            sections.append(f"Dialogue: {dialogue}")
        if visual_event:
            sections.append(f"Visual event: {visual_event}")
        if other:
            sections.append(f"Other event evidence: {other}")
        record = {
            "memory_type": "episodic",
            "stream_id": str(first["stream_id"]),
            "start": min(float(item["start"]) for item in items),
            "end": max(float(item["end"]) for item in items),
            "local_start": min(float(item["local_start"]) for item in items),
            "local_end": max(float(item["local_end"]) for item in items),
            "date": str(first.get("date") or ""),
            "text": "\n".join(sections),
            "source": "answer_free_multimodal_event",
            "scale": "30sec",
            "media_path": next(
                (str(item.get("media_path") or "") for item in items if item.get("media_path")),
                "",
            ),
        }
        record["memory_id"] = _record_id(record)
        retained.append(record)
    return retained


class EventSlotMemoryFactory(TimeProjectedMemoryFactory):
    def __init__(self, profile: dict[str, Any], resolver) -> None:
        super().__init__(profile, resolver)
        self.profile_hash = builder_profile_hash(self.profile)

    def _compile(self, stream_key: str) -> _FullMemoryIndex:
        bank = super()._compile(stream_key)
        if self.profile.get("builder_kind") != "ego_srt":
            return bank
        return _FullMemoryIndex(_compose_fine_event_slots(bank.records))

    def coverage(self) -> dict[str, Any]:
        value = super().coverage()
        value["builder_profile_hash"] = self.profile_hash
        value["builder_policy_hash"] = BUILDER_POLICY_HASH
        return value


__all__ = [
    "BUILDER_POLICY",
    "BUILDER_POLICY_HASH",
    "EventSlotMemoryFactory",
    "builder_profile_hash",
]
