"""Project requested time ranges into local media coordinates.

The projection is representation-independent: an exact requested range
resolves to the same frames whatever built the records underneath it.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from readfirst.memory.log import egolife_query_key
from readfirst.memory.bank import (
    BUILDER_POLICY_HASH as W2_BUILDER_POLICY_HASH,
    BankToolkit,
    BankMemoryFactory,
    builder_profile_hash as w2_builder_profile_hash,
)


BUILDER_POLICY = {
    "name": "w3_worldmm_scale_full_memory_builder_v1",
    "parent_builder_policy_hash": W2_BUILDER_POLICY_HASH,
    "answer_free": True,
    "retrieval_backend": "cpu_bm25_full_bank",
    "embedding_or_vector_retrieval": False,
    "exact_range_projection": "memory_coordinates_to_local_media_coordinates",
    "semantic_fallback_source": "cited_answer_free_episodic_records",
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
                "w2_source_bound_profile_hash": w2_builder_profile_hash(profile),
            },
            ensure_ascii=True,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


class TimeProjectedToolkit(BankToolkit):
    protocol_version = "w3-common-memory-toolkit-v1"

    def availability(self) -> dict[str, int]:
        counts = super().availability()
        if counts["semantic"] <= 0 and counts["episodic"] > 0:
            counts["semantic"] = counts["episodic"]
        return counts

    @staticmethod
    def _project_requested_range(
        record: dict[str, Any], start: float | None, end: float | None
    ) -> tuple[float, float, float, float]:
        external_start = float(record["start"])
        external_end = float(record["end"])
        local_start = float(record["local_start"])
        local_end = float(record["local_end"])
        if start is None:
            return external_start, external_end, local_start, local_end
        requested_end = float(end) if end is not None and end > start else float(start) + 1.0
        selected_start = max(external_start, float(start))
        selected_end = min(external_end, requested_end)
        if selected_end <= selected_start or external_end <= external_start:
            return external_start, external_end, local_start, local_end
        ratio_start = (selected_start - external_start) / (external_end - external_start)
        ratio_end = (selected_end - external_start) / (external_end - external_start)
        projected_start = local_start + ratio_start * (local_end - local_start)
        projected_end = local_start + ratio_end * (local_end - local_start)
        return selected_start, selected_end, projected_start, projected_end

    def _resolve_segment(
        self,
        record: dict[str, Any],
        score: float,
        *,
        requested_start: float | None,
        requested_end: float | None,
    ) -> dict[str, Any] | None:
        memory_start, memory_end, local_start, local_end = self._project_requested_range(
            record, requested_start, requested_end
        )
        card = {
            "stream_id": record["stream_id"],
            "start": local_start,
            "end": local_end,
            "text": record["text"],
            "retrieval_score": score,
        }
        resolved = self._resolver(card)
        if not resolved or not resolved.get("path"):
            return None
        segment = dict(resolved)
        segment["memory_start"] = memory_start
        segment["memory_end"] = memory_end
        segment["stream_id"] = str(record["stream_id"])
        segment["text"] = str(record["text"])
        segment["retrieval_score"] = float(score)
        return segment

    def visual_candidates(
        self,
        query: str,
        *,
        start: float | None,
        end: float | None,
        limit: int,
        mode: str,
    ) -> dict[str, Any]:
        query = str(query or "").strip()
        ranged = self._range_candidates(start, end, limit=max(limit * 3, 6))
        scored: list[tuple[dict[str, Any], float]] = [(record, 0.0) for record in ranged]
        if not scored:
            scored.extend(self._rank("visual", query, limit=limit, consume=True))
            episodic = self._rank(
                "episodic", query, limit=max(limit * 2, 4), consume=False, cross_scale=False
            )
            episodic.sort(
                key=lambda pair: (
                    {
                        "10sec": 10,
                        "30sec": 30,
                        "60sec": 60,
                        "3min": 180,
                        "10min": 600,
                        "1h": 3600,
                    }.get(str(pair[0]["scale"]), 10**9),
                    -pair[1],
                )
            )
            scored.extend(episodic[:limit])

        segments = []
        evidence = []
        used_paths: set[tuple[str, float, float]] = set()
        for record, score in scored:
            segment = self._resolve_segment(
                record,
                score,
                requested_start=start,
                requested_end=end,
            )
            if segment is None:
                continue
            token = (
                str(segment.get("path") or ""),
                float(segment.get("hit_start") or segment.get("start") or 0.0),
                float(segment.get("hit_end") or segment.get("end") or 0.0),
            )
            if token in used_paths:
                continue
            used_paths.add(token)
            segments.append(segment)
            evidence.append(self._evidence(record, score, query))
            if len(segments) >= limit:
                break
        self._stats[mode] += 1
        return {
            "status": "ok" if segments else "unavailable",
            "evidence": evidence,
            "segments": segments,
        }

    def semantic_context(self, query: str, *, limit: int) -> dict[str, Any]:
        ranked = self._rank(
            "episodic",
            str(query or "").strip(),
            limit=limit,
            consume=False,
            cross_scale=True,
        )
        self._stats["semantic_context"] += 1
        return {
            "status": "ok" if ranked else "unavailable",
            "evidence": [self._evidence(record, score, query) for record, score in ranked],
        }


class TimeProjectedMemoryFactory(BankMemoryFactory):
    def __init__(self, profile: dict[str, Any], resolver) -> None:
        super().__init__(profile, resolver)
        self.profile_hash = builder_profile_hash(self.profile)

    def toolkit(self, row: dict[str, Any]) -> TimeProjectedToolkit:
        stream_key = self._stream_key(row)
        before_key = None
        if str(self.profile.get("query_time_policy") or "none") == "memory_before_query_time":
            before_key = egolife_query_key(row)
        return TimeProjectedToolkit(self._bank(stream_key), self.resolver, before_key=before_key)

    def coverage(self) -> dict[str, Any]:
        value = super().coverage()
        value["builder_profile_hash"] = self.profile_hash
        value["builder_policy_hash"] = BUILDER_POLICY_HASH
        return value
