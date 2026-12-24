"""Expose the immediate event context around a selected anchor.

Restores what a window boundary cut in half.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

from readfirst.memory.log import egolife_query_key
from readfirst.memory.bank import _SCALE_SECONDS
from readfirst.reader.relation_excerpts import (
    CORE_POLICY as W33_CORE_POLICY,
    CORE_POLICY_HASH as W33_CORE_POLICY_HASH,
    RERANK_CAPTION_BUDGET,
    RelationExcerptToolkit,
    RelationExcerptMemoryFactory,
    relation_complete_excerpt,
)
from readfirst.reader.relation_preserving import split_relation_query


RERANK_NEIGHBOR_EXCERPT_BUDGET = 280
RESULT_NEIGHBOR_EXCERPT_BUDGET = 480


class TemporalNeighbourToolkit(RelationExcerptToolkit):
    """Add answer-free previous/next context without widening the visual anchor."""

    protocol_version = "w34-common-memory-toolkit-temporal-neighborhood-v1"

    @staticmethod
    def _scale_seconds(record: dict[str, Any]) -> float:
        return float(_SCALE_SECONDS.get(str(record.get("scale") or ""), float("inf")))

    def _temporal_neighbors(
        self, record: dict[str, Any]
    ) -> list[tuple[str, dict[str, Any]]]:
        stream_id = str(record.get("stream_id") or "")
        visible = [
            item
            for item in self._bank.by_type["episodic"]
            if str(item.get("stream_id") or "") == stream_id and self._visible(item)
        ]
        finite_scales = [self._scale_seconds(item) for item in visible]
        finite_scales = [value for value in finite_scales if value != float("inf")]
        if not finite_scales or self._scale_seconds(record) != min(finite_scales):
            return []

        fine = [
            item
            for item in visible
            if self._scale_seconds(item) == min(finite_scales)
            and str(item.get("memory_id") or "") != str(record.get("memory_id") or "")
        ]
        start = float(record["start"])
        end = float(record["end"])
        previous = [item for item in fine if float(item["end"]) <= start]
        following = [item for item in fine if float(item["start"]) >= end]

        output: list[tuple[str, dict[str, Any]]] = []
        if previous:
            output.append(
                (
                    "previous",
                    max(
                        previous,
                        key=lambda item: (
                            float(item["end"]),
                            float(item["start"]),
                            str(item["memory_id"]),
                        ),
                    ),
                )
            )
        if following:
            output.append(
                (
                    "next",
                    min(
                        following,
                        key=lambda item: (
                            float(item["start"]),
                            float(item["end"]),
                            str(item["memory_id"]),
                        ),
                    ),
                )
            )
        return output

    @staticmethod
    def _labeled_event(
        relation: str,
        record: dict[str, Any],
        focus: str,
        question: str,
        limit: int,
    ) -> str:
        excerpt = relation_complete_excerpt(
            str(record.get("text") or ""), focus, question, limit=limit
        )
        return (
            f"[{relation.upper()} EVENT {float(record['start']):.3f}-"
            f"{float(record['end']):.3f}] {excerpt}"
        )

    def _candidate_with_neighborhood(
        self, record: dict[str, Any], focus: str, question: str
    ) -> dict[str, Any]:
        neighbors = self._temporal_neighbors(record)
        if not neighbors:
            return record

        context = {
            relation: self._labeled_event(
                relation,
                item,
                focus,
                question,
                RERANK_NEIGHBOR_EXCERPT_BUDGET,
            )
            for relation, item in neighbors
        }
        labels_and_context = sum(len(value) for value in context.values())
        separators = 2 * len(context)
        anchor_prefix = (
            f"[CURRENT EVENT {float(record['start']):.3f}-"
            f"{float(record['end']):.3f}] "
        )
        anchor_budget = max(
            1,
            RERANK_CAPTION_BUDGET
            - labels_and_context
            - separators
            - len(anchor_prefix),
        )
        anchor = anchor_prefix + relation_complete_excerpt(
            str(record.get("text") or ""),
            focus,
            question,
            limit=anchor_budget,
        )
        sections = []
        if "previous" in context:
            sections.append(context["previous"])
        sections.append(anchor)
        if "next" in context:
            sections.append(context["next"])

        value = dict(record)
        value["text"] = "\n\n".join(sections)[:RERANK_CAPTION_BUDGET]
        return value

    def _episodic_rerank_prompt(
        self, query: str, candidates: list[dict[str, Any]], limit: int
    ) -> str:
        focus, question = split_relation_query(query)
        contextualized = [
            self._candidate_with_neighborhood(record, focus, question)
            for record in candidates
        ]
        return super()._episodic_rerank_prompt(query, contextualized, limit)

    def search(self, kind: str, query: str, *, limit: int) -> dict[str, Any]:
        result = super().search(kind, query, limit=limit)
        if kind != "episodic" or result.get("status") != "ok":
            return result

        focus, question = split_relation_query(query)
        by_id = {
            str(record["memory_id"]): record
            for record in self._bank.by_type["episodic"]
        }
        selected_ids = {
            str(item.get("evidence_id") or "") for item in result.get("evidence") or []
        }
        attached_ids: set[str] = set()
        context_count = 0
        for evidence in result.get("evidence") or []:
            anchor = by_id.get(str(evidence.get("evidence_id") or ""))
            if anchor is None:
                continue
            context = []
            for relation, neighbor in self._temporal_neighbors(anchor):
                neighbor_id = str(neighbor["memory_id"])
                if neighbor_id in selected_ids or neighbor_id in attached_ids:
                    continue
                context.append(
                    {
                        "relation": relation,
                        "evidence_id": neighbor_id,
                        "start": float(neighbor["start"]),
                        "end": float(neighbor["end"]),
                        "scale": str(neighbor["scale"]),
                        "source": str(neighbor["source"]),
                        "text": relation_complete_excerpt(
                            str(neighbor.get("text") or ""),
                            focus,
                            question,
                            limit=RESULT_NEIGHBOR_EXCERPT_BUDGET,
                        ),
                    }
                )
                attached_ids.add(neighbor_id)
            if context:
                evidence["temporal_context"] = context
                context_count += len(context)
        self._stats["episodic_temporal_context_items"] += context_count
        return result


class TemporalNeighbourMemoryFactory(RelationExcerptMemoryFactory):
    def toolkit(self, row: dict[str, Any]) -> TemporalNeighbourToolkit:
        stream_key = self._stream_key(row)
        before_key = None
        if str(self.profile.get("query_time_policy") or "none") == "memory_before_query_time":
            before_key = egolife_query_key(row)
        return TemporalNeighbourToolkit(self._bank(stream_key), self.resolver, before_key=before_key)


CORE_POLICY = deepcopy(W33_CORE_POLICY)
CORE_POLICY.update(
    {
        "name": "w34_worldmm_standard_temporal_neighborhood_retrieval_aris_v1",
        "parent_core_policy_hash": W33_CORE_POLICY_HASH,
        "opaque_toolkit_protocol": TemporalNeighbourToolkit.protocol_version,
        "episodic_query_policy": {
            **W33_CORE_POLICY["episodic_query_policy"],
            "fine_event_temporal_context": (
                "immediate_visible_previous_and_next_events_from_the_same_stream"
            ),
            "rerank_temporal_context": "previous_current_next_inside_existing_caption_budget",
            "result_temporal_context": "independently_citable_answer_free_evidence_ids",
            "visual_anchor_policy": "selected_anchor_interval_is_not_widened_by_context",
            "dataset_branches": False,
            "numeric_acceptance_thresholds": {},
        },
    }
)
CORE_POLICY_HASH = hashlib.sha256(
    json.dumps(CORE_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


__all__ = [
    "CORE_POLICY",
    "CORE_POLICY_HASH",
    "RESULT_NEIGHBOR_EXCERPT_BUDGET",
    "RERANK_NEIGHBOR_EXCERPT_BUDGET",
    "TemporalNeighbourToolkit",
    "TemporalNeighbourMemoryFactory",
]
