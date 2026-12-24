"""Preserve the question's original terms alongside the expanded query.

Reranking then sees what was asked and not only what was matched.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

from readfirst.memory.log import egolife_query_key
from readfirst.reader.relation_preserving import (
    CORE_POLICY as W31_CORE_POLICY,
    CORE_POLICY_HASH as W31_CORE_POLICY_HASH,
    RelationPreservingToolkit,
    RelationPreservingMemoryFactory,
    split_relation_query,
)


class DualQueryToolkit(RelationPreservingToolkit):
    protocol_version = "w32-common-memory-toolkit-dual-query-relation-retrieval-v1"

    def _episodic_candidates(
        self, query: str
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        focus, question = split_relation_query(query)
        focus_candidates, focus_scores = super()._episodic_candidates(focus)
        if not question or question.casefold() == focus.casefold():
            return focus_candidates, focus_scores

        question_candidates, question_scores = super()._episodic_candidates(question)
        merged: dict[str, dict[str, Any]] = {}
        for record in [*focus_candidates, *question_candidates]:
            merged.setdefault(str(record["memory_id"]), record)
        scores = {
            memory_id: max(
                float(focus_scores.get(memory_id, 0.0)),
                float(question_scores.get(memory_id, 0.0)),
            )
            for memory_id in merged
        }
        return list(merged.values()), scores


class DualQueryMemoryFactory(RelationPreservingMemoryFactory):
    def toolkit(self, row: dict[str, Any]) -> DualQueryToolkit:
        stream_key = self._stream_key(row)
        before_key = None
        if str(self.profile.get("query_time_policy") or "none") == "memory_before_query_time":
            before_key = egolife_query_key(row)
        return DualQueryToolkit(self._bank(stream_key), self.resolver, before_key=before_key)


CORE_POLICY = deepcopy(W31_CORE_POLICY)
CORE_POLICY.update(
    {
        "name": "w32_worldmm_standard_dual_query_relation_retrieval_aris_v1",
        "parent_core_policy_hash": W31_CORE_POLICY_HASH,
        "opaque_toolkit_protocol": DualQueryToolkit.protocol_version,
        "episodic_query_policy": {
            **W31_CORE_POLICY["episodic_query_policy"],
            "cpu_candidate_generation": (
                "per_scale_bm25_union_of_agent_focus_and_original_question"
            ),
            "candidate_union": "stable_memory_id_deduplication_before_minimax_rerank",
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
    "DualQueryToolkit",
    "DualQueryMemoryFactory",
]
