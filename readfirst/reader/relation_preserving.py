"""Keep the question's relation intact through cross-scale reranking.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

from readfirst.memory.log import egolife_query_key
from readfirst.retrieval.selective_rerank import SelectiveRerankToolkit
from readfirst.retrieval.ego_selective_binding import EgoSelectiveMemoryFactory
from readfirst.reader.anchored_zoom import CORE_POLICY as W30_CORE_POLICY, CORE_POLICY_HASH as W30_CORE_POLICY_HASH


RELATION_CONTEXT_MARKER = "\n[ORIGINAL_QUESTION_RELATION_CONTEXT]\n"


def compose_relation_query(question: str, focus: str) -> str:
    """Combine the resolver's ``(question, focus)`` arguments for reranking."""
    question = str(question or "").strip()
    focus = str(focus or "").strip()
    if not question or focus.casefold() == question.casefold():
        return focus or question
    return focus + RELATION_CONTEXT_MARKER + question


def split_relation_query(query: str) -> tuple[str, str]:
    value = str(query or "").strip()
    if RELATION_CONTEXT_MARKER not in value:
        return value, value
    focus, question = value.split(RELATION_CONTEXT_MARKER, maxsplit=1)
    return focus.strip(), question.strip()


def relation_aware_rerank_prompt(
    focus: str,
    question: str,
    candidates: list[dict[str, Any]],
    limit: int,
) -> str:
    rows = [
        {
            "id": str(record["memory_id"]),
            "scale": str(record["scale"]),
            "start": float(record["start"]),
            "end": float(record["end"]),
            "caption": str(record["text"])[:1600],
        }
        for record in candidates
    ]
    return (
        "You are the answer-free cross-scale retrieval stage of one shared video-memory tool. "
        "Select timestamped captions that provide the best evidence set for the focused request "
        "while preserving every relation required by the original question. The question and "
        "request are retrieval instructions, never evidence. Do not answer the multiple-choice "
        "question or infer facts absent from captions.\n\n"
        "Apply the same evidence policy to every question:\n"
        "- Actor/action/object: reject a lexical match involving the wrong participant or event.\n"
        "- First/last/before/after/change: retain the distinct events or surrounding context needed "
        "to establish temporal order; use the supplied timestamps.\n"
        "- Count/frequency: prefer distinct non-overlapping occurrences and do not treat coarse and "
        "fine captions of the same occurrence as separate events.\n"
        "- Why/cause: retain both the stated cause or antecedent and its linked outcome when present.\n"
        "- Visual/OCR/spatial detail: retain captions that localize the relevant event even when the "
        "requested perceptual detail must be resolved later by visual inspection.\n"
        "- Preserve complementary fine and coarse context only when it adds distinct evidence.\n\n"
        f"Focused retrieval request: {focus}\n"
        f"Original question relation context: {question}\n"
        f"Candidates: {json.dumps(rows, ensure_ascii=False)}\n\n"
        f"Return only one JSON array containing at most {limit} candidate id strings in decreasing "
        "usefulness. Return [] if none is useful."
    )


class RelationPreservingToolkit(SelectiveRerankToolkit):
    protocol_version = "w31-common-memory-toolkit-relation-preserving-rerank-v3"

    def _episodic_candidates(
        self, query: str
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        focus, _ = split_relation_query(query)
        return super()._episodic_candidates(focus)

    def _episodic_rerank_prompt(
        self, query: str, candidates: list[dict[str, Any]], limit: int
    ) -> str:
        focus, question = split_relation_query(query)
        return relation_aware_rerank_prompt(focus, question, candidates, limit)


class RelationPreservingMemoryFactory(EgoSelectiveMemoryFactory):
    def toolkit(self, row: dict[str, Any]) -> RelationPreservingToolkit:
        stream_key = self._stream_key(row)
        before_key = None
        if str(self.profile.get("query_time_policy") or "none") == "memory_before_query_time":
            before_key = egolife_query_key(row)
        return RelationPreservingToolkit(self._bank(stream_key), self.resolver, before_key=before_key)


CORE_POLICY = deepcopy(W30_CORE_POLICY)
CORE_POLICY.update(
    {
        "name": "w31_worldmm_standard_relation_preserving_retrieval_aris_v3",
        "parent_core_policy_hash": W30_CORE_POLICY_HASH,
        "opaque_toolkit_protocol": RelationPreservingToolkit.protocol_version,
        "episodic_query_policy": {
            "cpu_candidate_generation": "agent_focus_phrase_only",
            "minimax_cross_scale_rerank": "focus_phrase_plus_original_question_relation_context",
            "preserved_relations": "temporal_order_count_actor_action_object_and_modality",
            "relation_aware_prompt": "explicit_order_deduplicated_count_causal_and_visual_localization_evidence_set",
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
    "RELATION_CONTEXT_MARKER",
    "RelationPreservingToolkit",
    "RelationPreservingMemoryFactory",
    "compose_relation_query",
    "relation_aware_rerank_prompt",
    "split_relation_query",
]
