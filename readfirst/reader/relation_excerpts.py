"""Expose relation-complete excerpts to the reranker.

A record is judged on a span that contains the relation, not on a fragment
of it.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from typing import Any

from readfirst.memory.index import sparse_tokens
from readfirst.memory.log import egolife_query_key
from readfirst.reader.relation_preserving import (
    relation_aware_rerank_prompt,
    split_relation_query,
)
from readfirst.reader.dual_query import (
    CORE_POLICY as W32_CORE_POLICY,
    CORE_POLICY_HASH as W32_CORE_POLICY_HASH,
    DualQueryToolkit,
    DualQueryMemoryFactory,
)


RERANK_CAPTION_BUDGET = 1600
_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


def _centered_clip(text: str, terms: set[str], limit: int) -> str:
    if len(text) <= limit:
        return text
    folded = text.casefold()
    positions = [folded.find(term.casefold()) for term in terms]
    positions = [position for position in positions if position >= 0]
    center = min(positions) if positions else len(text) // 2
    start = max(0, min(len(text) - limit, center - limit // 2))
    return text[start : start + limit].strip()


def relation_complete_excerpt(
    text: str,
    focus: str,
    question: str,
    *,
    limit: int = RERANK_CAPTION_BUDGET,
) -> str:
    value = str(text or "").strip()
    if len(value) <= limit or limit <= 0:
        return value[: max(0, limit)]

    terms = set(sparse_tokens(f"{focus} {question}"))
    parts = [part.strip() for part in _BOUNDARY.split(value) if part.strip()]
    if not parts:
        return _centered_clip(value, terms, limit)

    scored = []
    for index, part in enumerate(parts):
        overlap = len(terms.intersection(sparse_tokens(part)))
        scored.append((overlap, index))
    matched = [index for overlap, index in scored if overlap > 0]
    if not matched:
        half = max(1, (limit - 5) // 2)
        return (value[:half].rstrip() + "\n...\n" + value[-half:].lstrip())[:limit]

    priority = [matched[0], matched[-1]]
    priority.extend(index for _, index in sorted(scored, key=lambda item: (-item[0], item[1])))
    priority = list(dict.fromkeys(priority))
    chosen: dict[int, str] = {}
    remaining = limit
    delimiter = "\n...\n"
    for position, index in enumerate(priority):
        if remaining <= 0:
            break
        reserve = len(delimiter) if chosen else 0
        available = remaining - reserve
        if available <= 0:
            break
        later_required = position == 0 and len(priority) > 1 and priority[1] != index
        cap = min(available, max(200, limit // 2)) if later_required else available
        excerpt = _centered_clip(parts[index], terms, cap)
        if not excerpt:
            continue
        chosen[index] = excerpt
        remaining -= len(excerpt) + reserve

    ordered = [chosen[index] for index in sorted(chosen)]
    return delimiter.join(ordered)[:limit]


class RelationExcerptToolkit(DualQueryToolkit):
    protocol_version = "w33-common-memory-toolkit-relation-complete-excerpts-v1"

    def _episodic_rerank_prompt(
        self, query: str, candidates: list[dict[str, Any]], limit: int
    ) -> str:
        focus, question = split_relation_query(query)
        excerpted = []
        for record in candidates:
            item = dict(record)
            item["text"] = relation_complete_excerpt(
                str(record.get("text") or ""), focus, question
            )
            excerpted.append(item)
        return relation_aware_rerank_prompt(focus, question, excerpted, limit)


class RelationExcerptMemoryFactory(DualQueryMemoryFactory):
    def toolkit(self, row: dict[str, Any]) -> RelationExcerptToolkit:
        stream_key = self._stream_key(row)
        before_key = None
        if str(self.profile.get("query_time_policy") or "none") == "memory_before_query_time":
            before_key = egolife_query_key(row)
        return RelationExcerptToolkit(self._bank(stream_key), self.resolver, before_key=before_key)


CORE_POLICY = deepcopy(W32_CORE_POLICY)
CORE_POLICY.update(
    {
        "name": "w33_worldmm_standard_relation_complete_excerpt_aris_v1",
        "parent_core_policy_hash": W32_CORE_POLICY_HASH,
        "opaque_toolkit_protocol": RelationExcerptToolkit.protocol_version,
        "episodic_query_policy": {
            **W32_CORE_POLICY["episodic_query_policy"],
            "rerank_caption_projection": (
                "query_related_first_last_and_high_overlap_passages_in_source_order"
            ),
            "rerank_caption_character_budget": RERANK_CAPTION_BUDGET,
            "projection_query": "agent_focus_plus_original_question",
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
    "RERANK_CAPTION_BUDGET",
    "RelationExcerptToolkit",
    "RelationExcerptMemoryFactory",
    "relation_complete_excerpt",
]
