"""Model-reranked cross-scale retrieval.

Full-bank BM25 recalls candidates from every scale at once, a fixed budget
per scale keeps a one-line hour summary alive beside thousands of 10-second
captions, and one answer-free call reranks what survives. The reranker sees
each record's scale, span and text, never the question's options.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from readfirst.llm import chat_text
from readfirst.memory.bank import _SCALE_SECONDS
from readfirst.memory.time_projection import TimeProjectedToolkit


RerankCall = Callable[[str, int], str | None]

EPISODIC_CANDIDATES_PER_SCALE = {
    "10sec": 5,
    "30sec": 10,
    "3min": 5,
    "10min": 5,
    "1h": 3,
}
DEFAULT_CANDIDATES_PER_SCALE = 5


def _default_rerank_call(prompt: str, max_tokens: int) -> str | None:
    return chat_text(
        prompt,
        max_tokens=max_tokens,
        temperature=0.0,
        timeout=180,
    )


def _first_json_array(raw: str) -> list[Any]:
    decoder = json.JSONDecoder()
    text = str(raw or "")
    for index, char in enumerate(text):
        if char != "[":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return value
    return []


def episodic_rerank_prompt(query: str, candidates: list[dict[str, Any]], limit: int) -> str:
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
        "Select the timestamped captions that are most useful evidence for the search query. "
        "Prefer direct event support, preserve complementary fine and coarse context when useful, "
        "and reject lexical matches that refer to the wrong actor, event, object, or time. The query "
        "is only a retrieval request, not evidence. Do not answer a multiple-choice question and do "
        "not infer facts absent from the captions.\n\n"
        f"Search query: {query}\n"
        f"Candidates: {json.dumps(rows, ensure_ascii=False)}\n\n"
        f"Return only one JSON array containing at most {limit} candidate id strings in decreasing "
        "relevance. Return [] if none is useful."
    )


class CrossScaleToolkit(TimeProjectedToolkit):
    protocol_version = "w19-common-memory-toolkit-minimax-rerank-v2"

    def __init__(self, *args, rerank_call: RerankCall | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._rerank_call = rerank_call or _default_rerank_call

    def _episodic_candidates(self, query: str) -> tuple[list[dict[str, Any]], dict[str, float]]:
        records = self._bank.by_type["episodic"]
        if not records:
            return [], {}
        scores = self._bank.indexes["episodic"].scores(self._retrieval_query("episodic", query))
        excluded = self._seen_exclusion("episodic")
        allowed = [
            index
            for index, record in enumerate(records)
            if self._visible(record) and record["memory_id"] not in excluded
        ]
        allowed.sort(
            key=lambda index: (
                -scores[index],
                *self._tiebreak_key(records[index], scores[index], index),
            )
        )

        selected: list[int] = []
        for scale, scale_limit in EPISODIC_CANDIDATES_PER_SCALE.items():
            selected.extend(
                index
                for index in allowed
                if str(records[index].get("scale") or "") == scale
            )
            selected = list(dict.fromkeys(selected))
            prior = [
                index
                for index in selected
                if str(records[index].get("scale") or "") != scale
            ]
            current = [
                index
                for index in selected
                if str(records[index].get("scale") or "") == scale
            ][:scale_limit]
            selected = [*prior, *current]

        known_scales = set(EPISODIC_CANDIDATES_PER_SCALE)
        other_scales = sorted(
            {
                str(records[index].get("scale") or "unknown")
                for index in allowed
                if str(records[index].get("scale") or "unknown") not in known_scales
            }
        )
        for scale in other_scales:
            selected.extend(
                index
                for index in allowed
                if str(records[index].get("scale") or "unknown") == scale
            )
            selected = list(dict.fromkeys(selected))
            prior = [
                index
                for index in selected
                if str(records[index].get("scale") or "unknown") != scale
            ]
            current = [
                index
                for index in selected
                if str(records[index].get("scale") or "unknown") == scale
            ][:DEFAULT_CANDIDATES_PER_SCALE]
            selected = [*prior, *current]

        for target in self._question_targets(query):
            nearest = min(
                allowed,
                key=lambda index: (
                    0.0
                    if float(records[index]["start"]) <= target <= float(records[index]["end"])
                    else min(
                        abs(float(records[index]["start"]) - target),
                        abs(float(records[index]["end"]) - target),
                    ),
                    _SCALE_SECONDS.get(str(records[index].get("scale") or ""), 10**9),
                    index,
                ),
                default=None,
            )
            if nearest is not None and nearest not in selected:
                selected.insert(0, nearest)

        candidates = [records[index] for index in selected]
        score_by_id = {
            str(records[index]["memory_id"]): float(scores[index]) for index in selected
        }
        return candidates, score_by_id

    def search(self, kind: str, query: str, *, limit: int) -> dict[str, Any]:
        if kind != "episodic":
            return super().search(kind, query, limit=limit)
        query = str(query or "").strip()
        candidates, score_by_id = self._episodic_candidates(query)
        self._stats["search_episodic"] += 1
        self._stats["episodic_rerank_candidates"] += len(candidates)
        if not candidates or limit <= 0:
            return {"status": "unavailable", "memory": "episodic", "evidence": []}

        self._stats["episodic_rerank_text_calls"] += 1
        raw = self._rerank_call(episodic_rerank_prompt(query, candidates, limit), 420)
        valid = {str(record["memory_id"]): record for record in candidates}
        selected_ids = []
        for value in _first_json_array(str(raw or "")):
            candidate_id = str(value)
            if candidate_id in valid and candidate_id not in selected_ids:
                selected_ids.append(candidate_id)
            if len(selected_ids) >= limit:
                break

        if not selected_ids:
            self._stats["episodic_rerank_fallbacks"] += 1
        fallback = sorted(
            candidates,
            key=lambda record: (
                -score_by_id[str(record["memory_id"])],
                float(record["start"]),
                str(record["memory_id"]),
            ),
        )
        for record in fallback:
            if len(selected_ids) >= limit:
                break
            candidate_id = str(record["memory_id"])
            if candidate_id not in selected_ids:
                selected_ids.append(candidate_id)

        selected = [valid[candidate_id] for candidate_id in selected_ids]
        with self._lock:
            self._seen["episodic"].update(selected_ids)
        return {
            "status": "ok" if selected else "unavailable",
            "memory": "episodic",
            "evidence": [
                self._evidence(record, score_by_id[str(record["memory_id"])], query)
                for record in selected
            ],
        }


__all__ = [
    "EPISODIC_CANDIDATES_PER_SCALE",
    "DEFAULT_CANDIDATES_PER_SCALE",
    "CrossScaleToolkit",
    "episodic_rerank_prompt",
]
