"""A rerank that preserves a valid no-evidence decision.

The reranker may select nothing, so a question the memory does not answer
returns empty rather than returning the least bad record.
"""

from __future__ import annotations

import json
from typing import Any

from readfirst.retrieval.cross_scale import CrossScaleToolkit, episodic_rerank_prompt


def _parsed_json_array(raw: str) -> tuple[bool, list[Any]]:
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
            return True, value
    return False, []


class SelectiveRerankToolkit(CrossScaleToolkit):
    protocol_version = "w25-common-memory-toolkit-selective-minimax-rerank-v2"

    def _episodic_rerank_prompt(
        self, query: str, candidates: list[dict[str, Any]], limit: int
    ) -> str:
        return episodic_rerank_prompt(query, candidates, limit)

    def _visible(self, record: dict[str, Any]) -> bool:
        if self._before_key is None:
            return True
        return float(record["end"]) <= float(self._before_key)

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
        raw = self._rerank_call(self._episodic_rerank_prompt(query, candidates, limit), 420)
        parsed, values = _parsed_json_array(str(raw or ""))
        valid = {str(record["memory_id"]): record for record in candidates}
        selected_ids = []
        for value in values:
            candidate_id = str(value)
            if candidate_id in valid and candidate_id not in selected_ids:
                selected_ids.append(candidate_id)
            if len(selected_ids) >= limit:
                break

        if not parsed:
            self._stats["episodic_rerank_parse_fallbacks"] += 1
            fallback = sorted(
                candidates,
                key=lambda record: (
                    -score_by_id[str(record["memory_id"])],
                    float(record["start"]),
                    str(record["memory_id"]),
                ),
            )
            selected_ids = [str(record["memory_id"]) for record in fallback[:limit]]
        elif not selected_ids:
            self._stats["episodic_rerank_valid_rejections"] += 1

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
    "SelectiveRerankToolkit",
    "_parsed_json_array",
]
