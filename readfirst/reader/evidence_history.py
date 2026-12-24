"""Preserve every selected evidence item within the history budget.

Nothing retrieved is silently dropped before the answer.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

from readfirst.reader.temporal_localization import (
    CORE_POLICY as W27_CORE_POLICY,
    CORE_POLICY_HASH as W27_CORE_POLICY_HASH,
)


HISTORY_RESULT_BUDGET = 5200
MIN_STRING_BUDGET = 80


def _without_duplicate_raw(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_duplicate_raw(item)
            for key, item in value.items()
            if str(key) not in {"raw", "repair_raw"}
        }
    if isinstance(value, list):
        return [_without_duplicate_raw(item) for item in value]
    return value


def _string_paths(value: Any, path: tuple[Any, ...] = ()) -> list[tuple[tuple[Any, ...], int]]:
    if isinstance(value, dict):
        output = []
        for key, item in value.items():
            output.extend(_string_paths(item, (*path, key)))
        return output
    if isinstance(value, list):
        output = []
        for index, item in enumerate(value):
            output.extend(_string_paths(item, (*path, index)))
        return output
    return [(path, len(value))] if isinstance(value, str) else []


def _path_value(value: Any, path: tuple[Any, ...]) -> Any:
    current = value
    for key in path:
        current = current[key]
    return current


def _set_path(value: Any, path: tuple[Any, ...], replacement: str) -> None:
    current = value
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = replacement


def compact_result_json(result: dict[str, Any], budget: int = HISTORY_RESULT_BUDGET) -> str:
    """Return valid JSON while retaining every selected evidence container."""

    compact = _without_duplicate_raw(deepcopy(result))
    rendered = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    while len(rendered) > budget:
        strings = sorted(_string_paths(compact), key=lambda item: (-item[1], item[0]))
        shrinkable = [item for item in strings if item[1] > MIN_STRING_BUDGET]
        if not shrinkable:
            break
        path, length = shrinkable[0]
        excess = len(rendered) - budget
        new_length = max(MIN_STRING_BUDGET, length - excess - 1)
        current = str(_path_value(compact, path))
        _set_path(compact, path, current[: new_length - 3].rstrip() + "...")
        rendered = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    if len(rendered) > budget:
        raise ValueError("history metadata exceeds the fixed per-result budget")
    return rendered


def complete_history_text(history: list[dict[str, Any]]) -> str:
    if not history:
        return "(no tool has been called yet)"
    chunks = []
    for index, item in enumerate(history, 1):
        chunks.append(
            f"Round {index}: action={item.get('action')}; query={item.get('query') or '(none)'}\n"
            + compact_result_json(item.get("result") or {})
        )
    return "\n\n".join(chunks)


CORE_POLICY = deepcopy(W27_CORE_POLICY)
CORE_POLICY.update(
    {
        "name": "w29_worldmm_standard_complete_evidence_history_aris_v1",
        "parent_core_policy_hash": W27_CORE_POLICY_HASH,
        "history_rendering": {
            "per_result_character_budget": HISTORY_RESULT_BUDGET,
            "valid_json": True,
            "retain_every_selected_evidence_container": True,
            "adaptive_string_compaction": True,
            "remove_duplicate_raw_payload": True,
        },
    }
)
CORE_POLICY_HASH = hashlib.sha256(
    json.dumps(CORE_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


__all__ = [
    "CORE_POLICY",
    "CORE_POLICY_HASH",
    "HISTORY_RESULT_BUDGET",
    "compact_result_json",
    "complete_history_text",
]
