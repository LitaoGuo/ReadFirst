"""Answer letters, call signatures and answer normalisation.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Sequence


TextCall = Callable[[str, int], str | None]


VisionCall = Callable[[Sequence[dict[str, Any]], str, int], str | None]


ANSWERS = {"A", "B", "C", "D"}


SPATIAL_CELL_NAMES = {
    "top-left",
    "top-center",
    "top-right",
    "middle-left",
    "center",
    "middle-right",
    "bottom-left",
    "bottom-center",
    "bottom-right",
}


FORBIDDEN_CORE_KEYS = {
    "answer",
    "correct",
    "dataset",
    "gold",
    "qid",
    "question_id",
    "target_time",
    "task_type",
    "time_reference",
    "type",
}


def _options(value: Any) -> dict[str, str]:
    if isinstance(value, dict):
        return {
            str(key).strip().upper(): str(item)
            for key, item in value.items()
            if str(key).strip().upper() in ANSWERS
        }
    if isinstance(value, list):
        return {chr(65 + index): str(item) for index, item in enumerate(value[:4])}
    return {}


def _first_json(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


def _choices_text(options: Any) -> str:
    return "\n".join(f"{key}. {value}" for key, value in sorted(_options(options).items()))


ANSWERS = {"A", "B", "C", "D"}


def norm_answer(value: Any) -> str:
    value = str(value or "").strip().upper()
    return value if value in ANSWERS else ""


__all__ = [
    "norm_answer",
    "ANSWERS",
    "SPATIAL_CELL_NAMES",
    "TextCall",
    "VisionCall",
    "_choices_text",
    "_first_json",
    "_options",
]
