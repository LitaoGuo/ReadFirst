"""Per-benchmark question and media conventions.

Each suite states its options and locates its media differently. These helpers absorb that difference so the pipeline above them receives one shape.
"""

from __future__ import annotations

import re


def parse_lvbench_question_options(text):
    text = str(text or "").strip()
    parts = list(re.finditer(r"(?m)^\(([A-Da-d])\)\s*", text))
    if not parts:
        return text, {}
    question = text[: parts[0].start()].strip()
    options = {}
    for idx, match in enumerate(parts):
        label = match.group(1).upper()
        start = match.end()
        end = parts[idx + 1].start() if idx + 1 < len(parts) else len(text)
        options[label] = text[start:end].strip()
    return question, options


def egor1_options(row):
    return {k: row.get(f"choice_{k.lower()}", "") for k in "ABCD" if row.get(f"choice_{k.lower()}")}


__all__ = [
    "egor1_options",
    "parse_lvbench_question_options",
]
