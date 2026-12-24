"""Render timestamps in a form a reader can act on.

Records carry seconds; a model reasons better over clock time, and a multi-day recording needs its day named as well.
"""

from __future__ import annotations

from copy import deepcopy
from readfirst.memory.log import day_index, fmt_time
from readfirst.stages.reading_loop import reading_history_text
from typing import Any


def fmt_hm(seconds: float) -> str:
    """HH:MM (no seconds) -- used for multi-day wall-clock display, matching
    the spec's own example "[DAY4 10:31-10:42 ...]" (minute precision)."""

    total_minutes = int(max(0.0, seconds) // 60)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours:02d}:{minutes:02d}"


def annotate_multiday(
    start: float, end: float, date_label: str, query_time_seconds: float | None
) -> tuple[str, bool]:
    """Returns (bracketed annotation string, delta_missing_for_this_entry)."""

    offset = day_index(date_label) * 86400.0
    clock_start = fmt_hm(start - offset)
    clock_end = fmt_hm(end - offset)
    if query_time_seconds is None:
        return f"[{date_label} {clock_start}–{clock_end}]", True
    midpoint = (start + end) / 2.0
    delta_hours = (query_time_seconds - midpoint) / 3600.0
    if delta_hours >= 0:
        delta_text = f"≈{delta_hours:.1f}h before query"
    else:
        delta_text = f"≈{-delta_hours:.1f}h after query"
    return f"[{date_label} {clock_start}–{clock_end} · {delta_text}]", False


def annotate_single_video(start: float, end: float) -> str:
    clock_start = fmt_time(start)
    clock_end = fmt_time(end)
    minutes = int(max(0.0, start) // 60)
    return f"[{clock_start}–{clock_end} · {minutes}min into video]"


_EVIDENCE_LIST_KEYS = ("evidence", "locator_evidence", "source_evidence")


def render_readable_time(
    history: list[dict[str, Any]], query_time_seconds: float | None
) -> tuple[list[dict[str, Any]], bool]:
    """Returns (annotated deep-copy of history, any_entry_delta_missing)."""

    history_copy = deepcopy(history)
    any_missing = {"flag": False}

    def transform(item: dict[str, Any], inherited_date: str | None) -> str | None:
        start, end = item.get("start"), item.get("end")
        if start is None or end is None:
            return inherited_date
        date_label = item.get("date")
        if date_label is None:
            date_label = inherited_date or ""
        text = str(item.get("text") or "")
        if date_label:
            annotation, missing = annotate_multiday(
                float(start), float(end), str(date_label), query_time_seconds
            )
            any_missing["flag"] = any_missing["flag"] or missing
        else:
            annotation = annotate_single_video(float(start), float(end))
        item["text"] = f"{annotation} {text}".rstrip()
        return date_label

    for round_item in history_copy:
        result = round_item.get("result")
        if not isinstance(result, dict):
            continue
        for list_key in _EVIDENCE_LIST_KEYS:
            for entry in result.get(list_key) or []:
                if not isinstance(entry, dict):
                    continue
                parent_date = transform(entry, None)
                for neighbor in entry.get("temporal_context") or []:
                    if isinstance(neighbor, dict):
                        transform(neighbor, parent_date)

    return history_copy, any_missing["flag"]


def make_history_renderer(query_time_seconds: float | None):

    def renderer(history: list[dict[str, Any]]) -> str:
        body = reading_history_text(history)
        if query_time_seconds is None:
            return body
        day_num = int(query_time_seconds // 86400.0)
        seconds_of_day = query_time_seconds - day_num * 86400.0
        header = f"Current query time: DAY{day_num} {fmt_hm(seconds_of_day)}\n\n"
        return header + body

    return renderer


__all__ = [
    "make_history_renderer",
    "render_readable_time",
]
