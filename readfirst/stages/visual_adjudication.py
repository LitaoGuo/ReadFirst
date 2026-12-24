"""Build and sample windows for visual inspection."""

from __future__ import annotations

from typing import Any

from readfirst.vision.sampling import _sample_segments
from readfirst.stages.reading_loop import CORE_POLICY as W35_CORE_POLICY, ReadingToolkit


DISTINCT_WINDOW_SECONDS = 30.0
MAX_ANCHOR_WINDOWS = 2


def _select_anchor_windows(
    history: list[dict[str, Any]],
    *,
    max_windows: int = MAX_ANCHOR_WINDOWS,
    distinct_window_seconds: float = DISTINCT_WINDOW_SECONDS,
) -> list[tuple[float, float]]:

    candidates: list[tuple[float, float, float]] = []  # (retrieval_score, start, end)
    for item in history:
        if item.get("action") not in {"search_episodic", "search_semantic"}:
            continue
        for evidence in (item.get("result") or {}).get("evidence") or []:
            start, end = evidence.get("start"), evidence.get("end")
            if start is None or end is None:
                continue
            try:
                start_f, end_f = float(start), float(end)
            except (TypeError, ValueError):
                continue
            if end_f <= start_f:
                continue
            candidates.append((float(evidence.get("retrieval_score") or 0.0), start_f, end_f))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    selected: list[tuple[float, float]] = []
    midpoints: list[float] = []
    for _score, start_f, end_f in candidates:
        midpoint = (start_f + end_f) / 2.0
        if any(abs(midpoint - other) <= distinct_window_seconds for other in midpoints):
            continue
        selected.append((start_f, end_f))
        midpoints.append(midpoint)
        if len(selected) >= max_windows:
            break
    return selected


def _sample_window(
    toolkit: ReadingToolkit, window: tuple[float, float], question: str
) -> tuple[list[dict[str, Any]], str, str]:

    start, end = window
    candidate = toolkit.visual_candidates(
        question,
        start=start,
        end=end,
        limit=int(W35_CORE_POLICY["tool_policy"]["visual_candidate_segments"]),
        mode="inspect_visual",
    )
    segments = list(candidate.get("segments") or [])
    sampling = W35_CORE_POLICY["visual_sampling"]
    blocks, _frames, frame_note, transcript = _sample_segments(
        segments,
        nframes=int(sampling["inspection_frames"]),
        radius=0.0,
        max_segments=int(sampling["inspection_segments"]),
    )
    return blocks, frame_note, transcript


__all__ = [
    "DISTINCT_WINDOW_SECONDS",
    "MAX_ANCHOR_WINDOWS",
]
