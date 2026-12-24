"""Resolve a question to the physical media behind it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import re


VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}


def option_map(row: dict[str, Any]) -> dict[str, str]:
    def clean(label: str, value: Any) -> str:
        return re.sub(rf"^\s*[\(\[]?{label}[\)\]\.\:]\s*", "", str(value), flags=re.I).strip()

    options = row.get("options")
    if isinstance(options, dict):
        return {
            str(key).upper(): clean(str(key).upper(), value)
            for key, value in options.items()
        }
    if isinstance(options, list):
        return {
            chr(65 + index): clean(chr(65 + index), value)
            for index, value in enumerate(options[:4])
        }
    return {
        label.upper(): clean(label.upper(), row.get(f"choice_{label}") or "")
        for label in "abcd"
        if row.get(f"choice_{label}") not in (None, "")
    }


def clip_start_seconds(path: str) -> float | None:
    match = re.search(r"_(\d{8})$", Path(path).stem)
    if not match:
        return None
    token = match.group(1)
    try:
        return (
            int(token[:2]) * 3600
            + int(token[2:4]) * 60
            + int(token[4:6])
            + int(token[6:8]) / 100.0
        )
    except ValueError:
        return None


class MediaResolver:
    """Dataset-side physical path mapping; no routing state enters the Core."""

    def __init__(self, kind: str, root: str):
        self.kind = kind
        self.root = Path(root)
        self._video_index: dict[str, str] | None = None
        self._clip_index: dict[tuple[str, str], list[tuple[float, str]]] = {}

    def _videos(self) -> dict[str, str]:
        if self._video_index is None:
            index: dict[str, str] = {}
            if self.root.exists():
                for path in sorted(self.root.rglob("*")):
                    if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
                        index.setdefault(path.stem, str(path))
            self._video_index = index
        return self._video_index

    def _ego_clips(self, subject: str, day: str) -> list[tuple[float, str]]:
        key = (subject, day)
        if key not in self._clip_index:
            directory = self.root / subject / day
            clips = []
            for path in sorted(directory.glob("*.mp4")):
                start = clip_start_seconds(str(path))
                if start is not None:
                    clips.append((start, str(path)))
            self._clip_index[key] = clips
        return self._clip_index[key]

    def _ego_path(self, card: dict[str, Any]) -> tuple[str, float] | None:
        stream_id = str(card.get("stream_id") or "")
        subject, _, day = stream_id.partition(":")
        absolute_start = float(card.get("start") or 0.0)
        absolute_end = float(card.get("end") or absolute_start)
        center = (absolute_start + absolute_end) / 2.0
        candidates = self._ego_clips(subject, day)
        if not candidates:
            return None

        def distance(item: tuple[float, str]) -> tuple[float, float]:
            clip_start, _ = item
            if clip_start <= center <= clip_start + 45.0:
                return 0.0, abs(center - clip_start)
            return abs(center - (clip_start + 15.0)), abs(center - clip_start)

        clip_start, path = min(candidates, key=distance)
        return path, clip_start

    def __call__(self, card: dict[str, Any]) -> dict[str, Any] | None:
        hit_start = float(card.get("start") or 0.0)
        hit_end = float(card.get("end") or hit_start)
        if self.kind == "ego_clips":
            resolved = self._ego_path(card)
            if not resolved:
                return None
            path, clip_start = resolved
            local_start = max(0.0, hit_start - clip_start)
            local_end = max(local_start, hit_end - clip_start)
            return {
                "path": path,
                "start": local_start,
                "end": local_end,
                "hit_start": local_start,
                "hit_end": local_end,
                "text": str(card.get("text") or "")[:3600],
                "retrieval_score": float(card.get("retrieval_score") or 0.0),
            }

        stream_id = str(card.get("stream_id") or "")
        path = self._videos().get(Path(stream_id).stem, "")
        if not path:
            return None
        return {
            "path": path,
            "start": hit_start,
            "end": hit_end,
            "hit_start": hit_start,
            "hit_end": hit_end,
            "text": str(card.get("text") or "")[:3600],
            "retrieval_score": float(card.get("retrieval_score") or 0.0),
        }


__all__ = [
    "MediaResolver",
    "VIDEO_EXTS",
    "option_map",
]
