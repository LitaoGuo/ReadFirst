"""Answer-free multimodal event memory.
"""

from __future__ import annotations

from typing import Any

from readfirst.memory.bank import _SCALE_SECONDS, _record_id


def _overlaps(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return (
        str(left.get("stream_id") or "") == str(right.get("stream_id") or "")
        and float(left["end"]) >= float(right["start"])
        and float(left["start"]) <= float(right["end"])
    )


def _compose_visual_event_slots(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expose existing visual descriptions to ordinary episodic retrieval."""

    episodic = [record for record in records if record.get("memory_type") == "episodic"]
    visual = [
        record
        for record in records
        if record.get("memory_type") == "visual"
        and record.get("source") == "neutral_visual_memory"
    ]
    composed = list(records)
    for visual_record in visual:
        overlapping = [record for record in episodic if _overlaps(record, visual_record)]
        finite_scales = [
            _SCALE_SECONDS[str(record.get("scale") or "")]
            for record in overlapping
            if str(record.get("scale") or "") in _SCALE_SECONDS
        ]
        finest_seconds = min(finite_scales, default=None)
        finest = [
            record
            for record in overlapping
            if finest_seconds is not None
            and _SCALE_SECONDS.get(str(record.get("scale") or "")) == finest_seconds
        ]
        finest.sort(key=lambda record: (float(record["start"]), str(record["memory_id"])))
        dialogue = " ".join(
            str(record.get("text") or "").strip()
            for record in finest
            if str(record.get("text") or "").strip()
        )
        sections = [f"Visual event: {str(visual_record['text']).strip()}"]
        if dialogue:
            sections.append(f"Dialogue/audio context: {dialogue}")
        event = {
            "memory_type": "episodic",
            "stream_id": str(visual_record["stream_id"]),
            "start": float(visual_record["start"]),
            "end": float(visual_record["end"]),
            "local_start": float(visual_record["local_start"]),
            "local_end": float(visual_record["local_end"]),
            "date": str(visual_record.get("date") or ""),
            "text": "\n".join(sections),
            "source": "answer_free_multimodal_event",
            "scale": str(visual_record.get("scale") or "60sec"),
            "media_path": str(visual_record.get("media_path") or ""),
            "support_memory_ids": [
                str(visual_record["memory_id"]),
                *(str(record["memory_id"]) for record in finest),
            ],
        }
        event["memory_id"] = _record_id(event)
        composed.append(event)
    return composed


__all__ = [
    "_compose_visual_event_slots",
]
