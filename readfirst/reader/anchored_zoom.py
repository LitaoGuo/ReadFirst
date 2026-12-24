"""Ground visual time ranges in cited evidence ids.

A zoom targets a moment some retrieved record actually named.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Iterable

from readfirst.types import _first_json
from readfirst.reader.iterative_base import _parse_action
from readfirst.reader.evidence_history import CORE_POLICY as W29_CORE_POLICY, CORE_POLICY_HASH as W29_CORE_POLICY_HASH


CONTROLLER_GUIDANCE = """Treat episodic search as the temporal localizer for visual inspection. When text is insufficient and visual evidence is needed, choose the narrowest directly relevant timestamped interval supported by retrieved evidence. For inspect_visual or zoom that targets a retrieved event, copy its exact evidence_id into the evidence_id field and leave start/end null; the shared Core will resolve that cited interval deterministically. Use explicit start/end only when a timestamp appears in the question or when no retrieved evidence represents the intended interval. First inspect at moderate cost. Use Zoom on the same relevant interval only when the required temporal or spatial detail remains unresolved. If the observation is from the wrong event or actor, reformulate episodic search and cite a different retrieved event before spending another visual call. Never derive an interval from an answer option. Every action JSON must include evidence_id, using an empty string when it does not apply."""


def _dicts(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _dicts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _dicts(item)


def evidence_anchored_range(
    action: dict[str, Any], history: list[dict[str, Any]]
) -> tuple[float, float] | None:
    """Resolve a cited evidence ID without consulting dataset or answer metadata."""

    evidence_id = str(action.get("evidence_id") or "").strip()
    if not evidence_id:
        return None
    for record in reversed(history):
        for item in _dicts(record.get("result") or {}):
            if str(item.get("evidence_id") or "") != evidence_id:
                continue
            try:
                start = float(item["start"])
                end = float(item["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if end > start:
                return start, end
    return None


def parse_evidence_action(raw: str) -> dict[str, Any]:
    action = _parse_action(raw)
    value = _first_json(raw)
    action["evidence_id"] = str(value.get("evidence_id") or "").strip()[:200]
    return action


CORE_POLICY = deepcopy(W29_CORE_POLICY)
CORE_POLICY.update(
    {
        "name": "w30_worldmm_standard_evidence_anchored_zoom_aris_v1",
        "parent_core_policy_hash": W29_CORE_POLICY_HASH,
        "controller_prompt": "w30-evidence-id-anchored-localize-inspect-zoom-v1",
        "controller_temporal_policy": CONTROLLER_GUIDANCE,
        "visual_temporal_grounding": {
            "preferred_reference": "previous_answer_free_evidence_id",
            "resolution": "exact_cited_evidence_interval",
            "question_timestamp_fallback": True,
            "answer_option_timestamp_forbidden": True,
            "numeric_acceptance_thresholds": {},
        },
    }
)
CORE_POLICY_HASH = hashlib.sha256(
    json.dumps(CORE_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


__all__ = [
    "CONTROLLER_GUIDANCE",
    "CORE_POLICY",
    "CORE_POLICY_HASH",
    "evidence_anchored_range",
    "parse_evidence_action",
]
