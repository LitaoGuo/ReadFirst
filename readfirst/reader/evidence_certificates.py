"""Reasoning with grounded semantic and final evidence certificates.

Every committed answer names the records it rests on.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from readfirst.types import ANSWERS, _first_json
from readfirst.vision.sampling import _sample_segments, _video_info
from readfirst.vision.frames import crop_atlas_grid, crop_cell, encode_frame_b64, image_block, label_frame
from readfirst.reader.iterative_base import StageCallError
from readfirst.memory.time_projection import TimeProjectedToolkit


CORE_POLICY = {
    "name": "w3_worldmm_standard_grounded_iterative_aris_v1",
    "model_backend": "minimax",
    "max_rounds": 5,
    "one_action_per_round": True,
    "actions": [
        "answer",
        "inspect_visual",
        "search_episodic",
        "search_semantic",
        "zoom",
    ],
    "opaque_toolkit_protocol": TimeProjectedToolkit.protocol_version,
    "tool_policy": {
        "episodic_top_k": 6,
        "semantic_top_k": 4,
        "semantic_source_top_k": 8,
        "semantic_fallback": "minimax_induction_from_cited_episodic_evidence",
        "visual_candidate_segments": 2,
        "zoom_candidate_segments": 1,
        "exact_requested_range_projection": True,
        "full_bank_requery": True,
        "cross_scale_rerank": True,
        "deduplicate_across_repeated_searches": True,
        "unavailable_actions_not_advertised": True,
        "controller_availability_repairs": 1,
    },
    "visual_sampling": {
        "inspection_segments": 2,
        "inspection_frames": 8,
        "inspection_radius_seconds": 30.0,
        "zoom_segments": 1,
        "zoom_seed_frames": 10,
        "zoom_seed_radius_seconds": 15.0,
        "zoom_frames": 20,
        "zoom_radius_seconds": 16.0,
        "explicit_range_sampling": "strict_requested_interval_without_default_radius",
        "implicit_zoom_range": "inherit_previous_visual_request_before_locator_window",
        "temporal_zoom_center": "actual focus-frame timestamp from the coarse inspection",
        "spatial_zoom": "selected full frame plus cell crop plus 3x3 atlas",
    },
    "final_certificate": {
        "assess_every_option": True,
        "direct_support_or_elimination": True,
        "specificity_gap_check": True,
        "event_change_vs_static_state_check": True,
        "numeric_acceptance_thresholds": {},
    },
    "controller_prompt": "w3-availability-aware-iterative-controller-v1",
    "semantic_tool_prompt": "w3-cited-semantic-induction-v1",
    "visual_tool_prompt": "w1-answer-free-visual-observer-v1",
    "final_responder_prompt": "w3-option-evidence-certificate-v1",
    "final_responder_always_fresh": True,
    "forbidden_core_routes": [
        "dataset",
        "gold",
        "qid",
        "target_time",
        "task_type",
        "time_reference",
    ],
}
CORE_POLICY_HASH = hashlib.sha256(
    json.dumps(CORE_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


def _strict_input(core_input: dict[str, Any]) -> tuple[str, dict[str, str]]:
    if set(core_input) != {"question", "options"}:
        raise ValueError("W-3 Core accepts exactly question and options")
    question = str(core_input.get("question") or "").strip()
    raw_options = core_input.get("options")
    if not isinstance(raw_options, dict):
        raise ValueError("W-3 Core options must be an A-D mapping")
    options = {str(key).upper(): str(value).strip() for key, value in raw_options.items()}
    if not question or set(options) != ANSWERS:
        raise ValueError("W-3 Core requires a non-empty question and exactly A-D choices")
    return question, options


def _available_actions(availability: dict[str, int]) -> set[str]:
    actions = {"answer"}
    if int(availability.get("episodic") or 0) > 0:
        actions.add("search_episodic")
    if int(availability.get("semantic") or 0) > 0:
        actions.add("search_semantic")
    if int(availability.get("media") or 0) > 0:
        actions.update({"inspect_visual", "zoom"})
    return actions


def _semantic_prompt(query: str, evidence: list[dict[str, Any]]) -> str:
    return (
        "You are an answer-free semantic memory tool. Consolidate only durable entity, person, "
        "event, temporal-order, and relation facts explicitly supported by the timestamped episodic "
        "evidence. The retrieval query is a focus, not evidence. Do not infer an A-D answer and do not "
        "add specificity absent from the sources. Every fact must cite one or more evidence_id values.\n\n"
        f"Focus query: {query}\n"
        f"Episodic evidence: {json.dumps(evidence, ensure_ascii=False)[:15000]}\n\n"
        "Return exactly one JSON object: "
        '{"facts":[{"fact":"supported relation","evidence_ids":["id"],'
        '"uncertainty":"remaining ambiguity"}]}.'
    )


def _contains_forbidden_key(value: Any) -> bool:
    forbidden = {"answer", "choice", "correct", "gold", "label", "pred", "prediction"}
    if isinstance(value, dict):
        return bool(forbidden.intersection(str(key).casefold() for key in value)) or any(
            _contains_forbidden_key(item) for item in value.values()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_key(item) for item in value)
    return False


def _semantic_result(raw: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    value = _first_json(raw)
    if _contains_forbidden_key(value):
        raise StageCallError("semantic evidence tool emitted answer-selection fields")
    source_ids = {str(item.get("evidence_id") or "") for item in sources}
    facts = []
    for item in value.get("facts") or []:
        if not isinstance(item, dict) or not str(item.get("fact") or "").strip():
            continue
        citations = [
            str(evidence_id)
            for evidence_id in item.get("evidence_ids") or []
            if str(evidence_id) in source_ids
        ]
        if not citations:
            continue
        facts.append(
            {
                "fact": str(item["fact"]).strip()[:1800],
                "evidence_ids": citations,
                "uncertainty": str(item.get("uncertainty") or "")[:800],
            }
        )
    return {
        "status": "ok" if facts else "unavailable",
        "memory": "semantic",
        "facts": facts,
        "source_evidence": sources,
    }


def _single_query_semantic_search(
    toolkit: TimeProjectedToolkit,
    query: str,
    options: dict[str, str],
    limit: int,
) -> dict[str, Any]:
    del options
    return toolkit.search("semantic", query, limit=limit)


def _explicit_range(start: float | None, end: float | None) -> bool:
    return start is not None and end is not None and float(end) > float(start)


def _narrow_zoom_segments(
    segments: list[dict[str, Any]],
    seed_frames: list[tuple[int, int, Any]],
    focus_frame: int,
) -> list[dict[str, Any]]:
    if not segments or not seed_frames:
        return segments
    selected_index = max(0, min(len(seed_frames) - 1, focus_frame - 1))
    segment_index, frame_index, _ = seed_frames[selected_index]
    segment = dict(segments[min(segment_index, len(segments) - 1)])
    _, fps, duration = _video_info(str(segment.get("path") or ""))
    if fps <= 0.0:
        return [segment]
    center = float(frame_index) / fps
    radius = float(CORE_POLICY["visual_sampling"]["zoom_radius_seconds"])
    segment["hit_start"] = max(0.0, center - radius)
    segment["hit_end"] = min(duration, center + radius) if duration > 0.0 else center + radius
    segment["start"] = segment["hit_start"]
    segment["end"] = segment["hit_end"]
    return [segment]


def _exact_zoom_blocks(
    segments: list[dict[str, Any]],
    base_frames: list[tuple[int, int, Any]],
    focus_frame: int,
    focus_cell: str,
) -> tuple[list[dict[str, Any]], str, str]:
    """Sample only the requested interval, then add the shared spatial detail views."""

    if not base_frames:
        return [], "", ""
    selected_index = max(0, min(len(base_frames) - 1, focus_frame - 1))
    segment_index, _, selected_frame = base_frames[selected_index]
    segment = segments[min(segment_index, len(segments) - 1)]
    blocks, _, note, transcript = _sample_segments(
        [segment],
        nframes=int(CORE_POLICY["visual_sampling"]["zoom_frames"]),
        radius=0.0,
        max_segments=1,
    )
    crop = crop_cell(selected_frame, focus_cell)
    blocks.append(
        image_block(
            encode_frame_b64(label_frame(selected_frame, "ZOOM-FULL"), maxsz=1000, quality=88)
        )
    )
    if getattr(crop, "size", 0) > 0:
        blocks.append(
            image_block(encode_frame_b64(label_frame(crop, "ZOOM-CROP"), maxsz=1000, quality=88))
        )
    atlas = crop_atlas_grid(selected_frame, tile_size=320)
    blocks.append(image_block(encode_frame_b64(atlas, maxsz=1400, quality=88)))
    return blocks, f"{note}; detail=F{selected_index + 1:02d}/{focus_cell}", transcript
