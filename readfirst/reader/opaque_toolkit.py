"""One iterative core over an opaque full-memory toolkit.

The core sees records, never the store that produced them.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from readfirst.types import ANSWERS, TextCall, VisionCall
from readfirst.calls import _default_text_call, _default_vision_call
from readfirst.vision.sampling import _sample_segments, _video_info, _zoom_blocks
from readfirst.reader.iterative_base import (
    _final_result,
    _parse_action,
    _required,
    _visual_result,
    controller_prompt,
    final_prompt,
    visual_tool_prompt,
)
from readfirst.memory.bank import BankToolkit


CORE_POLICY = {
    "name": "w2_worldmm_standard_full_memory_iterative_aris_v1",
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
    "opaque_toolkit_protocol": BankToolkit.protocol_version,
    "tool_policy": {
        "episodic_top_k": 6,
        "semantic_top_k": 4,
        "visual_candidate_segments": 2,
        "zoom_candidate_segments": 1,
        "full_bank_requery": True,
        "cross_scale_rerank": True,
        "deduplicate_across_repeated_searches": True,
        "missing_memory": "explicit_unavailable_result",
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
        "temporal_zoom_center": "actual focus-frame timestamp from the coarse inspection",
        "spatial_zoom": "selected full frame plus cell crop plus 3x3 atlas",
    },
    "controller_prompt": "w1-worldmm-iterative-controller-v2",
    "visual_tool_prompt": "w1-answer-free-visual-observer-v1",
    "final_responder_prompt": "w1-worldmm-evidence-responder-v1",
    "final_responder_always_fresh": True,
    "numeric_acceptance_thresholds": {},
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
        raise ValueError("W-2 Core accepts exactly question and options")
    question = str(core_input.get("question") or "").strip()
    raw_options = core_input.get("options")
    if not isinstance(raw_options, dict):
        raise ValueError("W-2 Core options must be an A-D mapping")
    options = {str(key).upper(): str(value).strip() for key, value in raw_options.items()}
    if not question or set(options) != ANSWERS:
        raise ValueError("W-2 Core requires a non-empty question and exactly A-D choices")
    forbidden = {"dataset", "gold", "qid", "target_time", "task_type", "time_reference"}
    if forbidden.intersection(core_input):
        raise ValueError("W-2 Core received forbidden routing metadata")
    return question, options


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


def run_opaque_toolkit(
    core_input: dict[str, Any],
    toolkit: BankToolkit,
    *,
    text_call: TextCall | None = None,
    vision_call: VisionCall | None = None,
) -> dict[str, Any]:
    """Execute the same adaptive tool loop for every Builder profile."""

    question, options = _strict_input(core_input)
    if not isinstance(toolkit, BankToolkit):
        raise TypeError("W-2 Core requires the common opaque W2MemoryToolkit")
    call_text = text_call or _default_text_call
    call_vision = vision_call or _default_vision_call
    availability = toolkit.availability()
    calls = {
        "controller": 0,
        "episodic": 0,
        "semantic": 0,
        "text": 0,
        "vision": 0,
        "zoom": 0,
        "fusion": 0,
        "repair": 0,
    }
    history: list[dict[str, Any]] = []
    outputs: dict[str, dict[str, Any]] = {}
    last_focus = {"focus_frame": 1, "focus_cell": "center"}
    last_locator: dict[str, Any] | None = None

    for round_index in range(1, int(CORE_POLICY["max_rounds"]) + 1):
        calls["controller"] += 1
        calls["text"] += 1
        raw = _required(
            call_text(
                controller_prompt(question, options, history, availability, round_index),
                320,
            ),
            f"controller_round_{round_index}",
        )
        action = _parse_action(raw)
        name = action["action"]
        if name == "answer":
            outputs[f"round_{round_index}"] = action
            break

        if name in {"search_episodic", "search_semantic"}:
            kind = "episodic" if name == "search_episodic" else "semantic"
            calls[kind] += 1
            result = toolkit.search(
                kind,
                action["query"] or question,
                limit=int(CORE_POLICY["tool_policy"][f"{kind}_top_k"]),
            )
        else:
            start = action["start"]
            end = action["end"]
            if name == "zoom" and start is None and last_locator:
                start = float(last_locator["start"])
                end = float(last_locator["end"])
            candidate = toolkit.visual_candidates(
                action["query"] or question,
                start=start,
                end=end,
                limit=int(
                    CORE_POLICY["tool_policy"][
                        "visual_candidate_segments" if name == "inspect_visual" else "zoom_candidate_segments"
                    ]
                ),
                mode=name,
            )
            segments = list(candidate.get("segments") or [])
            locator_evidence = list(candidate.get("evidence") or [])
            if locator_evidence:
                last_locator = locator_evidence[0]
            if name == "inspect_visual":
                blocks, _, frame_note, transcript = _sample_segments(
                    segments,
                    nframes=int(CORE_POLICY["visual_sampling"]["inspection_frames"]),
                    radius=float(CORE_POLICY["visual_sampling"]["inspection_radius_seconds"]),
                    max_segments=int(CORE_POLICY["visual_sampling"]["inspection_segments"]),
                )
            else:
                _, seed_frames, _, _ = _sample_segments(
                    segments,
                    nframes=int(CORE_POLICY["visual_sampling"]["zoom_seed_frames"]),
                    radius=float(CORE_POLICY["visual_sampling"]["zoom_seed_radius_seconds"]),
                    max_segments=int(CORE_POLICY["visual_sampling"]["zoom_segments"]),
                )
                focus_frame = min(max(1, int(last_focus["focus_frame"])), max(1, len(seed_frames)))
                focus_cell = action["region"] or str(last_focus["focus_cell"])
                narrowed_segments = _narrow_zoom_segments(segments, seed_frames, focus_frame)
                blocks, frame_note, transcript = _zoom_blocks(
                    narrowed_segments,
                    seed_frames,
                    focus_frame,
                    focus_cell,
                )
            if not blocks:
                result = {
                    "status": "unavailable",
                    "locator_evidence": locator_evidence,
                    "observation": "no resolvable media frames",
                }
            else:
                calls["vision" if name == "inspect_visual" else "zoom"] += 1
                raw_visual = _required(
                    call_vision(
                        blocks,
                        visual_tool_prompt(name, question, options, frame_note, transcript),
                        360,
                    ),
                    f"{name}_round_{round_index}",
                )
                result = _visual_result(raw_visual, frame_note)
                result["locator_evidence"] = locator_evidence
                last_focus = {
                    "focus_frame": int(result["focus_frame"]),
                    "focus_cell": str(result["focus_cell"]),
                }

        record = {
            "action": name,
            "query": action["query"],
            "start": action["start"],
            "end": action["end"],
            "region": action["region"],
            "reason": action["reason"],
            "result": result,
        }
        history.append(record)
        outputs[f"round_{round_index}"] = record

    calls["fusion"] += 1
    calls["text"] += 1
    final_raw = _required(call_text(final_prompt(question, options, history), 420), "final_responder")
    final = _final_result(final_raw, question, options, call_text, calls)
    outputs["final"] = final
    return {
        "pred": final["pred"],
        "selected_stage": "final_responder",
        "stage_outputs": outputs,
        "trace": [
            {
                "round": index,
                "action": item["action"],
                "status": str((item.get("result") or {}).get("status") or "ok"),
            }
            for index, item in enumerate(history, 1)
        ],
        "calls": calls,
        "tool_stats": toolkit.stats(),
        "policy": CORE_POLICY,
        "policy_hash": CORE_POLICY_HASH,
        "memory_availability": availability,
    }
