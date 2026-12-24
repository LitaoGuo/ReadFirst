"""The iterative controller shared by every dataset.

One controller, one set of memory tools, one stopping policy and one visual
inspection path, so a difference between benchmarks is never a difference in
the method.
"""

from __future__ import annotations

import json
from typing import Any

from readfirst.types import ANSWERS, SPATIAL_CELL_NAMES, TextCall, _choices_text, _first_json, norm_answer


CONTROLLER_PROMPT_VERSION = "w1-worldmm-iterative-controller-v2"
VISUAL_TOOL_PROMPT_VERSION = "w1-answer-free-visual-observer-v1"
FINAL_PROMPT_VERSION = "w1-worldmm-evidence-responder-v1"
ACTION_NAMES = {
    "search_episodic",
    "search_semantic",
    "inspect_visual",
    "zoom",
    "answer",
}
CORE_POLICY = {
    "name": "w1_worldmm_standard_iterative_aris",
    "model_backend": "minimax",
    "max_rounds": 5,
    "one_action_per_round": True,
    "actions": sorted(ACTION_NAMES),
    "controller_prompt": CONTROLLER_PROMPT_VERSION,
    "tool_policy": {
        "episodic_top_k": 4,
        "semantic_top_k": 4,
        "cross_scale_rerank": True,
        "repeat_actions_allowed_with_rewritten_query": True,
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
        "spatial_zoom": "selected full frame plus cell crop plus 3x3 atlas",
        "timestamp_mapping": "memory_coordinates_to_resolved_media_local_coordinates",
    },
    "visual_tool_prompt": VISUAL_TOOL_PROMPT_VERSION,
    "final_responder_prompt": FINAL_PROMPT_VERSION,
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


class StageCallError(RuntimeError):
    pass


def _required(raw: str | None, stage: str) -> str:
    value = str(raw or "").strip()
    if not value:
        raise StageCallError(f"empty MiniMax response at stage={stage}")
    return value


def _history_text(history: list[dict[str, Any]]) -> str:
    if not history:
        return "(no tool has been called yet)"
    chunks = []
    for index, item in enumerate(history, 1):
        chunks.append(
            f"Round {index}: action={item.get('action')}; query={item.get('query') or '(none)'}\n"
            + json.dumps(item.get("result") or {}, ensure_ascii=False)[:5200]
        )
    return "\n\n".join(chunks)


def controller_prompt(
    question: str,
    options: dict[str, str],
    history: list[dict[str, Any]],
    availability: dict[str, int],
    round_index: int,
    history_renderer=_history_text,
) -> str:
    return (
        "You are the shared controller of an iterative long-video memory Agent. The same policy is "
        "used for every benchmark. Choose exactly one next action from search_episodic, "
        "search_semantic, inspect_visual, zoom, or answer. Episodic memory contains timestamped "
        "events at multiple temporal scales. Semantic memory contains evidence-grounded entities and "
        "relations. inspect_visual is a moderate-cost real-frame inspection; zoom is a higher-cost "
        "temporal and spatial inspection. Use tools when evidence is missing, rewrite a query when a "
        "previous search was weak, and use answer only when the accumulated evidence is adequate or "
        "no available tool can resolve the gap. Do not select an A-D answer in this controller call. "
        "Do not repeat an identical action/query without a concrete reason.\n\n"
        f"Round: {round_index}/{CORE_POLICY['max_rounds']}\n"
        f"Available entries: {json.dumps(availability, sort_keys=True)}\n"
        f"Question: {question}\nChoices:\n{_choices_text(options)}\n\n"
        f"Tool history:\n{history_renderer(history)}\n\n"
        "Return exactly one JSON object: "
        '{"action":"search_episodic","query":"focused retrieval query",'
        '"start":null,"end":null,"region":"center","reason":"brief evidence gap"}'
    )


def _parse_action(raw: str) -> dict[str, Any]:
    value = _first_json(raw)
    action = str(value.get("action") or "").strip().lower()
    if action not in ACTION_NAMES:
        raise StageCallError(f"invalid controller action: {action or '(missing)'}")

    def number(name: str) -> float | None:
        try:
            raw_value = value.get(name)
            return None if raw_value in (None, "") else float(raw_value)
        except (TypeError, ValueError):
            return None

    region = str(value.get("region") or "center").strip().lower()
    if region not in SPATIAL_CELL_NAMES:
        region = "center"
    return {
        "action": action,
        "query": str(value.get("query") or "").strip()[:1000],
        "start": number("start"),
        "end": number("end"),
        "region": region,
        "reason": str(value.get("reason") or "").strip()[:1200],
        "raw": raw[:2400],
    }


def visual_tool_prompt(
    action: str,
    question: str,
    options: dict[str, str],
    frame_note: str,
    transcript: str,
) -> str:
    return (
        "You are an evidence-only visual memory tool in a shared long-video QA Agent. Inspect the "
        "chronological frames for actions, actors, objects, attributes, OCR, counts, order, and spatial "
        "relations relevant to the question and choices. Report only observations and uncertainty; do "
        "not output an A-D answer or recommend a choice. For Zoom, the final images include a selected "
        "full frame, spatial crop, and 3x3 atlas.\n\n"
        f"Tool mode: {action}\nFrame map: {frame_note}\n"
        f"Local transcript: {(transcript or '(none)')[:3200]}\n\n"
        f"Question: {question}\nChoices:\n{_choices_text(options)}\n\n"
        "Return exactly one JSON object without an answer field: "
        '{"observation":"specific visible evidence", "uncertainty":"remaining gap", '
        '"focus_frame":1, "focus_cell":"center"}'
    )


def _visual_result(raw: str, frame_note: str) -> dict[str, Any]:
    value = _first_json(raw)
    forbidden = {"answer", "pred", "prediction", "choice", "label"}.intersection(value)
    if forbidden:
        raise StageCallError(f"visual evidence tool emitted answer fields: {sorted(forbidden)}")
    try:
        focus_frame = max(1, int(value.get("focus_frame") or 1))
    except (TypeError, ValueError):
        focus_frame = 1
    focus_cell = str(value.get("focus_cell") or "center").strip().lower()
    if focus_cell not in SPATIAL_CELL_NAMES:
        focus_cell = "center"
    observation = str(value.get("observation") or value.get("evidence") or "").strip()
    if not observation:
        observation = raw[:1800]
    return {
        "status": "ok",
        "observation": observation[:2200],
        "uncertainty": str(value.get("uncertainty") or "")[:1200],
        "focus_frame": focus_frame,
        "focus_cell": focus_cell,
        "frame_map": frame_note[:1800],
        "raw": raw[:2600],
    }


def final_prompt(
    question: str,
    options: dict[str, str],
    history: list[dict[str, Any]],
) -> str:
    return (
        "You are the single final responder for a shared iterative long-video memory Agent. Use the "
        "question, choices, and complete tool history below. Treat choices as hypotheses, not evidence. "
        "Resolve actor/object binding, temporal order, counts, negation, and modality conflicts. Prefer "
        "direct timestamped or visible evidence; when evidence remains incomplete, make the best grounded "
        "choice without inventing facts. Return exactly one A-D answer.\n\n"
        f"Question: {question}\nChoices:\n{_choices_text(options)}\n\n"
        f"Tool history:\n{_history_text(history)}\n\n"
        "Return exactly one JSON object: "
        '{"answer":"A","evidence":"brief justification citing tool observations"}'
    )


def _final_result(
    raw: str,
    question: str,
    options: dict[str, str],
    call_text: TextCall,
    calls: dict[str, int],
) -> dict[str, Any]:
    value = _first_json(raw)
    pred = norm_answer(value.get("answer"))
    repair_raw = ""
    if pred not in ANSWERS:
        calls["repair"] += 1
        calls["text"] += 1
        repair_raw = _required(
            call_text(
                "Repair the response into exactly one JSON object with one A-D answer.\n"
                f"Question: {question}\nChoices:\n{_choices_text(options)}\n"
                f"Malformed response: {raw[:2400]}\n"
                'Return only {"answer":"A"}.',
                180,
            ),
            "final_repair",
        )
        pred = norm_answer(_first_json(repair_raw).get("answer"))
    if pred not in ANSWERS:
        raise StageCallError("unparseable final MiniMax answer")
    return {
        "pred": pred,
        "evidence": str(value.get("evidence") or "")[:1600],
        "raw": raw[:3000],
        "repair_raw": repair_raw[:1800],
    }
