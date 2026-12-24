"""Use explicit playback times to guide text retrieval and visual inspection."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import re
from typing import Any

from readfirst.llm import LLMPlanRateLimitError
from readfirst.memory.log import parse_scale_seconds
from readfirst.types import TextCall, VisionCall, norm_answer
from readfirst.calls import _default_text_call, _default_vision_call
from readfirst.vision.sampling import _sample_segments
from readfirst.reader.iterative_base import _visual_result, visual_tool_prompt
from readfirst.reader.evidence_certificates import _strict_input
from readfirst.reader.evidence_history import compact_result_json
from readfirst.stages.reading_loop import (
    ReadingToolkit,
    _final_prompt_answer_first,
    _final_with_recovery,
    run_reading_loop,
    reading_history_text,
)
from readfirst.stages.text_first_gate import (
    TextMaskedToolkit,
    _history_from_stage_result,
    _new_calls_counter,
    _sibling_toolkit,
)
from readfirst.stages.visual_loop import (
    CORE_POLICY_GATED as W65_CORE_POLICY_GATED,
    CORE_POLICY_HASH_GATED as W65_CORE_POLICY_HASH_GATED,
    STAGE2_INSPECT_COUNT,
    STAGE2_POOL_CAP,
    STAGE3_TEMPORAL_ZOOM_COUNT,
    VISION_OBSERVATION_MAX_TOKENS,
    _attach_scorable_text,
    _coarse_scale_layer,
    _cue_augmented_prompt,
    _infer_date_label,
    _inspect_window,
    _matching_focus,
    _merge_candidate_pool,
    _merge_calls,
    _origin_for_code_candidate,
    _pick_temporal_zoom_windows,
    _resolve_target_window,
    _run_diagnosis,
    _run_double_judgment,
    _run_final_judgment,
    _run_model_proposal_windows,
    _run_verification,
    _select_candidate_windows,
    _spatial_zoom,
    _top_verified,
    _transcript_zoom_entry,
)


ANCHOR_PROMPT_VERSION = "w66-explicit-playback-anchor-v1"

_ANCHOR_PATTERN = re.compile(r"\b(?:at|around|near)\s+(\d{1,3}):(\d{2})(?::(\d{2}))?\b", re.IGNORECASE)
_MENTION_VERB_PATTERN = re.compile(
    r"\b(?:mention|comment|say|said|says|state|stated|announce|read|reads|tell|told)",
    re.IGNORECASE,
)
_MAX_PLAUSIBLE_SECONDS_WHEN_DURATION_UNKNOWN = 12.0 * 3600.0  # 12 hours


def parse_playback_anchor(question: str, media_duration_seconds: float | None) -> dict[str, Any] | None:

    text = str(question or "")
    match = _ANCHOR_PATTERN.search(text)
    if match is None:
        return None
    if _MENTION_VERB_PATTERN.search(text[: match.start()]):
        return None

    n1, n2 = int(match.group(1)), int(match.group(2))
    g3 = match.group(3)
    raw = match.group(0)

    if g3 is not None:
        seconds = float(n1 * 3600 + n2 * 60 + int(g3))
        if media_duration_seconds is not None:
            if seconds <= float(media_duration_seconds):
                return {"seconds": seconds, "raw": raw, "unit": "HH:MM:SS"}
            return None
        if seconds < _MAX_PLAUSIBLE_SECONDS_WHEN_DURATION_UNKNOWN:
            return {"seconds": seconds, "raw": raw, "unit": "HH:MM:SS"}
        return None

    mm_ss_seconds = float(n1 * 60 + n2)
    if media_duration_seconds is None:
        if mm_ss_seconds < _MAX_PLAUSIBLE_SECONDS_WHEN_DURATION_UNKNOWN:
            return {"seconds": mm_ss_seconds, "raw": raw, "unit": "MM:SS"}
        return None

    duration = float(media_duration_seconds)
    if mm_ss_seconds <= duration:
        return {"seconds": mm_ss_seconds, "raw": raw, "unit": "MM:SS"}

    hh_mm_seconds = float(n1 * 3600 + n2 * 60)
    if hh_mm_seconds <= duration:
        return {"seconds": hh_mm_seconds, "raw": raw, "unit": "HH:MM:SS"}
    return None


def _anchor_rejection_reason(question: str, media_duration_seconds: float | None) -> str:

    text = str(question or "")
    match = _ANCHOR_PATTERN.search(text)
    if match is None:
        return "no-match"
    if _MENTION_VERB_PATTERN.search(text[: match.start()]):
        return "mention-verb"
    return "out-of-duration"


def _visible_bank(toolkit: ReadingToolkit) -> list[dict[str, Any]]:

    return [entry for entry in toolkit._bank.by_type["episodic"] if toolkit._visible(entry)]


def _media_duration_seconds(toolkit: ReadingToolkit) -> float | None:

    bank = _visible_bank(toolkit)
    if not bank:
        return None
    return max(float(entry["end"]) for entry in bank)


STAGE1_INJECT_WINDOW_SECONDS = 90.0
STAGE1_INJECT_MAX_ENTRIES = 6
STAGE1_INJECT_ACTION = "w66_explicit_timestamp_stage1_injection"


def _finest_scale_overlap(
    bank: list[dict[str, Any]], lo: float, hi: float
) -> tuple[list[dict[str, Any]], str]:

    by_scale: dict[str, list[dict[str, Any]]] = {}
    for entry in bank:
        by_scale.setdefault(str(entry.get("scale") or ""), []).append(entry)
    for scale in sorted(by_scale, key=lambda s: parse_scale_seconds(s)):
        overlapping = [
            entry for entry in by_scale[scale]
            if float(entry["start"]) <= hi and float(entry["end"]) >= lo
        ]
        if overlapping:
            return overlapping, scale
    return [], ""


def _build_stage1_injection_entry(
    toolkit: ReadingToolkit, anchor_seconds: float, query_time_seconds: float | None
) -> tuple[dict[str, Any] | None, dict[str, Any]]:

    del query_time_seconds  # accepted for signature symmetry only; see docstring

    bank = _visible_bank(toolkit)
    lo = anchor_seconds - STAGE1_INJECT_WINDOW_SECONDS
    hi = anchor_seconds + STAGE1_INJECT_WINDOW_SECONDS
    overlapping, scale_used = _finest_scale_overlap(bank, lo, hi)
    if not overlapping:
        return None, {
            "attempted": True, "injected": False,
            "reason": "no bank entries overlap the anchor window at any scale",
        }

    ranked = sorted(
        overlapping,
        key=lambda entry: abs(((float(entry["start"]) + float(entry["end"])) / 2.0) - anchor_seconds),
    )
    kept = ranked[:STAGE1_INJECT_MAX_ENTRIES]

    def _as_evidence(entry: dict[str, Any]) -> dict[str, Any]:
        return {
            "evidence_id": entry.get("memory_id"),
            "start": float(entry["start"]),
            "end": float(entry["end"]),
            "date": entry.get("date"),
            "scale": entry.get("scale"),
            "retrieval_score": 0.0,
            "origin": "explicit_timestamp",
            "text": str(entry.get("text") or ""),
        }

    while kept:
        evidence = [_as_evidence(entry) for entry in kept]
        result = {"status": "ok", "evidence": evidence}
        try:
            compact_result_json(result)
        except ValueError:
            if len(kept) <= 1:
                return None, {
                    "attempted": True, "injected": False,
                    "reason": "even a single injected entry exceeded the per-result history budget",
                }
            kept = kept[:-1]  # drop the farthest-from-anchor entry (ranked ascending by distance)
            continue

        entry_round = {
            "action": STAGE1_INJECT_ACTION,
            "query": (
                f"w66 explicit-timestamp anchor evidence pass around {anchor_seconds:.2f}s "
                f"(+/-{STAGE1_INJECT_WINDOW_SECONDS:.0f}s, scale={scale_used})"
            ),
            "start": round(lo, 2),
            "end": round(hi, 2),
            "result": result,
        }
        return entry_round, {
            "attempted": True, "injected": True, "scale_used": scale_used,
            "n_overlapping_total": len(overlapping), "n_injected": len(kept),
        }

    return None, {"attempted": True, "injected": False, "reason": "no entries survived budget fitting"}


STAGE2_ANCHOR_BAND_SECONDS = 20.0
STAGE2_ANCHOR_FRAME_INTERVAL_SECONDS = 2.5
STAGE2_ANCHOR_FRAMES = int(round((2.0 * STAGE2_ANCHOR_BAND_SECONDS) / STAGE2_ANCHOR_FRAME_INTERVAL_SECONDS))  # 16
STAGE2_ANCHOR_MAX_SEGMENTS = 8
STAGE2_ANCHOR_ACTION = "w66_stage2_inspect_visual_anchor_dense"


def _build_anchor_candidate(toolkit: ReadingToolkit, anchor_seconds: float) -> dict[str, Any]:

    start = max(0.0, anchor_seconds - STAGE2_ANCHOR_BAND_SECONDS)
    end = anchor_seconds + STAGE2_ANCHOR_BAND_SECONDS
    bank = _visible_bank(toolkit)
    full_layer, _scale_used = _coarse_scale_layer(bank)
    date_label = _infer_date_label(full_layer, (start + end) / 2.0) if full_layer else None
    return {
        "start": start,
        "end": end,
        "text": "",
        "date": date_label,
        "retrieval_score": 0.0,
        "source": "explicit_timestamp",
        "origin": "explicit_timestamp",
    }


def _inspect_anchor_window_dense(
    toolkit: ReadingToolkit,
    window: tuple[float, float],
    question: str,
    options: dict[str, str],
    cue: str,
    call_vision: VisionCall,
    calls: dict[str, int],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:

    start, end = window
    candidate = toolkit.visual_candidates(
        question, start=start, end=end,
        limit=STAGE2_ANCHOR_MAX_SEGMENTS, mode="inspect_visual",
    )
    segments = list(candidate.get("segments") or [])
    blocks, _frames, frame_note, transcript = _sample_segments(
        segments, nframes=STAGE2_ANCHOR_FRAMES, radius=0.0, max_segments=STAGE2_ANCHOR_MAX_SEGMENTS,
    )
    if not blocks:
        return None, {
            "start": round(start, 2), "end": round(end, 2), "status": "unavailable",
            "detail": "no resolvable media frames for the dense anchor window",
        }

    calls["vision"] += 1
    prompt = _cue_augmented_prompt(
        visual_tool_prompt("inspect_visual", question, options, frame_note, transcript), cue
    )
    try:
        raw = call_vision(blocks, prompt, VISION_OBSERVATION_MAX_TOKENS)
    except LLMPlanRateLimitError:
        raise
    except Exception as exc:  # operational failure only -- soft-fail, keep the row alive
        return None, {
            "start": round(start, 2), "end": round(end, 2), "status": "error",
            "detail": f"{type(exc).__name__}: {exc}"[:400],
        }
    if not raw or not str(raw).strip():
        return None, {
            "start": round(start, 2), "end": round(end, 2), "status": "empty_response",
            "detail": "empty vision response",
        }

    parsed = _visual_result(raw, frame_note)  # intentionally unguarded -- see docstring above

    entry = {
        "action": STAGE2_ANCHOR_ACTION,
        "query": f"w66 dense anchor inspection of window {start:.2f}-{end:.2f}s",
        "start": round(start, 2),
        "end": round(end, 2),
        "result": {
            "status": "ok",
            "kind": "visual_inspection_of_window",
            "observation": parsed["observation"],
            "uncertainty": parsed["uncertainty"],
            "frame_map": parsed["frame_map"],
        },
    }
    diagnostics = {
        "start": round(start, 2), "end": round(end, 2), "status": "ok",
        "observation": parsed["observation"][:400],
        "focus_frame": parsed["focus_frame"], "focus_cell": parsed["focus_cell"],
    }
    return entry, diagnostics


CORE_POLICY_GATED = deepcopy(W65_CORE_POLICY_GATED)
CORE_POLICY_GATED["name"] = "readfirst_timestamp_anchor_v1"
CORE_POLICY_GATED["parent_core_policy_hash"] = W65_CORE_POLICY_HASH_GATED
CORE_POLICY_GATED["timestamp_anchor"] = {
    "pattern": ANCHOR_PROMPT_VERSION,
    "window_seconds": STAGE1_INJECT_WINDOW_SECONDS,
    "max_entries": STAGE1_INJECT_MAX_ENTRIES,
    "band_seconds": STAGE2_ANCHOR_BAND_SECONDS,
    "frames": STAGE2_ANCHOR_FRAMES,
    "frame_interval_seconds": STAGE2_ANCHOR_FRAME_INTERVAL_SECONDS,
    "max_segments": STAGE2_ANCHOR_MAX_SEGMENTS,
}
CORE_POLICY_HASH_GATED = hashlib.sha256(
    json.dumps(CORE_POLICY_GATED, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()

assert CORE_POLICY_GATED["parent_core_policy_hash"] == W65_CORE_POLICY_HASH_GATED, (
    "The visual policy and its parent hash must match."
)


def run_timestamp_anchored(
    core_input: dict[str, Any],
    toolkit: ReadingToolkit,
    *,
    text_call: TextCall | None = None,
    vision_call: VisionCall | None = None,
) -> dict[str, Any]:

    if not isinstance(toolkit, ReadingToolkit):
        raise TypeError("W-66 Core requires the common opaque W35MemoryToolkit")
    if isinstance(toolkit, TextMaskedToolkit):
        raise TypeError(
            "W-66 Core requires the REAL unmasked toolkit built by the pipeline "
            "factory; it derives the masked Stage-1 toolkit internally"
        )

    question, options = _strict_input(core_input)
    call_text = text_call or _default_text_call
    call_vision = vision_call or _default_vision_call
    query_time_seconds = getattr(toolkit, "_before_key", None)
    real_availability = toolkit.availability()

    media_duration_seconds = _media_duration_seconds(toolkit)
    anchor = parse_playback_anchor(question, media_duration_seconds)

    masked_toolkit = _sibling_toolkit(TextMaskedToolkit, toolkit)
    stage1 = run_reading_loop(core_input, masked_toolkit, text_call=text_call, vision_call=vision_call)
    stage1_answer = norm_answer(stage1["pred"])
    history = _history_from_stage_result(stage1)

    final_context_chars = len(_final_prompt_answer_first(question, options, history, reading_history_text))

    trace: list[dict[str, Any]] = list(stage1["trace"])
    stage1_injected_count = 0
    injection_diag: dict[str, Any] = {"attempted": False}
    if anchor is not None:
        injected_entry, injection_diag = _build_stage1_injection_entry(
            toolkit, anchor["seconds"], query_time_seconds
        )
        if injected_entry is not None:
            history = history + [injected_entry]  # ADDITIVE: a new list, existing rounds all kept
            stage1_injected_count = len((injected_entry.get("result") or {}).get("evidence") or [])
            trace.append(
                {
                    "round": len(trace) + 1,
                    "action": injected_entry["action"],
                    "status": injected_entry["result"]["status"],
                    "start": injected_entry["start"],
                    "end": injected_entry["end"],
                }
            )

    gate_calls = _new_calls_counter()
    gate_result = _final_with_recovery(question, options, history, call_text, gate_calls, reading_history_text)
    gate_answer = norm_answer(gate_result["pred"])
    gate_fired = stage1_answer != gate_answer

    base_calls = dict(stage1["calls"])
    _merge_calls(base_calls, gate_calls)
    base_tool_stats = Counter(masked_toolkit.stats())

    extras: dict[str, Any] = {
        "w65_stage1_answer": stage1_answer,
        "w65_gate_answer2": gate_answer,
        "w65_gate_fired": gate_fired,
        "w65_final_context_chars": final_context_chars,
        "w66_anchor_fired": anchor is not None,
        "w66_anchor_seconds": anchor["seconds"] if anchor is not None else None,
        "w66_anchor_unit": anchor["unit"] if anchor is not None else None,
        "w66_anchor_raw": anchor["raw"] if anchor is not None else None,
        "w66_anchor_rejected_reason": (
            None if anchor is not None else _anchor_rejection_reason(question, media_duration_seconds)
        ),
        "w66_media_duration_seconds": media_duration_seconds,
        "w66_stage1_injected_count": stage1_injected_count,
        "w66_stage1_injection_diagnostics": injection_diag,
        "w66_anchor_window_inspected": False,
    }

    if not gate_fired:
        extras.update(
            {
                "w65_stage": "stage1_not_fired",
                "w65_final_source": "stage1",
                "w65_pair": [],
                "w65_candidate_windows": [],
                "w65_discriminating_cue": "",
                "w65_stage2_observation_count": 0,
                "w65_stage2_vision_calls": 0,
                "w65_double_judgment_answers": [],
                "w65_double_judgment_agree": None,
                "w65_diagnosis": None,
                "w65_stage3_route": "",
                "w65_stage3_vision_calls": 0,
                "w65_n_model_proposed_raw": 0,
                "w65_n_model_proposals_kept": 0,
                "w65_model_origin_inspected": False,
                "w65_answer_changed_from_stage1": False,
            }
        )
        outputs = dict(stage1["stage_outputs"])
        outputs.update(extras)
        return {
            "pred": stage1_answer,
            "selected_stage": stage1["selected_stage"],
            "stage_outputs": outputs,
            "trace": trace,
            "calls": base_calls,
            "tool_stats": dict(base_tool_stats),
            "policy": CORE_POLICY_GATED,
            "policy_hash": CORE_POLICY_HASH_GATED,
            "memory_availability": real_availability,
            **extras,
        }


    pair = sorted([stage1_answer, gate_answer])
    letter_x, letter_y = pair[0], pair[1]
    extras["w65_pair"] = list(pair)

    calls = dict(base_calls)
    tool_stats = Counter(base_tool_stats)

    media_available = int(real_availability.get("media") or 0) > 0
    vision_toolkit = _sibling_toolkit(ReadingToolkit, toolkit)

    if media_available:
        code_candidates, neighbor_pool, selection_diag = _select_candidate_windows(
            history, options, letter_x, letter_y
        )
        for candidate in code_candidates:
            candidate["origin"] = _origin_for_code_candidate(candidate["source"], letter_x, letter_y)
        model_candidates, model_diag = _run_model_proposal_windows(
            question, options, letter_x, letter_y, vision_toolkit, code_candidates,
            query_time_seconds, call_text, calls,
        )
    else:
        code_candidates, neighbor_pool, selection_diag = [], [], {
            "attempted": False, "reason": "no media available for this question",
        }
        model_candidates, model_diag = [], {
            "attempted": False, "reason": "no media available for this question",
        }

    candidate_windows = _merge_candidate_pool(code_candidates, model_candidates, cap=STAGE2_POOL_CAP)

    anchor_candidate: dict[str, Any] | None = None
    if anchor is not None and media_available:
        anchor_candidate = _build_anchor_candidate(vision_toolkit, anchor["seconds"])
        candidate_windows.append(anchor_candidate)

    candidate_windows.sort(key=lambda c: (c["start"], c["end"]))
    for index, candidate in enumerate(candidate_windows):
        candidate["idx"] = index
    text_bookkeeping = _attach_scorable_text(candidate_windows, vision_toolkit, question)

    verified_windows, cue, verify_diag = _run_verification(
        question, options, letter_x, letter_y, candidate_windows, query_time_seconds, call_text, calls
    )
    extras["w65_discriminating_cue"] = cue

    top2 = _top_verified(candidate_windows, verified_windows, STAGE2_INSPECT_COUNT)

    inspect_list = list(top2)
    if anchor_candidate is not None and not any(c is anchor_candidate for c in inspect_list):
        inspect_list.append(anchor_candidate)

    stage2_observations: list[dict[str, Any]] = []
    inspected_keys: set[tuple[float, float]] = set()
    vision_calls_before_stage2 = calls.get("vision", 0)
    for candidate in inspect_list:
        window = (candidate["start"], candidate["end"])
        is_anchor = candidate is anchor_candidate
        if is_anchor:
            entry, diag = _inspect_anchor_window_dense(
                vision_toolkit, window, question, options, cue, call_vision, calls,
            )
            action_label = STAGE2_ANCHOR_ACTION
            extras["w66_anchor_window_inspected"] = entry is not None
        else:
            entry, diag = _inspect_window(
                vision_toolkit, window, question, options, cue, call_vision, calls,
                action_label="w65_stage2_inspect_visual",
            )
            action_label = "w65_stage2_inspect_visual"
        inspected_keys.add((round(window[0], 2), round(window[1], 2)))
        trace.append(
            {
                "round": len(trace) + 1, "action": action_label, "status": diag.get("status"),
                "start": round(window[0], 2), "end": round(window[1], 2),
            }
        )
        if entry is None:
            continue
        history.append(entry)
        stage2_observations.append(
            {
                "start": window[0], "end": window[1], "date": candidate.get("date"),
                "observation": entry["result"]["observation"], "uncertainty": entry["result"]["uncertainty"],
                "focus_frame": diag.get("focus_frame", 1), "focus_cell": diag.get("focus_cell", "center"),
                "candidate_idx": candidate["idx"],
            }
        )

    extras["w65_stage2_observation_count"] = len(stage2_observations)
    extras["w65_stage2_vision_calls"] = calls.get("vision", 0) - vision_calls_before_stage2

    score_by_idx = {w["idx"]: w["score"] for w in verified_windows}
    extras["w65_candidate_windows"] = [
        {
            "idx": c["idx"], "origin": c["origin"], "start": round(c["start"], 2), "end": round(c["end"], 2),
            "source": c["source"], "verify_score": score_by_idx.get(c["idx"]),
            "text_source": c.get("text_source", "evidence"),
            "inspected": (round(c["start"], 2), round(c["end"], 2)) in inspected_keys,
        }
        for c in candidate_windows
    ]
    extras["w65_n_model_proposed_raw"] = int(model_diag.get("n_raw_proposals", 0))
    extras["w65_n_model_proposals_kept"] = sum(1 for c in candidate_windows if c["origin"] == "model_proposal")
    extras["w65_model_origin_inspected"] = any(
        c["origin"] == "model_proposal" and (round(c["start"], 2), round(c["end"], 2)) in inspected_keys
        for c in candidate_windows
    )

    ans1, ans2, dj_diag = _run_double_judgment(
        question, options, history, letter_x, letter_y, query_time_seconds, call_text, calls
    )
    extras["w65_double_judgment_answers"] = [ans1, ans2]
    extras["w65_double_judgment_agree"] = bool(dj_diag["agree"])

    diagnosis: dict[str, Any] | None = None
    if dj_diag["agree"]:
        extras.update(
            {
                "w65_stage": "stage2_double_judgment_agree",
                "w65_final_source": "stage2_double_judgment_agree",
                "w65_diagnosis": None,
                "w65_stage3_route": "",
                "w65_stage3_vision_calls": 0,
            }
        )
        final_pred = ans1
        selected_stage = "w65_stage2_double_judgment_agree"
    else:
        stage3_visual_calls_before = calls.get("vision", 0) + calls.get("zoom", 0)
        diagnosis = _run_diagnosis(
            question, options, letter_x, letter_y, cue, stage2_observations, query_time_seconds, call_text, calls
        )
        extras["w65_diagnosis"] = diagnosis
        route = diagnosis["diagnosis"]
        extras["w65_stage3_route"] = route.lower()

        target_window, target_date = _resolve_target_window(
            diagnosis.get("closest_window_idx"), stage2_observations, candidate_windows
        )

        if route == "WRONG_PLACE":
            fetch_windows = _pick_temporal_zoom_windows(
                candidate_windows, neighbor_pool, inspected_keys, k=STAGE3_TEMPORAL_ZOOM_COUNT
            )
            for window in fetch_windows:
                entry, diag = _inspect_window(
                    vision_toolkit, window, question, options, cue, call_vision, calls,
                    action_label="w65_stage3_temporal_zoom",
                )
                trace.append(
                    {
                        "round": len(trace) + 1, "action": "w65_stage3_temporal_zoom", "status": diag.get("status"),
                        "start": round(window[0], 2), "end": round(window[1], 2),
                    }
                )
                if entry is not None:
                    history.append(entry)
        elif route == "RIGHT_UNCLEAR" and target_window is not None:
            focus_frame, focus_cell = _matching_focus(target_window, stage2_observations)
            entry, diag = _spatial_zoom(
                vision_toolkit, target_window, question, options, cue, call_vision, calls,
                focus_frame=focus_frame, focus_cell=focus_cell,
            )
            trace.append(
                {
                    "round": len(trace) + 1, "action": "w65_stage3_spatial_zoom", "status": diag.get("status"),
                    "start": round(target_window[0], 2), "end": round(target_window[1], 2),
                }
            )
            if entry is not None:
                history.append(entry)

        if target_window is not None:
            transcript_entry = _transcript_zoom_entry(vision_toolkit, target_window, question, target_date)
            history.append(transcript_entry)
            trace.append(
                {
                    "round": len(trace) + 1, "action": "w65_transcript_zoom",
                    "status": transcript_entry["result"]["status"],
                    "start": transcript_entry["start"], "end": transcript_entry["end"],
                }
            )

        extras["w65_stage3_vision_calls"] = (
            calls.get("vision", 0) + calls.get("zoom", 0) - stage3_visual_calls_before
        )

        final_pred = _run_final_judgment(question, options, history, query_time_seconds, call_text, calls)
        extras.update({"w65_stage": "stage3_diagnostic_zoom", "w65_final_source": "stage3_diagnostic_zoom"})
        selected_stage = "w65_stage3_final_after_diagnostic_zoom"

    extras["w65_answer_changed_from_stage1"] = bool(norm_answer(final_pred) != stage1_answer)

    tool_stats += Counter(vision_toolkit.stats())

    stage_outputs = dict(stage1["stage_outputs"])
    stage_outputs.update(extras)
    stage_outputs["w65_selection_diagnostics"] = selection_diag
    stage_outputs["w65_verification_diagnostics"] = verify_diag
    stage_outputs["w65_double_judgment_diagnostics"] = dj_diag
    stage_outputs["w65_stage2_observations"] = list(stage2_observations)
    stage_outputs["w65_model_proposal_diagnostics"] = model_diag
    stage_outputs["w65_text_attachment_diagnostics"] = text_bookkeeping

    return {
        "pred": norm_answer(final_pred),
        "selected_stage": selected_stage,
        "stage_outputs": stage_outputs,
        "trace": trace,
        "calls": calls,
        "tool_stats": dict(tool_stats),
        "policy": CORE_POLICY_GATED,
        "policy_hash": CORE_POLICY_HASH_GATED,
        "memory_availability": real_availability,
        **extras,
    }


__all__ = [
    "CORE_POLICY_GATED",
    "CORE_POLICY_HASH_GATED",
    "parse_playback_anchor",
    "run_timestamp_anchored",
]
