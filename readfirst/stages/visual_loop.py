"""Rank candidate windows, inspect frames and refine unresolved answers."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

from readfirst.llm import LLMPlanRateLimitError
from readfirst.memory.log import parse_scale_seconds
from readfirst.types import TextCall, VisionCall, _first_json, norm_answer
from readfirst.vision.sampling import _sample_segments
from readfirst.reader.iterative_base import _visual_result, visual_tool_prompt
from readfirst.reader.evidence_certificates import _exact_zoom_blocks
from readfirst.stages.reading_loop import (
    CORE_POLICY as W35_CORE_POLICY,
    ReadingToolkit,
    _final_prompt_answer_first,
    _final_with_recovery,
)
from readfirst.stages.text_first_gate import (
    CORE_POLICY_GATED as W48_CORE_POLICY_GATED,
    CORE_POLICY_HASH_GATED as W48_CORE_POLICY_HASH_GATED,
    _new_calls_counter,
)
from readfirst.stages.visual_adjudication import (
    DISTINCT_WINDOW_SECONDS,
    _sample_window,
    _select_anchor_windows,
)
from readfirst.utils.text import content_words  # noqa: E402
from readfirst.stages.time_format import make_history_renderer, render_readable_time  # noqa: E402


VERIFICATION_PROMPT_VERSION = "w65-text-verification-localization-v1"
DIAGNOSIS_PROMPT_VERSION = "w65-diagnostic-zoom-v1"
MODEL_PROPOSAL_PROMPT_VERSION = "w65-model-proposal-v1"

STAGE2_TOP_SCORE_WINDOWS = 2  # step 2(a): top-N highest-retrieval_score windows
STAGE2_MAX_CANDIDATE_WINDOWS = 5  # step 2(a) cap, after dedup -- CODE channel only, unchanged
STAGE2_INSPECT_COUNT = 2  # step 4: top-N verified windows actually inspected
STAGE3_TEMPORAL_ZOOM_COUNT = 2  # step 7 WRONG_PLACE: up to N new windows

TEMPORAL_ZOOM_WIDEN_SECONDS = 60.0
TRANSCRIPT_ZOOM_WIDEN_SECONDS = 120.0

VERIFICATION_MAX_TOKENS = 500
DIAGNOSIS_MAX_TOKENS = 260
MODEL_PROPOSAL_MAX_TOKENS = 400
VISION_OBSERVATION_MAX_TOKENS = 360

_DIAGNOSIS_VALUES = {"WRONG_PLACE", "RIGHT_UNCLEAR", "TEXT_SUFFICIENT"}

COARSE_MAP_SCALE = "1h"  # preferred coarsest layer; falls back per-dataset (see _coarse_scale_layer)
COARSE_MAP_LINE_CAP = 60
COARSE_MAP_TEXT_CHARS = 90  # per-line truncated-text budget, BEFORE the readable-time prefix is added

STAGE2_MODEL_PROPOSAL_MAX = 3  # step 2(b) cap, after validation -- mirrors STAGE2_* sibling constants
STAGE2_POOL_CAP = 7  # merged pool cap: <=5 code + <=3 model, truncated here if both caps are hit at once

MODEL_PROPOSAL_MIN_DURATION = 20.0
MODEL_PROPOSAL_MAX_DURATION = 300.0
MODEL_PROPOSAL_REPAIR_WINDOW = 120.0
MODEL_PROPOSAL_OVERLAP_FRACTION = 0.80  # drop threshold: fraction of the PROPOSAL's own duration

CANDIDATE_TRANSCRIPT_TEXT_CHARS = 400
NO_TEXT_PLACEHOLDER = "(no text available for this range)"


def _merge_calls(target: dict[str, int], addition: dict[str, int]) -> None:
    for key, value in addition.items():
        target[key] = target.get(key, 0) + int(value or 0)


def _gather_evidence_pool(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every search_episodic/search_semantic evidence dict from `history`
    that carries a resolvable (start, end) -- kept as the ORIGINAL dict
    reference (never a stripped copy), so callers can still reach `date`
    (readable-time annotation) and `temporal_context` (step 2(c)) alongside
    `text`/`retrieval_score`. Only ever read, never mutated, by anything in
    this module -- `render_readable_time` always works on a throwaway
    deepcopy of whatever it is handed (see `_readable_annotated_text`), so
    sharing references here is safe."""

    pool: list[dict[str, Any]] = []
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
            pool.append(evidence)
    return pool


def _midpoint(window: tuple[float, float]) -> float:
    return (window[0] + window[1]) / 2.0


def _neighbors_of(evidence: dict[str, Any]) -> list[dict[str, Any]]:

    parent_date = evidence.get("date")
    neighbors: list[dict[str, Any]] = []
    for neighbor in evidence.get("temporal_context") or []:
        if not isinstance(neighbor, dict):
            continue
        start, end = neighbor.get("start"), neighbor.get("end")
        if start is None or end is None:
            continue
        copy = dict(neighbor)
        if not copy.get("date"):
            copy["date"] = parent_date
        neighbors.append(copy)
    return neighbors


def _best_lexical_match(pool: list[dict[str, Any]], option_text: str) -> dict[str, Any] | None:

    if not pool:
        return None

    def key(pair: tuple[int, dict[str, Any]]) -> tuple[int, float, int]:
        index, evidence = pair
        overlap = len(words & content_words(str(evidence.get("text") or "")))
        score = float(evidence.get("retrieval_score") or 0.0)
        return (overlap, score, -index)

    words = content_words(option_text)
    return max(enumerate(pool), key=key)[1]


def _dedup_and_cap(candidates: list[dict[str, Any]], *, cap: int) -> list[dict[str, Any]]:

    kept: list[dict[str, Any]] = []
    midpoints: list[float] = []
    for candidate in candidates:
        midpoint = _midpoint((candidate["start"], candidate["end"]))
        if any(abs(midpoint - other) <= DISTINCT_WINDOW_SECONDS for other in midpoints):
            continue
        kept.append(candidate)
        midpoints.append(midpoint)
        if len(kept) >= cap:
            break
    return kept


def _select_candidate_windows(
    history: list[dict[str, Any]],
    options: dict[str, str],
    letter_x: str,
    letter_y: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:

    pool = _gather_evidence_pool(history)
    diagnostics: dict[str, Any] = {"pool_size": len(pool)}

    def _as_candidate(evidence: dict[str, Any], source: str) -> dict[str, Any]:
        return {
            "start": float(evidence["start"]),
            "end": float(evidence["end"]),
            "text": str(evidence.get("text") or ""),
            "date": evidence.get("date"),
            "retrieval_score": float(evidence.get("retrieval_score") or 0.0),
            "source": source,
        }

    ordered: list[dict[str, Any]] = []
    seed_evidence: list[dict[str, Any]] = []

    top_score_windows = _select_anchor_windows(history, max_windows=STAGE2_TOP_SCORE_WINDOWS)
    lookup: dict[tuple[float, float], dict[str, Any]] = {}
    for evidence in pool:
        key = (round(float(evidence["start"]), 6), round(float(evidence["end"]), 6))
        lookup.setdefault(key, evidence)
    for start, end in top_score_windows:
        evidence = lookup.get((round(start, 6), round(end, 6)))
        if evidence is not None:
            ordered.append(_as_candidate(evidence, "top_score"))
            seed_evidence.append(evidence)
    diagnostics["top_score_windows"] = [[round(s, 2), round(e, 2)] for s, e in top_score_windows]

    lexical_diag: dict[str, Any] = {}
    for letter in (letter_x, letter_y):
        match = _best_lexical_match(pool, options.get(letter, ""))
        if match is not None:
            ordered.append(_as_candidate(match, f"lexical_{letter}"))
            seed_evidence.append(match)
            lexical_diag[letter] = [round(float(match["start"]), 2), round(float(match["end"]), 2)]
        else:
            lexical_diag[letter] = None
    diagnostics["lexical_matches"] = lexical_diag

    all_neighbor_candidates: list[dict[str, Any]] = []
    seen_seed_ids: set[int] = set()
    for evidence in seed_evidence:
        marker = id(evidence)
        if marker in seen_seed_ids:
            continue
        seen_seed_ids.add(marker)
        for neighbor in _neighbors_of(evidence):
            candidate = _as_candidate(neighbor, "neighbor")
            all_neighbor_candidates.append(candidate)
            ordered.append(dict(candidate))
    diagnostics["neighbor_count"] = len(all_neighbor_candidates)
    diagnostics["candidate_count_before_cap"] = len(ordered)

    capped = _dedup_and_cap(ordered, cap=STAGE2_MAX_CANDIDATE_WINDOWS)
    for index, candidate in enumerate(capped):
        candidate["idx"] = index
    diagnostics["candidate_count"] = len(capped)
    return capped, all_neighbor_candidates, diagnostics


def _readable_annotated_text(
    start: float, end: float, date_label: str | None, text: str, query_time_seconds: float | None
) -> str:

    wrapper = [{"result": {"evidence": [{"start": start, "end": end, "date": date_label, "text": text}]}}]
    annotated, _missing = render_readable_time(wrapper, query_time_seconds)
    return str(annotated[0]["result"]["evidence"][0]["text"])


def _truncate(text: Any, limit: int) -> str:
    cleaned = str(text or "").strip()
    return cleaned if len(cleaned) <= limit else cleaned[: max(0, limit - 3)] + "..."


def _coarse_scale_layer(bank: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:

    by_scale: dict[str, list[dict[str, Any]]] = {}
    for entry in bank:
        by_scale.setdefault(str(entry.get("scale") or ""), []).append(entry)
    if not by_scale:
        return [], ""
    chosen_scale = (
        COARSE_MAP_SCALE
        if COARSE_MAP_SCALE in by_scale
        else max(by_scale, key=lambda scale: parse_scale_seconds(scale))
    )
    entries = sorted(by_scale[chosen_scale], key=lambda e: (float(e["start"]), str(e.get("memory_id"))))
    return entries, chosen_scale


def _thin_coarse_layer(entries: list[dict[str, Any]], cap: int) -> tuple[list[dict[str, Any]], bool, int]:
    """Uniform-stride thinning to at most `cap` entries (spec: "thin
    uniformly by stride"). Returns (thinned_entries, was_thinned,
    total_before_thin) -- the caller states `was_thinned`/`total_before_
    thin` in the prompt itself when true, per spec."""

    total = len(entries)
    if total <= cap:
        return entries, False, total
    stride = -(-total // cap)  # ceiling division, avoids importing math for one use
    return entries[::stride][:cap], True, total


def _render_coarse_map_lines(entries: list[dict[str, Any]], query_time_seconds: float | None) -> list[str]:

    if not entries:
        return []
    wrapper = [
        {
            "result": {
                "evidence": [
                    {
                        "start": e["start"], "end": e["end"], "date": e.get("date"),
                        "text": _truncate(e.get("text"), COARSE_MAP_TEXT_CHARS),
                    }
                    for e in entries
                ]
            }
        }
    ]
    annotated, _missing = render_readable_time(wrapper, query_time_seconds)
    return [f"- {ev['text']}" for ev in annotated[0]["result"]["evidence"]]


def _log_span(entries: list[dict[str, Any]]) -> tuple[float, float]:
    """(min start, max end) over the FULL (pre-thinning) coarse-scale
    layer -- computed before thinning so the span never shrinks just
    because the map itself was thinned for prompt-size reasons."""

    return min(float(e["start"]) for e in entries), max(float(e["end"]) for e in entries)


def _infer_date_label(entries: list[dict[str, Any]], point: float) -> str | None:

    if not entries:
        return None
    containing = [e for e in entries if float(e["start"]) <= point <= float(e["end"])]
    pool = containing or entries
    nearest = min(pool, key=lambda e: abs(((float(e["start"]) + float(e["end"])) / 2.0) - point))
    return nearest.get("date")


def _overlap_fraction(a_start: float, a_end: float, b_start: float, b_end: float) -> float:

    intersection = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    duration = a_end - a_start
    return (intersection / duration) if duration > 0 else 0.0


def _validate_and_repair_proposal(
    raw_start: float,
    raw_end: float,
    span: tuple[float, float],
    reference: list[dict[str, Any]],
) -> tuple[tuple[float, float] | None, str]:

    span_start, span_end = span
    start = max(span_start, min(raw_start, span_end))
    end = max(span_start, min(raw_end, span_end))
    if end <= start:
        return None, "degenerate_after_clamp"

    duration = end - start
    if duration < MODEL_PROPOSAL_MIN_DURATION or duration > MODEL_PROPOSAL_MAX_DURATION:
        midpoint = (start + end) / 2.0
        start = max(span_start, midpoint - MODEL_PROPOSAL_REPAIR_WINDOW / 2.0)
        end = min(span_end, midpoint + MODEL_PROPOSAL_REPAIR_WINDOW / 2.0)
        if end <= start:
            return None, "degenerate_after_repair"

    proposal_midpoint = (start + end) / 2.0
    for ref in reference:
        ref_start, ref_end = float(ref["start"]), float(ref["end"])
        if _overlap_fraction(start, end, ref_start, ref_end) > MODEL_PROPOSAL_OVERLAP_FRACTION:
            return None, "overlap_gt_80pct"
        ref_midpoint = (ref_start + ref_end) / 2.0
        if abs(proposal_midpoint - ref_midpoint) <= DISTINCT_WINDOW_SECONDS:
            return None, "midpoint_within_30s"

    return (start, end), "kept"


def _model_proposal_prompt(
    question: str,
    letter_x: str,
    option_x: str,
    letter_y: str,
    option_y: str,
    span_start: float,
    span_end: float,
    coarse_scale: str,
    coarse_lines: list[str],
    thinned: bool,
    total_before_thin: int,
    covered_labels: list[str],
) -> str:
    thin_note = (
        f" (uniformly thinned from {total_before_thin} total {coarse_scale}-scale entries to fit this cap)"
        if thinned
        else ""
    )
    map_block = "\n".join(coarse_lines) if coarse_lines else "(no coarse-scale entries visible)"
    covered_block = "\n".join(covered_labels) if covered_labels else "(nothing yet -- propose anywhere in span)"
    return (
        "You are a time-range proposer for a shared long-video memory Agent, run BEFORE any new "
        "vision call. A keyword-retrieval stage already searched this log and produced some candidate "
        "windows, but keyword retrieval structurally cannot reach every relevant moment. Below is a "
        "COARSE MAP instead -- a complete, evenly-sampled enumeration of this log's own coarsest "
        f"summary layer ({coarse_scale}-scale){thin_note}, NOT a search result -- use it to reason "
        "about where in the timeline the disagreement might actually be settled, including times the "
        "retrieval below never surfaced.\n\n"
        f"Question: {question}\n"
        f"Candidate {letter_x}: {option_x}\n"
        f"Candidate {letter_y}: {option_y}\n\n"
        f"Log span: {span_start:.0f}s to {span_end:.0f}s.\n\n"
        f"Coarse map ({len(coarse_lines)} lines):\n{map_block}\n\n"
        f"Already covered by retrieval -- propose COMPLEMENTARY ranges, not these:\n{covered_block}\n\n"
        "Tool mode: w65_model_proposal\n"
        "Propose up to 3 NEW time ranges (raw seconds, within the log span, each roughly 20-300s long) "
        "most likely to settle the disagreement. Return exactly one JSON object: "
        '{"proposals":[{"start":<sec>,"end":<sec>,"why":"<=15 words"}, ... up to 3]}'
    )


def _parse_model_proposals(raw: str) -> list[dict[str, Any]] | None:
    value = _first_json(raw)
    proposals = value.get("proposals")
    if not isinstance(proposals, list):
        return None
    parsed: list[dict[str, Any]] = []
    for item in proposals[:STAGE2_MODEL_PROPOSAL_MAX]:
        if not isinstance(item, dict):
            continue
        try:
            start, end = float(item.get("start")), float(item.get("end"))
        except (TypeError, ValueError):
            continue
        parsed.append({"start": start, "end": end, "why": str(item.get("why") or "").strip()[:200]})
    return parsed  # possibly [] -- a well-formed empty list is "zero proposals", not a parse failure


def _run_model_proposal_windows(
    question: str,
    options: dict[str, str],
    letter_x: str,
    letter_y: str,
    toolkit: ReadingToolkit,
    code_candidates: list[dict[str, Any]],
    query_time_seconds: float | None,
    call_text: TextCall,
    calls: dict[str, int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:

    bank = [e for e in toolkit._bank.by_type["episodic"] if toolkit._visible(e)]
    full_layer, scale_used = _coarse_scale_layer(bank)
    if not full_layer:
        return [], {"attempted": False, "reason": "no coarse-scale bank entries visible for this row"}

    span = _log_span(full_layer)
    thinned_layer, was_thinned, total_before_thin = _thin_coarse_layer(full_layer, COARSE_MAP_LINE_CAP)
    coarse_lines = _render_coarse_map_lines(thinned_layer, query_time_seconds)
    covered_labels = [
        _readable_annotated_text(c["start"], c["end"], c.get("date"), "", query_time_seconds)
        for c in code_candidates
    ]
    prompt = _model_proposal_prompt(
        question, letter_x, options.get(letter_x, ""), letter_y, options.get(letter_y, ""),
        span[0], span[1], scale_used, coarse_lines, was_thinned, total_before_thin, covered_labels,
    )

    def _attempt() -> list[dict[str, Any]] | None:
        calls["text"] += 1
        try:
            raw = call_text(prompt, MODEL_PROPOSAL_MAX_TOKENS)
        except LLMPlanRateLimitError:
            raise
        except Exception:
            return None
        return _parse_model_proposals(raw or "")

    parsed = _attempt()
    retried = False
    if parsed is None:
        retried = True
        calls["repair"] += 1
        parsed = _attempt()

    base_diag = {
        "coarse_map_scale": scale_used,
        "coarse_map_lines": len(coarse_lines),
        "coarse_map_thinned": was_thinned,
        "coarse_map_total_before_thin": total_before_thin,
        "log_span": [round(span[0], 2), round(span[1], 2)],
    }
    if parsed is None:
        return [], {
            **base_diag, "attempted": True, "parsed": False, "retried": retried,
            "reason": "model proposal call unparseable after 1 retry; proceeding with code channel alone",
            "n_raw_proposals": 0, "n_kept": 0,
        }

    reference = list(code_candidates)
    accepted: list[dict[str, Any]] = []
    drop_reasons: list[str] = []
    for item in parsed:
        window, reason = _validate_and_repair_proposal(item["start"], item["end"], span, reference)
        drop_reasons.append(reason)
        if window is None:
            continue
        start, end = window
        candidate = {
            "start": round(start, 2), "end": round(end, 2), "text": "",
            "date": _infer_date_label(full_layer, (start + end) / 2.0),
            "retrieval_score": 0.0, "source": "model_proposal", "origin": "model_proposal",
            "model_why": item["why"],
        }
        accepted.append(candidate)
        reference.append(candidate)  # grows the reference set -- see _validate_and_repair_proposal docstring

    return accepted, {
        **base_diag, "attempted": True, "parsed": True, "retried": retried,
        "n_raw_proposals": len(parsed), "n_kept": len(accepted), "drop_reasons": drop_reasons,
    }


_CODE_ORIGIN_BY_SOURCE = {"top_score": "code_score", "neighbor": "code_neighbor"}


def _origin_for_code_candidate(source: str, letter_x: str, letter_y: str) -> str:

    if source == f"lexical_{letter_x}":
        return "code_support_a1"
    if source == f"lexical_{letter_y}":
        return "code_support_a2"
    return _CODE_ORIGIN_BY_SOURCE.get(source, source)


def _merge_candidate_pool(
    code_candidates: list[dict[str, Any]], model_candidates: list[dict[str, Any]], *, cap: int
) -> list[dict[str, Any]]:

    pool = list(code_candidates)
    for candidate in model_candidates:
        if len(pool) >= cap:
            break
        pool.append(candidate)
    return pool


def _candidate_text_from_transcript(toolkit: ReadingToolkit, start: float, end: float, question: str) -> str:

    sampling = W35_CORE_POLICY["visual_sampling"]
    candidate = toolkit.visual_candidates(
        question, start=start, end=end,
        limit=int(W35_CORE_POLICY["tool_policy"]["visual_candidate_segments"]),
        mode="inspect_visual",
    )
    segments = list(candidate.get("segments") or [])
    _blocks, _frames, _frame_note, transcript = _sample_segments(
        segments, nframes=int(sampling["inspection_frames"]), radius=0.0,
        max_segments=int(sampling["inspection_segments"]),
    )
    return transcript or ""


def _attach_scorable_text(
    pool: list[dict[str, Any]], toolkit: ReadingToolkit, question: str
) -> dict[str, int]:

    counts = {"evidence": 0, "transcript": 0, "none": 0}
    for candidate in pool:
        if str(candidate.get("text") or "").strip():
            candidate["text_source"] = "evidence"
            counts["evidence"] += 1
            continue
        transcript = _candidate_text_from_transcript(
            toolkit, candidate["start"], candidate["end"], question
        ).strip()
        if transcript:
            candidate["text"] = _truncate(transcript, CANDIDATE_TRANSCRIPT_TEXT_CHARS)
            candidate["text_source"] = "transcript"
            counts["transcript"] += 1
        else:
            candidate["text"] = NO_TEXT_PLACEHOLDER
            candidate["text_source"] = "none"
            counts["none"] += 1
    return counts


def _verification_prompt(
    question: str,
    letter_x: str,
    option_x: str,
    letter_y: str,
    option_y: str,
    window_labels: list[str],
) -> str:
    numbered = "\n".join(f"[{index}] {label}" for index, label in enumerate(window_labels))
    return (
        "You are a text-evidence verifier for a shared long-video memory Agent, run BEFORE any new "
        "vision call. Two independent text-only passes over the same retrieved evidence disagreed "
        "between exactly two candidate options. Read the candidate evidence windows below (text only, "
        "no images yet) and judge how likely each window is to visually settle the disagreement if it "
        "were inspected. Score every window from 0 (irrelevant to the disagreement) to 10 (certain to "
        "resolve it). Also name the single visual detail that would distinguish the two candidates.\n\n"
        f"Question: {question}\n"
        f"Candidate {letter_x}: {option_x}\n"
        f"Candidate {letter_y}: {option_y}\n\n"
        f"Tool mode: w65_text_verification_localization\nCandidate evidence windows:\n{numbered}\n\n"
        "Return exactly one JSON object: "
        '{"windows":[{"idx":0,"score":7,"reason":"brief"}],'
        '"discriminating_cue":"one sentence: the visual detail that would distinguish the two options"}'
    )


def _parse_verification(raw: str, n_windows: int) -> dict[str, Any] | None:
    value = _first_json(raw)
    windows = value.get("windows")
    if not isinstance(windows, list) or not windows:
        return None
    parsed_windows: list[dict[str, Any]] = []
    for item in windows:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("idx"))
            score = float(item.get("score"))
        except (TypeError, ValueError):
            continue
        if not (0 <= idx < n_windows):
            continue
        parsed_windows.append({"idx": idx, "score": score, "reason": str(item.get("reason") or "")[:400]})
    if not parsed_windows:
        return None
    cue = str(value.get("discriminating_cue") or "").strip()[:400]
    return {"windows": parsed_windows, "discriminating_cue": cue}


def _run_verification(
    question: str,
    options: dict[str, str],
    letter_x: str,
    letter_y: str,
    candidate_windows: list[dict[str, Any]],
    query_time_seconds: float | None,
    call_text: TextCall,
    calls: dict[str, int],
) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """Step 3: ONE strict-JSON MiniMax text call scoring every candidate
    window's likelihood of settling the text-stage disagreement, plus a
    single discriminating-cue sentence. Parsed defensively with one retry
    (a second, identical call); on total failure, falls back to the SAME
    top-``STAGE2_TOP_SCORE_WINDOWS`` windows step 2(a) already found
    (synthetic descending scores so the top-2 selection downstream stays
    well-defined) and an empty cue, per this task's spec."""

    if not candidate_windows:
        return [], "", {"attempted": False, "reason": "no_candidate_windows"}

    window_labels = [
        _readable_annotated_text(c["start"], c["end"], c.get("date"), c["text"], query_time_seconds)
        for c in candidate_windows
    ]
    prompt = _verification_prompt(
        question, letter_x, options.get(letter_x, ""), letter_y, options.get(letter_y, ""), window_labels
    )

    def _attempt() -> dict[str, Any] | None:
        calls["text"] += 1
        try:
            raw = call_text(prompt, VERIFICATION_MAX_TOKENS)
        except LLMPlanRateLimitError:
            raise
        except Exception:
            return None
        return _parse_verification(raw or "", len(candidate_windows))

    parsed = _attempt()
    retried = False
    if parsed is None:
        retried = True
        calls["repair"] += 1
        parsed = _attempt()

    if parsed is None:
        fallback_candidates = [c for c in candidate_windows if c["source"] == "top_score"][:STAGE2_TOP_SCORE_WINDOWS]
        if not fallback_candidates:
            fallback_candidates = candidate_windows[:STAGE2_TOP_SCORE_WINDOWS]
        fallback_windows = [
            {"idx": c["idx"], "score": float(len(fallback_candidates) - position), "reason": "verification_parse_failed_fallback"}
            for position, c in enumerate(fallback_candidates)
        ]
        return fallback_windows, "", {
            "attempted": True, "parsed": False, "retried": retried,
            "reason": "verification call unparseable after 1 retry; fell back to top-score windows",
        }

    return parsed["windows"], parsed["discriminating_cue"], {
        "attempted": True, "parsed": True, "retried": retried, "windows": parsed["windows"],
    }


def _top_verified(
    candidate_windows: list[dict[str, Any]], verified_windows: list[dict[str, Any]], k: int
) -> list[dict[str, Any]]:
    by_idx = {c["idx"]: c for c in candidate_windows}
    ranked = sorted(verified_windows, key=lambda w: (-w["score"], w["idx"]))
    picked: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in ranked:
        idx = item["idx"]
        if idx in seen or idx not in by_idx:
            continue
        seen.add(idx)
        picked.append(by_idx[idx])
        if len(picked) >= k:
            break
    return picked


def _cue_augmented_prompt(base_prompt: str, cue: str) -> str:

    if not cue:
        return base_prompt
    return f"{base_prompt}\nPriority cue: {cue}"


def _inspect_window(
    toolkit: ReadingToolkit,
    window: tuple[float, float],
    question: str,
    options: dict[str, str],
    cue: str,
    call_vision: VisionCall,
    calls: dict[str, int],
    *,
    action_label: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:

    start, end = window
    blocks, frame_note, transcript = _sample_window(toolkit, window, question)
    if not blocks:
        return None, {
            "start": round(start, 2), "end": round(end, 2), "status": "unavailable",
            "detail": "no resolvable media frames for this window",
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
        "action": action_label,
        "query": f"w65 inspection of window {start:.2f}-{end:.2f}s",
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


def _spatial_zoom(
    toolkit: ReadingToolkit,
    window: tuple[float, float],
    question: str,
    options: dict[str, str],
    cue: str,
    call_vision: VisionCall,
    calls: dict[str, int],
    *,
    focus_frame: int,
    focus_cell: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:

    start, end = window
    sampling = W35_CORE_POLICY["visual_sampling"]
    candidate = toolkit.visual_candidates(
        question,
        start=start,
        end=end,
        limit=int(W35_CORE_POLICY["tool_policy"]["zoom_candidate_segments"]),
        mode="zoom",
    )
    segments = list(candidate.get("segments") or [])
    _, seed_frames, _, _ = _sample_segments(
        segments,
        nframes=int(sampling["zoom_seed_frames"]),
        radius=0.0,
        max_segments=int(sampling["zoom_segments"]),
    )
    if not seed_frames:
        return None, {
            "start": round(start, 2), "end": round(end, 2), "status": "unavailable",
            "detail": "no seed frames resolvable for zoom",
        }

    clamped_focus = max(1, min(int(focus_frame or 1), len(seed_frames)))
    blocks, frame_note, transcript = _exact_zoom_blocks(segments, seed_frames, clamped_focus, focus_cell)
    if not blocks:
        return None, {
            "start": round(start, 2), "end": round(end, 2), "status": "unavailable",
            "detail": "no zoom blocks resolvable",
        }

    calls["zoom"] += 1
    prompt = _cue_augmented_prompt(visual_tool_prompt("zoom", question, options, frame_note, transcript), cue)
    try:
        raw = call_vision(blocks, prompt, VISION_OBSERVATION_MAX_TOKENS)
    except LLMPlanRateLimitError:
        raise
    except Exception as exc:
        return None, {
            "start": round(start, 2), "end": round(end, 2), "status": "error",
            "detail": f"{type(exc).__name__}: {exc}"[:400],
        }
    if not raw or not str(raw).strip():
        return None, {
            "start": round(start, 2), "end": round(end, 2), "status": "empty_response",
            "detail": "empty vision response",
        }

    parsed = _visual_result(raw, frame_note)  # intentionally unguarded -- see _inspect_window docstring

    entry = {
        "action": "w65_stage3_spatial_zoom",
        "query": f"w65 spatial zoom escalation on window {start:.2f}-{end:.2f}s",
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
    }
    return entry, diagnostics


def _transcript_zoom_entry(
    toolkit: ReadingToolkit,
    window: tuple[float, float],
    question: str,
    date_label: str | None,
) -> dict[str, Any]:

    start = max(0.0, window[0] - TRANSCRIPT_ZOOM_WIDEN_SECONDS)
    end = window[1] + TRANSCRIPT_ZOOM_WIDEN_SECONDS
    sampling = W35_CORE_POLICY["visual_sampling"]
    candidate = toolkit.visual_candidates(
        question,
        start=start,
        end=end,
        limit=int(W35_CORE_POLICY["tool_policy"]["visual_candidate_segments"]),
        mode="inspect_visual",
    )
    segments = list(candidate.get("segments") or [])
    _blocks, _frames, _frame_note, transcript = _sample_segments(
        segments,
        nframes=int(sampling["inspection_frames"]),
        radius=0.0,
        max_segments=int(sampling["inspection_segments"]),
    )
    text = transcript or "(no local transcript text available in the widened window)"
    return {
        "action": "w65_transcript_zoom",
        "query": f"local transcript widened +/-{TRANSCRIPT_ZOOM_WIDEN_SECONDS:.0f}s around {window[0]:.2f}-{window[1]:.2f}s",
        "start": round(start, 2),
        "end": round(end, 2),
        "result": {
            "status": "ok" if transcript else "unavailable",
            "evidence": [
                {
                    "evidence_id": "w65_transcript_widened",
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "date": date_label,
                    "text": text,
                    "retrieval_score": 0.0,
                }
            ],
        },
    }


def _double_judgment_prompt_builder(letter_x: str, letter_y: str):

    def builder(
        question: str, options: dict[str, str], history: list[dict[str, Any]], history_renderer
    ) -> str:
        base = _final_prompt_answer_first(question, options, history, history_renderer)
        return base + (
            f"\n\nContext: the text-only stage was torn between {letter_x} and {letter_y}; "
            "you may answer outside these two only with explicit evidence."
        )

    return builder


def _run_double_judgment(
    question: str,
    options: dict[str, str],
    history: list[dict[str, Any]],
    letter_x: str,
    letter_y: str,
    query_time_seconds: float | None,
    call_text: TextCall,
    calls: dict[str, int],
) -> tuple[str, str, dict[str, Any]]:

    annotated, missing = render_readable_time(history, query_time_seconds)
    renderer = make_history_renderer(query_time_seconds)
    builder = _double_judgment_prompt_builder(letter_x, letter_y)

    calls_1 = _new_calls_counter()
    result1 = _final_with_recovery(question, options, annotated, call_text, calls_1, renderer, prompt_builder=builder)
    ans1 = norm_answer(result1.get("pred"))

    calls_2 = _new_calls_counter()
    result2 = _final_with_recovery(question, options, annotated, call_text, calls_2, renderer, prompt_builder=builder)
    ans2 = norm_answer(result2.get("pred"))

    _merge_calls(calls, calls_1)
    _merge_calls(calls, calls_2)

    return ans1, ans2, {
        "delta_missing": missing,
        "answers": [ans1, ans2],
        "agree": bool(ans1) and ans1 == ans2,
    }


def _run_final_judgment(
    question: str,
    options: dict[str, str],
    history: list[dict[str, Any]],
    query_time_seconds: float | None,
    call_text: TextCall,
    calls: dict[str, int],
) -> str:
    """Step 8: one more PLAIN (no pair-note wrapper -- the Stage-3
    escalation may have moved evidence outside the original pair)
    ``_final_with_recovery`` call over the fully augmented, readable-time-
    annotated history. Committed unconditionally by the caller."""

    annotated, _missing = render_readable_time(history, query_time_seconds)
    renderer = make_history_renderer(query_time_seconds)
    final_calls = _new_calls_counter()
    result = _final_with_recovery(question, options, annotated, call_text, final_calls, renderer)
    _merge_calls(calls, final_calls)
    return norm_answer(result.get("pred"))


def _diagnosis_prompt(
    question: str,
    letter_x: str,
    option_x: str,
    letter_y: str,
    option_y: str,
    cue: str,
    observation_labels: list[str],
) -> str:
    numbered = (
        "\n".join(f"[{index}] {label}" for index, label in enumerate(observation_labels))
        or "(no visual observations were made)"
    )
    return (
        "You are a diagnostic step for a shared long-video memory Agent. Two independent joint "
        "text+vision fusion judgments, made over the SAME evidence, still disagreed between exactly "
        "two candidate options -- your job is not to answer, only to diagnose WHY the vision already "
        "gathered failed to settle it, so the Agent knows what to try next. Choose exactly one: "
        "WRONG_PLACE (the inspected window(s) are probably not where the distinguishing moment is -- "
        "look at a different time), RIGHT_UNCLEAR (an inspected window is probably the right moment but "
        "the evidence gathered there is too coarse or ambiguous -- look more closely at the SAME "
        "moment), or TEXT_SUFFICIENT (no further vision is likely to help; the disagreement is not a "
        "perception gap).\n\n"
        f"Question: {question}\n"
        f"Candidate {letter_x}: {option_x}\n"
        f"Candidate {letter_y}: {option_y}\n"
        f"Discriminating cue identified earlier: {cue or '(none identified)'}\n\n"
        f"Tool mode: w65_diagnostic_zoom\nStage-2 visual observations (not raw frames):\n{numbered}\n\n"
        "Return exactly one JSON object: "
        '{"diagnosis":"WRONG_PLACE","closest_window_idx":0,"why":"<=20 words"}'
        " (closest_window_idx indexes the observation list above -- the window closest to right if "
        "RIGHT_UNCLEAR, or null if none applies/TEXT_SUFFICIENT)"
    )


def _parse_diagnosis(raw: str, n_observations: int) -> dict[str, Any] | None:
    value = _first_json(raw)
    diagnosis = str(value.get("diagnosis") or "").strip().upper()
    if diagnosis not in _DIAGNOSIS_VALUES:
        return None
    raw_idx = value.get("closest_window_idx")
    idx: int | None = None
    if raw_idx is not None:
        try:
            candidate_idx = int(raw_idx)
        except (TypeError, ValueError):
            candidate_idx = None
        if candidate_idx is not None and 0 <= candidate_idx < n_observations:
            idx = candidate_idx
    why = str(value.get("why") or "").strip()[:240]
    return {"diagnosis": diagnosis, "closest_window_idx": idx, "why": why}


def _run_diagnosis(
    question: str,
    options: dict[str, str],
    letter_x: str,
    letter_y: str,
    cue: str,
    stage2_observations: list[dict[str, Any]],
    query_time_seconds: float | None,
    call_text: TextCall,
    calls: dict[str, int],
) -> dict[str, Any]:

    labels = [
        _readable_annotated_text(
            obs["start"],
            obs["end"],
            obs.get("date"),
            f"observation: {obs.get('observation', '')}; uncertainty: {obs.get('uncertainty', '')}",
            query_time_seconds,
        )
        for obs in stage2_observations
    ]
    prompt = _diagnosis_prompt(
        question, letter_x, options.get(letter_x, ""), letter_y, options.get(letter_y, ""), cue, labels
    )

    def _attempt() -> dict[str, Any] | None:
        calls["text"] += 1
        try:
            raw = call_text(prompt, DIAGNOSIS_MAX_TOKENS)
        except LLMPlanRateLimitError:
            raise
        except Exception:
            return None
        return _parse_diagnosis(raw or "", len(stage2_observations))

    parsed = _attempt()
    if parsed is None:
        calls["repair"] += 1
        parsed = _attempt()
    if parsed is None:
        return {
            "diagnosis": "TEXT_SUFFICIENT",
            "closest_window_idx": None,
            "why": "diagnosis call unparseable after 1 retry; defaulted to text-sufficient (no further vision escalation)",
            "parsed": False,
        }
    parsed["parsed"] = True
    return parsed


def _resolve_target_window(
    closest_idx: int | None,
    stage2_observations: list[dict[str, Any]],
    candidate_windows: list[dict[str, Any]],
) -> tuple[tuple[float, float] | None, str | None]:

    if closest_idx is not None and 0 <= closest_idx < len(stage2_observations):
        obs = stage2_observations[closest_idx]
        return (obs["start"], obs["end"]), obs.get("date")
    if stage2_observations:
        obs = stage2_observations[0]
        return (obs["start"], obs["end"]), obs.get("date")
    if candidate_windows:
        top = candidate_windows[0]
        return (top["start"], top["end"]), top.get("date")
    return None, None


def _matching_focus(window: tuple[float, float], stage2_observations: list[dict[str, Any]]) -> tuple[int, str]:
    key = (round(window[0], 2), round(window[1], 2))
    for obs in stage2_observations:
        if (round(obs["start"], 2), round(obs["end"], 2)) == key:
            return int(obs.get("focus_frame") or 1), str(obs.get("focus_cell") or "center")
    return 1, "center"


def _pick_temporal_zoom_windows(
    candidate_windows: list[dict[str, Any]],
    neighbor_pool: list[dict[str, Any]],
    inspected_keys: set[tuple[float, float]],
    *,
    k: int,
) -> list[tuple[float, float]]:

    def _is_new(window: tuple[float, float]) -> bool:
        return (round(window[0], 2), round(window[1], 2)) not in inspected_keys

    uninspected = [{"start": c["start"], "end": c["end"]} for c in candidate_windows if _is_new((c["start"], c["end"]))]
    picked = _dedup_and_cap(uninspected, cap=k)
    if picked:
        return [(c["start"], c["end"]) for c in picked]

    reserve = neighbor_pool or [{"start": s, "end": e} for s, e in inspected_keys]
    widened = [
        {"start": max(0.0, c["start"] - TEMPORAL_ZOOM_WIDEN_SECONDS), "end": c["end"] + TEMPORAL_ZOOM_WIDEN_SECONDS}
        for c in reserve
    ]
    picked = _dedup_and_cap(widened, cap=k)
    return [(c["start"], c["end"]) for c in picked]


CORE_POLICY_GATED = deepcopy(W48_CORE_POLICY_GATED)
CORE_POLICY_GATED["name"] = "readfirst_visual_loop_v1"
CORE_POLICY_GATED["parent_core_policy_hash"] = W48_CORE_POLICY_HASH_GATED
CORE_POLICY_GATED["visual_loop"] = {
    "trigger": "answer_disagreement",
    "retrieved_windows": STAGE2_TOP_SCORE_WINDOWS,
    "candidate_limit": STAGE2_MAX_CANDIDATE_WINDOWS,
    "proposal_limit": STAGE2_MODEL_PROPOSAL_MAX,
    "pool_limit": STAGE2_POOL_CAP,
    "inspect_count": STAGE2_INSPECT_COUNT,
    "coarse_map": [COARSE_MAP_SCALE, COARSE_MAP_LINE_CAP, COARSE_MAP_TEXT_CHARS],
    "proposal_prompt": MODEL_PROPOSAL_PROMPT_VERSION,
    "verification_prompt": VERIFICATION_PROMPT_VERSION,
    "diagnosis_prompt": DIAGNOSIS_PROMPT_VERSION,
    "new_windows": STAGE3_TEMPORAL_ZOOM_COUNT,
    "temporal_zoom_seconds": TEMPORAL_ZOOM_WIDEN_SECONDS,
    "transcript_zoom_seconds": TRANSCRIPT_ZOOM_WIDEN_SECONDS,
}
CORE_POLICY_HASH_GATED = hashlib.sha256(
    json.dumps(CORE_POLICY_GATED, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


__all__ = [
    "CORE_POLICY_GATED",
    "CORE_POLICY_HASH_GATED",
]
