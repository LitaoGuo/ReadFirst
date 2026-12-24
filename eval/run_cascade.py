#!/usr/bin/env python3
"""Read a short transcript first and route unresolved questions to retrieval."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
import sys
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval.harness as pipeline  # noqa: E402
from readfirst.llm import (  # noqa: E402
    LLMPlanRateLimitError,
    chat_text,
    chat_vision,
    normalize_backend,
)
from readfirst.memory.log import parse_srt_blocks  # noqa: E402
from readfirst.retrieval.ego_selective_binding import BUILDER_POLICY, BUILDER_POLICY_HASH  # noqa: E402
from readfirst.reader.evidence_history import (  # noqa: E402
    HISTORY_RESULT_BUDGET,
)
from readfirst.stages.reading_loop import (  # noqa: E402
    StageCallError,
    ReadingToolkit,
    ReadingMemoryFactory,
    _final_prompt_answer_first,
    _final_with_recovery,
    _first_json,
)
from readfirst.stages.timestamp_anchor import (  # noqa: E402
    CORE_POLICY_GATED as _W66_CORE_POLICY,
    run_timestamp_anchored,
)
from readfirst.types import norm_answer  # noqa: E402

BACKEND = normalize_backend()
NATIVE_TRACK_BUDGET_TOKENS = 32_000
CHARS_PER_TOKEN = 4

OFFICIAL_SUB_PREFIX = "This video's subtitles are listed below: \n"
OFFICIAL_OPTION_PROMPT = (
    "Select the best answer to the following multiple-choice question based "
    "on the video and the subtitles. Respond with only the letter (A, B, C, "
    "or D) of the correct option."
)
OFFICIAL_POST_PROMPT = "The best answer is:"
OFFICIAL_MAX_TOKENS = 2048

STAGE0_TEMPLATE = os.getenv("READFIRST_STAGE0_TEMPLATE", "deployed").strip().lower()


def _plain_transcript_text(history: list[dict[str, Any]]) -> str:
    """Subtitle text only. The official template carries no timestamps."""
    lines = []
    for item in history:
        for ev in ((item.get("result") or {}).get("evidence") or []):
            text = str(ev.get("text") or "").strip()
            if text:
                lines.append(text)
    return "\n".join(lines)


def _official_prompt(question: str, options: dict[str, str], history) -> str:
    qblock = str(question) + "\n" + "\n".join(
        f"{k}. {v}" for k, v in sorted(options.items()))
    return (OFFICIAL_SUB_PREFIX + _plain_transcript_text(history) + "\n"
            + OFFICIAL_OPTION_PROMPT + "\n" + qblock + "\n" + OFFICIAL_POST_PROMPT)


def _answer_official(question, options, history, call_text, calls):
    """One call, one letter. Returns (pred, raw)."""
    prompt = _official_prompt(question, options, history)
    for _ in range(3):
        calls["text"] = calls.get("text", 0) + 1
        try:
            raw = call_text(prompt, OFFICIAL_MAX_TOKENS)
        except LLMPlanRateLimitError:
            raise
        except Exception:
            continue
        if not raw:
            continue
        pred = norm_answer(raw)
        if not pred:
            match = re.search(r"\b([ABCD])\b", str(raw).strip()[:400])
            pred = match.group(1) if match else ""
        if pred:
            return pred, str(raw)
    return "", ""


REVIEW_PROMPT = """A reader was given the complete spoken transcript of a video and nothing else, and answered this multiple-choice question from it. Your job is to decide whether the transcript actually settles the question.

Question: {question}
Choices:
{choices}

The reader answered: {answer}
The reader cited: {evidence}

Complete transcript:
{transcript}

Read the transcript yourself before judging. The transcript settles the question when it states, or plainly implies, what the question asks about. It does not settle the question when the answer would rest on what is visible rather than said, on a detail the transcript never mentions, or on which option merely sounds typical.

Return exactly one JSON object and no markdown:
{{"settled": true, "answer": "A"}}
or
{{"settled": false}}
Give your own answer in the settled case, which may differ from the reader's."""

GATE = os.getenv("READFIRST_GATE", "review").strip().lower()

_PROFILE: dict[str, Any] = {}


def _mm_text(prompt: str, max_tokens: int) -> str | None:
    return chat_text(prompt, max_tokens=max_tokens, temperature=0.0, backend=BACKEND)


def _mm_vision(blocks: Sequence[dict[str, Any]], prompt: str,
               max_tokens: int) -> str | None:
    try:
        return chat_vision(blocks, prompt, max_tokens=max_tokens,
                           temperature=0.0, backend=BACKEND, timeout=90)
    except Exception:
        return None


def _stream_id(toolkit: ReadingToolkit) -> str:
    for kind in ("episodic", "visual", "semantic"):
        for record in toolkit._bank.by_type.get(kind, []):
            value = str(record.get("stream_id") or "")
            if value:
                return value
    return ""


def _native_rows(toolkit: ReadingToolkit) -> list[dict[str, Any]]:
    directory = str(_PROFILE.get("subtitle_dir") or "")
    stream = _stream_id(toolkit)
    if not directory or not stream:
        return []
    path = Path(directory) / f"{stream}.srt"
    if not path.exists():
        return []
    before = getattr(toolkit, "_before_key", None)
    rows = []
    for block in parse_srt_blocks(str(path)):
        start = float(block.get("start") or 0.0)
        if before is not None and start > float(before):
            continue
        text = str(block.get("text") or "").strip()
        if text:
            rows.append({"start": start, "end": float(block.get("end") or 0.0),
                         "text": text})
    rows.sort(key=lambda r: r["start"])
    return rows


def _transcript_history(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"action": "read_native_transcript", "query": "",
             "result": {"status": "ok",
                        "evidence": [{"evidence_id": f"T{i:05d}", "start": r["start"],
                                      "end": r["end"], "text": r["text"]}
                                     for i, r in enumerate(rows)]}}]


def _flat_transcript_text(history: list[dict[str, Any]]) -> str:
    """Timestamped lines, nothing else. No compaction, no truncation."""
    lines = []
    for item in history:
        for ev in ((item.get("result") or {}).get("evidence") or []):
            start = float(ev.get("start") or 0.0)
            lines.append("[%02d:%02d] %s" % (int(start // 60), int(start % 60),
                                             str(ev.get("text") or "")))
    return "\n".join(lines) if lines else "(transcript unavailable)"


def _choices_block(options: dict[str, str]) -> str:
    return "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))


CORE_POLICY = dict(_W66_CORE_POLICY)
CORE_POLICY["llm_backend"] = BACKEND
CORE_POLICY["reasoning_model"] = (
    os.getenv("GPT_MODEL", "gpt-5-2025-08-07") if BACKEND == "gpt"
    else os.getenv("MINIMAX_MODEL", "MiniMax-M3"))
CORE_POLICY["stage0_policy"] = "Read a fitting transcript, otherwise retrieve from memory."
CORE_POLICY["native_track_budget_tokens"] = NATIVE_TRACK_BUDGET_TOKENS
CORE_POLICY["stage0_template"] = STAGE0_TEMPLATE
CORE_POLICY["stage0_gate"] = GATE
CORE_POLICY["stage0_gate_definition"] = {
    "review": "a separate reader is asked whether the transcript settles the question",
    "second_opinion": "the answer is derived a second time from the same evidence and "
                      "escalation fires on disagreement",
}[GATE]
CORE_POLICY["escalation_execution"] = "retrieve and inspect evidence for the current question"
CORE_POLICY_HASH = hashlib.sha256(
    json.dumps(CORE_POLICY, ensure_ascii=True, sort_keys=True, default=str).encode("utf-8")
).hexdigest()


def _escalate(core_input, toolkit, kwargs, reason, tokens, stage0_calls):

    result = run_timestamp_anchored(core_input, toolkit, **kwargs)
    calls = dict(result.get("calls") or {})
    for key, value in stage0_calls.items():
        calls[key] = calls.get(key, 0) + value
    result["calls"] = calls
    outputs = dict(result.get("stage_outputs") or {})
    outputs["readfirst_branch"] = "escalated"
    outputs["readfirst_escalation_reason"] = reason
    outputs["readfirst_escalation_source"] = "live"
    outputs["readfirst_native_tokens"] = tokens
    result["stage_outputs"] = outputs
    result["selected_stage"] = "readfirst_escalated_" + str(result.get("selected_stage") or "")
    result["policy_hash"] = CORE_POLICY_HASH
    return result


def _native_result(pred, parsed, review, tokens, rows, toolkit, stage0_calls):
    return {
        "pred": pred,
        "selected_stage": "readfirst_native_transcript",
        "stage_outputs": {
            "readfirst_branch": "native_transcript",
            "readfirst_review": review,
            "readfirst_native_tokens": tokens,
            "readfirst_native_rows": len(rows),
            "readfirst_final": parsed,
        },
        "trace": [{"action": "read_native_transcript", "rows": len(rows),
                   "native_tokens": tokens}],
        "calls": {"controller": 0, "episodic": 0, "semantic": 0,
                  "text": stage0_calls.get("text", 0), "vision": 0, "zoom": 0,
                  "fusion": stage0_calls.get("fusion", 0),
                  "repair": stage0_calls.get("repair", 0)},
        "tool_stats": {"read_native_transcript": 1},
        "memory_availability": toolkit.availability(),
        "policy_hash": CORE_POLICY_HASH,
    }


def run_readfirst(core_input: dict[str, Any], toolkit: ReadingToolkit,
            **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("text_call", _mm_text)
    kwargs.setdefault("vision_call", _mm_vision)
    call_text = kwargs["text_call"]

    rows = _native_rows(toolkit)
    tokens = sum(len(r["text"]) for r in rows) // CHARS_PER_TOKEN
    stage0_calls = {"text": 0, "fusion": 0, "repair": 0}

    if not rows:
        return _escalate(core_input, toolkit, kwargs, "no_native_track", tokens, stage0_calls)
    if tokens > NATIVE_TRACK_BUDGET_TOKENS:
        return _escalate(core_input, toolkit, kwargs, "native_track_too_long", tokens, stage0_calls)

    question = str(core_input["question"])
    options = dict(core_input["options"])
    history = _transcript_history(rows)

    if STAGE0_TEMPLATE == "official":
        first_pred, first_raw = _answer_official(question, options, history,
                                                 call_text, stage0_calls)
        final = {"pred": first_pred, "evidence": "", "raw": first_raw,
                 "responder_stage": "official_template"}
    else:
        try:
            final = _final_with_recovery(question, options, history, call_text,
                                         stage0_calls, _flat_transcript_text)
        except LLMPlanRateLimitError:
            raise
        except Exception:
            return _escalate(core_input, toolkit, kwargs, "responder_failed", tokens, stage0_calls)
        first_pred = norm_answer(final.get("pred"))
    if not first_pred:
        return _escalate(core_input, toolkit, kwargs, "no_usable_answer", tokens, stage0_calls)

    if GATE == "second_opinion":
        second_pred, _ = ("", "")
        if STAGE0_TEMPLATE == "official":
            second_pred, _ = _answer_official(question, options, history,
                                              call_text, stage0_calls)
        else:
            try:
                second = _final_with_recovery(question, options, history, call_text,
                                              stage0_calls, _flat_transcript_text)
                second_pred = norm_answer(second.get("pred"))
            except LLMPlanRateLimitError:
                raise
            except Exception:
                second_pred = ""
        if not second_pred:
            return _escalate(core_input, toolkit, kwargs, "second_opinion_failed",
                             tokens, stage0_calls)
        if second_pred != first_pred:
            return _escalate(core_input, toolkit, kwargs, "second_opinion_disagreed",
                             tokens, stage0_calls)
        parsed = {"answer": first_pred, "first_pass_answer": first_pred,
                  "second_opinion_answer": second_pred, "gate": "second_opinion",
                  "evidence": final.get("evidence"),
                  "responder_stage": final.get("responder_stage")}
        pred = first_pred
        return _native_result(pred, parsed, {}, tokens, rows, toolkit, stage0_calls)

    review: dict[str, Any] = {}
    prompt = REVIEW_PROMPT.format(
        question=question, choices=_choices_block(options), answer=first_pred,
        evidence=str(final.get("evidence") or "(the reader replied with a letter only)")[:800],
        transcript=(_plain_transcript_text(history) if STAGE0_TEMPLATE == "official"
                    else _flat_transcript_text(history)))
    for _ in range(2):
        stage0_calls["text"] += 1
        try:
            raw = call_text(prompt, 400)
        except LLMPlanRateLimitError:
            raise
        except (ValueError, KeyError, TypeError, OSError) as exc:
            review = {"_transport_error": type(exc).__name__}
            continue
        if not raw:
            continue
        review = _first_json(str(raw))
        if "settled" in review:
            break

    settled = bool(review.get("settled"))
    review_pred = norm_answer(review.get("answer"))
    if "settled" not in review:
        return _escalate(core_input, toolkit, kwargs, "review_failed", tokens, stage0_calls)
    if not settled:
        return _escalate(core_input, toolkit, kwargs, "reader_declined", tokens, stage0_calls)

    pred = review_pred or first_pred
    parsed = {"answer": pred, "first_pass_answer": first_pred,
              "review_answer": review_pred, "review_agreed": review_pred == first_pred,
              "evidence": final.get("evidence"),
              "responder_stage": final.get("responder_stage")}

    return _native_result(pred, parsed, review, tokens, rows, toolkit, stage0_calls)


pipeline.RUNTIME_METHOD = "ReadFirst"
pipeline.RUNTIME_VERSION = "0.1.0"
pipeline.RUNTIME_FIELD_PREFIX = "readfirst"
pipeline.RUNTIME_RESULT_STATUS = "release"
pipeline.RUNTIME_TOOLKIT_PROTOCOL = ReadingToolkit.protocol_version
pipeline.RUNTIME_FACTORY = ReadingMemoryFactory
pipeline.RUNTIME_RUN_CORE = run_readfirst
pipeline.BUILDER_POLICY = BUILDER_POLICY
pipeline.BUILDER_POLICY_HASH = BUILDER_POLICY_HASH
pipeline.CORE_POLICY = CORE_POLICY
pipeline.CORE_POLICY_HASH = CORE_POLICY_HASH

os.environ.setdefault("LLM_BACKEND", BACKEND)


def _load_profile() -> None:
    argv = sys.argv
    config = dataset = ""
    for index, value in enumerate(argv):
        if value == "--config" and index + 1 < len(argv):
            config = argv[index + 1]
        if value == "--dataset" and index + 1 < len(argv):
            dataset = argv[index + 1]
    if not config or not dataset:
        return
    spec = json.load(open(config))["datasets"].get(dataset) or {}
    _PROFILE.update(spec.get("memory_builder") or {})


if __name__ == "__main__":
    _load_profile()
    pipeline.main()
