#!/usr/bin/env python3
"""Build answer-free, timestamped semantic memory with MiniMax.

The builder reads only EgoLife transcript and dense-caption streams. It never
opens QA annotations. Consecutive fine event slots are converted into durable
relationship, habit, preference, capability, and stable-context facts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import threading
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from readfirst.llm import (  # noqa: E402
    chat_messages_response,
    has_api_key,
    missing_api_key_message,
    model_name,
)
from readfirst.memory.log import compile_egor1_bundle  # noqa: E402
from readfirst.memory.bank import _from_entry  # noqa: E402
from readfirst.memory.event_slots import _compose_fine_event_slots  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
if load_dotenv is not None:
    load_dotenv(ROOT / ".env", override=False)
    load_dotenv(ROOT / ".env.example", override=False)


SUBJECTS = (
    "A1_JAKE",
    "A2_ALICE",
    "A3_TASHA",
    "A4_LUCIA",
    "A5_KATRINA",
    "A6_SHURE",
)
FACT_KINDS = {
    "relationship",
    "habit",
    "preference",
    "capability",
    "stable_attribute",
    "stable_context",
}

SYSTEM_PROMPT = """You construct long-term semantic memory from a chronological block of timestamped multimodal event notes.

Extract only answer-independent, evidence-supported knowledge that remains useful beyond one transient event:
- persistent social relationships or roles;
- repeated habits, routines, preferences, and dislikes;
- demonstrated capabilities;
- stable attributes or recurring locations/context.

Do not answer any question. Do not invent motives, identities, frequencies, or facts that the notes do not support. Prefer facts supported by multiple notes, but a single explicit statement may support a clear role, preference, capability, or stable attribute. A purchase, proposed plan, or one-time action remains an episodic event: never relabel it as a habit or stable attribute just to include it. Keep named people distinct. Use concise canonical triples and merge duplicates inside this block. Aim for broad coverage of all genuinely durable facts.

Return JSON only:
{"facts":[{"subject":"...","predicate":"...","object":"...","kind":"relationship|habit|preference|capability|stable_attribute|stable_context","evidence":[0,2]}]}

Each evidence index must refer to a supplied event note. Return {"facts":[]} when no durable fact is supported."""

BUILDER_POLICY = {
    "name": "w11_minimax_answer_free_semantic_extraction_v1",
    "answer_free": True,
    "question_conditioned": False,
    "qa_annotations_opened": False,
    "source": "w9_composed_30sec_dialogue_visual_events",
    "grouping": "ten_consecutive_fine_events_within_stream",
    "semantic_model_backend": "minimax",
    "embedding_or_vector_model": False,
    "fact_kinds": sorted(FACT_KINDS),
    "evidence_required": True,
    "empty_fact_confirmation_calls": 1,
    "api_failure_recovery": "recursive_event_boundary_bisection",
    "partial_failure_policy": "retain_supported_facts_and_report_failed_leaves",
    "prompt": SYSTEM_PROMPT,
}
BUILDER_POLICY_HASH = hashlib.sha256(
    json.dumps(BUILDER_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


def _stable_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def source_groups(
    caption_root: str,
    media_root: str,
    subject: str,
    *,
    period: int = 10,
) -> tuple[list[dict[str, Any]], str]:
    """Return deterministic consecutive event groups and their source hash."""

    if period <= 0:
        raise ValueError("period must be positive")
    bundle = compile_egor1_bundle(
        caption_root,
        subject,
        video_dir=media_root,
        granularities=["30sec"],
    )
    records = _compose_fine_event_slots(
        [_from_entry(entry) for entry in bundle.entries if entry.text_available]
    )
    fine = sorted(
        (record for record in records if record.get("scale") == "30sec"),
        key=lambda record: (
            str(record["stream_id"]),
            float(record["start"]),
            str(record["memory_id"]),
        ),
    )
    source_hash = _stable_hash(
        [
            {
                "memory_id": record["memory_id"],
                "stream_id": record["stream_id"],
                "start": record["start"],
                "end": record["end"],
                "text": record["text"],
            }
            for record in fine
        ]
    )

    by_stream: dict[str, list[dict[str, Any]]] = {}
    for record in fine:
        by_stream.setdefault(str(record["stream_id"]), []).append(record)

    groups: list[dict[str, Any]] = []
    for stream_id in sorted(by_stream):
        stream_records = by_stream[stream_id]
        for offset in range(0, len(stream_records), period):
            items = stream_records[offset : offset + period]
            group_id = _stable_hash(
                {
                    "subject": subject,
                    "period": period,
                    "source_memory_ids": [item["memory_id"] for item in items],
                }
            )[:24]
            groups.append(
                {
                    "group_id": group_id,
                    "subject": subject,
                    "stream_id": stream_id,
                    "date": str(items[0].get("date") or ""),
                    "start": min(float(item["start"]) for item in items),
                    "end": max(float(item["end"]) for item in items),
                    "local_start": min(float(item["local_start"]) for item in items),
                    "local_end": max(float(item["local_end"]) for item in items),
                    "source_memory_ids": [str(item["memory_id"]) for item in items],
                    "events": [
                        {
                            "index": index,
                            "start": float(item["local_start"]),
                            "end": float(item["local_end"]),
                            "text": str(item["text"]),
                        }
                        for index, item in enumerate(items)
                    ],
                }
            )
    return groups, source_hash


def semantic_prompt(group: dict[str, Any]) -> list[dict[str, str]]:
    event_lines = []
    for event in group["events"]:
        event_lines.append(
            f"[{event['index']}] {event['start']:.1f}-{event['end']:.1f}s\n"
            f"{event['text']}"
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Chronological event notes:\n\n" + "\n\n".join(event_lines),
        },
    ]


def _first_json_object(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for index, char in enumerate(str(text or "")):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("response contains no JSON object")


def parse_facts(raw: str, event_count: int) -> list[dict[str, Any]]:
    payload = _first_json_object(raw)
    source = payload.get("facts")
    if not isinstance(source, list):
        raise ValueError("facts must be a list")
    facts: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in source:
        if not isinstance(item, dict):
            continue
        subject = str(item.get("subject") or "").strip()
        predicate = str(item.get("predicate") or "").strip()
        obj = str(item.get("object") or "").strip()
        kind = str(item.get("kind") or "").strip().lower()
        evidence = sorted(
            {
                int(value)
                for value in item.get("evidence") or []
                if isinstance(value, int) and 0 <= int(value) < event_count
            }
        )
        if not subject or not predicate or not obj or kind not in FACT_KINDS or not evidence:
            continue
        token = (subject.casefold(), predicate.casefold(), obj.casefold())
        if token in seen:
            continue
        seen.add(token)
        facts.append(
            {
                "subject": subject,
                "predicate": predicate,
                "object": obj,
                "kind": kind,
                "evidence": evidence,
            }
        )
    return facts


def _deduplicate_facts(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    seen = set()
    for fact in facts:
        token = (
            str(fact["subject"]).casefold(),
            str(fact["predicate"]).casefold(),
            str(fact["object"]).casefold(),
        )
        if token in seen:
            continue
        seen.add(token)
        output.append(fact)
    return output


def _extract_event_subset(
    events: list[dict[str, Any]], row_attempts: int, *, path: str = "root"
) -> dict[str, Any]:
    failures: list[str] = []
    empty_responses = 0
    input_tokens = 0
    output_tokens = 0
    api_calls = 0
    local_events = [
        {**event, "index": local_index, "source_index": int(event["index"])}
        for local_index, event in enumerate(events)
    ]
    for attempt in range(1, max(1, row_attempts) + 1):
        api_calls += 1
        response = chat_messages_response(
            semantic_prompt({"events": local_events}),
            max_tokens=1600,
            temperature=0.0,
            timeout=240,
            backend="minimax",
            attempts=1,
        )
        if response is None:
            failures.append(f"{path} attempt {attempt}: empty API response")
            continue
        input_tokens += response.input_tokens
        output_tokens += response.output_tokens
        try:
            facts = parse_facts(response.text, len(local_events))
        except Exception as exc:
            failures.append(f"{path} attempt {attempt}: {type(exc).__name__}: {exc}")
            continue
        if not facts and empty_responses < int(BUILDER_POLICY["empty_fact_confirmation_calls"]):
            empty_responses += 1
            failures.append(f"{path} attempt {attempt}: empty fact set requires confirmation")
            continue
        for fact in facts:
            fact["evidence"] = [
                int(local_events[index]["source_index"]) for index in fact["evidence"]
            ]
        return {
            "facts": facts,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "api_calls": api_calls,
            "split_calls": 0,
            "empty_fact_confirmations": empty_responses,
            "diagnostics": failures,
        }

    if len(events) <= 1:
        return {
            "facts": [],
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "api_calls": api_calls,
            "split_calls": 0,
            "empty_fact_confirmations": empty_responses,
            "diagnostics": failures,
            "error": failures[-1] if failures else f"{path}: unknown failure",
        }

    midpoint = len(events) // 2
    left = _extract_event_subset(events[:midpoint], row_attempts, path=f"{path}.L")
    right = _extract_event_subset(events[midpoint:], row_attempts, path=f"{path}.R")
    diagnostics = [*failures, *left["diagnostics"], *right["diagnostics"]]
    errors = [value for value in (left.get("error"), right.get("error")) if value]
    output = {
        "facts": _deduplicate_facts([*left["facts"], *right["facts"]]),
        "input_tokens": input_tokens + left["input_tokens"] + right["input_tokens"],
        "output_tokens": output_tokens + left["output_tokens"] + right["output_tokens"],
        "api_calls": api_calls + left["api_calls"] + right["api_calls"],
        "split_calls": 1 + left["split_calls"] + right["split_calls"],
        "empty_fact_confirmations": (
            empty_responses
            + left["empty_fact_confirmations"]
            + right["empty_fact_confirmations"]
        ),
        "diagnostics": diagnostics,
    }
    if errors:
        if output["facts"]:
            output["partial_errors"] = errors
        else:
            output["error"] = "; ".join(errors)
    return output


def _run_group(group: dict[str, Any], row_attempts: int) -> dict[str, Any]:
    extracted = _extract_event_subset(group["events"], row_attempts)
    output = {
        **{key: value for key, value in group.items() if key != "events"},
        **extracted,
        "fact_count": len(extracted["facts"]),
        "attempts": extracted["api_calls"],
        "failures_before_success": extracted["diagnostics"],
    }
    if extracted.get("error"):
        output["error"] = extracted["error"]
        output["failures"] = extracted["diagnostics"]
    if extracted.get("partial_errors"):
        output["partial_failures"] = extracted["partial_errors"]
    return output


def _summary(results: dict[str, dict[str, Any]], expected: int) -> dict[str, Any]:
    values = list(results.values())
    return {
        "expected_groups": expected,
        "attempted_groups": len(values),
        "completed_groups": sum(not row.get("error") for row in values),
        "failed_groups": sum(bool(row.get("error")) for row in values),
        "partial_groups": sum(bool(row.get("partial_failures")) for row in values),
        "failed_leaves": sum(len(row.get("partial_failures") or []) for row in values),
        "groups_with_facts": sum(bool(row.get("facts")) for row in values),
        "facts": sum(len(row.get("facts") or []) for row in values),
        "input_tokens": sum(int(row.get("input_tokens") or 0) for row in values),
        "output_tokens": sum(int(row.get("output_tokens") or 0) for row in values),
    }


def _payload(
    subject: str,
    source_hash: str,
    period: int,
    expected: int,
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "config": {
            "builder_policy": BUILDER_POLICY,
            "builder_policy_hash": BUILDER_POLICY_HASH,
            "model_backend": "minimax",
            "model": model_name("minimax"),
            "subject": subject,
            "period": period,
            "source_memory_hash": source_hash,
            "answer_free": True,
            "question_conditioned": False,
            "forbidden_inputs": [
                "answer",
                "correct",
                "gold",
                "options",
                "qid",
                "question",
                "target_time",
                "time_reference",
            ],
        },
        "summary": _summary(results, expected),
        "results": [results[key] for key in sorted(results)],
    }


def build_subject(args: argparse.Namespace, subject: str) -> dict[str, Any]:
    groups, source_hash = source_groups(
        args.caption_root,
        args.media_root,
        subject,
        period=args.period,
    )
    if args.limit_per_subject > 0:
        groups = groups[: args.limit_per_subject]
    output = Path(args.output_dir) / f"{subject}.json"
    expected = len(groups)
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        config = previous.get("config") or {}
        required = {
            "builder_policy_hash": BUILDER_POLICY_HASH,
            "model": model_name("minimax"),
            "subject": subject,
            "period": args.period,
            "source_memory_hash": source_hash,
        }
        for key, value in required.items():
            if config.get(key) != value:
                raise SystemExit(f"cannot resume {output}: {key} changed")
        selected = {group["group_id"] for group in groups}
        completed = {
            str(row["group_id"]): row
            for row in previous.get("results") or []
            if row.get("group_id") in selected and not row.get("error")
        }

    pending = [group for group in groups if group["group_id"] not in completed]
    if args.plan_only:
        return {
            "subject": subject,
            "source_memory_hash": source_hash,
            "groups": expected,
            "resumable": len(completed),
            "pending": len(pending),
            "output": str(output),
        }

    lock = threading.Lock()
    dirty = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(_run_group, group, args.row_attempts): group["group_id"]
            for group in pending
        }
        for future in as_completed(futures):
            row = future.result()
            with lock:
                completed[str(row["group_id"])] = row
                dirty += 1
                status = _summary(completed, expected)
                print(
                    f"{subject}: attempted={status['attempted_groups']}/{expected} "
                    f"completed={status['completed_groups']} failed={status['failed_groups']} "
                    f"facts={status['facts']}",
                    flush=True,
                )
                if dirty >= max(1, args.checkpoint_every):
                    _atomic_json(
                        output,
                        _payload(subject, source_hash, args.period, expected, completed),
                    )
                    dirty = 0
    payload = _payload(subject, source_hash, args.period, expected, completed)
    _atomic_json(output, payload)
    return {"subject": subject, "output": str(output), **payload["summary"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--caption-root",
        default="data/EgoLife/EgoLifeCap",
    )
    parser.add_argument(
        "--media-root",
        default="data/EgoLife",
    )
    parser.add_argument(
        "--output-dir",
        default="output/memory/egolife/semantic",
    )
    parser.add_argument("--subject", action="append", choices=SUBJECTS, default=[])
    parser.add_argument("--period", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--row-attempts", type=int, default=3)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--limit-per-subject", type=int, default=0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    if not args.plan_only and not has_api_key("minimax"):
        raise SystemExit(missing_api_key_message("minimax"))
    subjects = args.subject or list(SUBJECTS)
    reports = [build_subject(args, subject) for subject in subjects]
    print(json.dumps(reports, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
