#!/usr/bin/env python3
"""Build answer-free normalized 30-second egocentric captions with MiniMax."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from scripts.build_semantic_memory import SUBJECTS  # noqa: E402
from scripts.build_fine_captions import _first_json_array  # noqa: E402
from readfirst.llm import chat_text, has_api_key, missing_api_key_message, model_name  # noqa: E402
from readfirst.memory.log import compile_egor1_bundle  # noqa: E402
from readfirst.memory.bank import _from_entry  # noqa: E402
from readfirst.memory.event_slots import _compose_fine_event_slots  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
if load_dotenv is not None:
    load_dotenv(ROOT / ".env", override=False)
    load_dotenv(ROOT / ".env.example", override=False)


from readfirst.memory.builders.ego_fine_captions import BUILDER_POLICY, BUILDER_POLICY_HASH, SYSTEM_RULES  # noqa: E402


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


def source_events(
    caption_root: str, media_root: str, subject: str
) -> tuple[list[dict[str, Any]], str]:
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
        (
            record
            for record in records
            if record.get("scale") == "30sec"
            and record.get("source") == "answer_free_multimodal_event"
        ),
        key=lambda record: (
            str(record["stream_id"]),
            float(record["start"]),
            str(record["memory_id"]),
        ),
    )
    normalized = [
        {
            "id": f"E{index:06d}",
            "source_memory_id": str(record["memory_id"]),
            "stream_id": str(record["stream_id"]),
            "date": str(record.get("date") or ""),
            "start": float(record["start"]),
            "end": float(record["end"]),
            "local_start": float(record["local_start"]),
            "local_end": float(record["local_end"]),
            "media_path": str(record.get("media_path") or ""),
            "source_text": str(record["text"]),
        }
        for index, record in enumerate(fine, 1)
    ]
    source_hash = _stable_hash(
        [
            {
                "source_memory_id": event["source_memory_id"],
                "stream_id": event["stream_id"],
                "start": event["start"],
                "end": event["end"],
                "text": event["source_text"],
            }
            for event in normalized
        ]
    )
    return normalized, source_hash


def normalization_prompt(subject: str, events: list[dict[str, Any]]) -> str:
    wearer = subject.partition("_")[2].title() or subject
    rows = [
        {
            "id": event["id"],
            "camera_wearer": wearer,
            "event_note": event["source_text"],
        }
        for event in events
    ]
    return (
        SYSTEM_RULES
        + "\n\nTreat the named camera wearer as I/me in that event's output. Required IDs: "
        + ", ".join(event["id"] for event in events)
        + "\n\nIndependent events:\n"
        + json.dumps(rows, ensure_ascii=False)
    )


def normalize_event_group(
    subject: str, events: list[dict[str, Any]], *, api_timeout: int
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    parsed: dict[str, str] = {}
    attempts: list[dict[str, Any]] = []

    def request(group: list[dict[str, Any]]) -> None:
        if not group:
            return
        raw = chat_text(
            normalization_prompt(subject, group),
            max_tokens=max(900, 240 * len(group)),
            temperature=0.0,
            timeout=api_timeout,
            backend="minimax",
        ) or ""
        required = {str(event["id"]) for event in group}
        recovered = {
            str(item.get("id") or "").upper(): str(item.get("caption") or "").strip()
            for item in _first_json_array(raw)
            if str(item.get("id") or "").upper() in required
            and str(item.get("caption") or "").strip()
        }
        parsed.update(recovered)
        missing = [event for event in group if event["id"] not in parsed]
        attempts.append(
            {
                "requested_ids": sorted(required),
                "parsed_ids": sorted(recovered),
                "response_chars": len(raw),
            }
        )
        if not missing or len(group) == 1:
            return
        midpoint = math.ceil(len(missing) / 2)
        request(missing[:midpoint])
        request(missing[midpoint:])

    request(events)
    return parsed, attempts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--caption-root", default="data/EgoLife/EgoLifeCap")
    parser.add_argument("--media-root", default="data/EgoLife")
    parser.add_argument("--output-dir", default="output/memory/egolife/ego_fine")
    parser.add_argument("--manifest", default="output/memory/egolife/ego_fine_manifest.json")
    parser.add_argument("--subject", action="append", choices=SUBJECTS, default=[])
    parser.add_argument("--events-per-call", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--group-workers",
        type=int,
        default=1,
        help="Concurrent event groups within each subject; output merging remains serialized.",
    )
    parser.add_argument("--api-timeout", type=int, default=180)
    parser.add_argument("--limit-per-subject", type=int, default=0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.events_per_call <= 0 or args.group_workers <= 0:
        parser.error("events-per-call and group-workers must be positive")
    if not has_api_key("minimax"):
        raise SystemExit(missing_api_key_message("minimax"))
    output_dir = Path(args.output_dir)

    def build(subject: str) -> dict[str, Any]:
        all_events, source_hash = source_events(args.caption_root, args.media_root, subject)
        events = all_events[: args.limit_per_subject] if args.limit_per_subject > 0 else all_events
        output = output_dir / f"{subject}.json"
        previous: dict[str, Any] = {}
        if args.resume and output.exists():
            previous = json.loads(output.read_text(encoding="utf-8"))
            old = previous.get("config") or {}
            expected = {
                "builder_policy_hash": BUILDER_POLICY_HASH,
                "model": model_name("minimax"),
                "subject": subject,
                "source_memory_hash": source_hash,
                "events_per_call": args.events_per_call,
                "selection_limit": args.limit_per_subject,
            }
            for key, value in expected.items():
                if old.get(key) != value:
                    raise ValueError(f"cannot resume {output}: {key} changed")
        entries = {
            str(item.get("id") or ""): item
            for item in previous.get("entries") or []
            if item.get("id") and item.get("text")
        }
        attempts = list(previous.get("attempts") or [])
        pending = [event for event in events if event["id"] not in entries]

        def snapshot() -> dict[str, Any]:
            return {
                "config": {
                    "builder_policy": BUILDER_POLICY,
                    "builder_policy_hash": BUILDER_POLICY_HASH,
                    "model_backend": "minimax",
                    "model": model_name("minimax"),
                    "subject": subject,
                    "source_memory_hash": source_hash,
                    "events_per_call": args.events_per_call,
                    "execution_group_workers": args.group_workers,
                    "selection_limit": args.limit_per_subject,
                    "answer_free": True,
                    "question_conditioned": False,
                    "forbidden_inputs": [
                        "answer", "correct", "gold", "options", "qid", "question",
                        "target_time", "time_reference",
                    ],
                },
                "entries": [entries[key] for key in sorted(entries)],
                "attempts": attempts,
                "summary": {
                    "expected_events": len(events),
                    "completed_events": len(entries),
                    "missing_events": len(events) - len(entries),
                    "api_calls": len(attempts),
                },
            }

        groups = [
            pending[offset : offset + args.events_per_call]
            for offset in range(0, len(pending), args.events_per_call)
        ]

        def normalize_group(group: list[dict[str, Any]]):
            parsed, call_attempts = normalize_event_group(
                subject, group, api_timeout=args.api_timeout
            )
            return group, parsed, call_attempts

        with ThreadPoolExecutor(max_workers=args.group_workers) as group_executor:
            group_futures = [group_executor.submit(normalize_group, group) for group in groups]
            for future in as_completed(group_futures):
                group, parsed, call_attempts = future.result()
                attempts.extend(call_attempts)
                by_id = {event["id"]: event for event in group}
                for event_id, text in parsed.items():
                    event = by_id[event_id]
                    entries[event_id] = {
                        "id": event_id,
                        "stream_id": event["stream_id"],
                        "date": event["date"],
                        "start": event["start"],
                        "end": event["end"],
                        "local_start": event["local_start"],
                        "local_end": event["local_end"],
                        "timestamp": (event["start"] + event["end"]) / 2.0,
                        "media_path": event["media_path"],
                        "text": text,
                        "source_memory_id": event["source_memory_id"],
                    }
                payload = snapshot()
                _atomic_json(output, payload)
                print(
                    f"{subject}: completed={len(entries)}/{len(events)} "
                    f"missing={len(events) - len(entries)}",
                    flush=True,
                )
        payload = snapshot()
        _atomic_json(output, payload)
        return {"subject": subject, "output": str(output), **payload["summary"]}

    subjects = args.subject or list(SUBJECTS)
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(build, subject) for subject in subjects]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"finished {result}", flush=True)
    results.sort(key=lambda item: item["subject"])
    manifest = {
        "config": {
            "builder_policy": BUILDER_POLICY,
            "builder_policy_hash": BUILDER_POLICY_HASH,
            "model_backend": "minimax",
            "model": model_name("minimax"),
            "execution_group_workers": args.group_workers,
            "answer_free": True,
            "qa_annotations_opened": False,
        },
        "summary": {
            "subjects": len(results),
            "expected_events": sum(item["expected_events"] for item in results),
            "completed_events": sum(item["completed_events"] for item in results),
            "missing_events": sum(item["missing_events"] for item in results),
        },
        "subjects": results,
    }
    _atomic_json(Path(args.manifest), manifest)
    print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
