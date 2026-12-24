#!/usr/bin/env python3
"""Build hierarchical answer-free summaries bottom-up from the fine captions.
"""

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

from scripts.build_fine_captions import (  # noqa: E402
    BUILDER_POLICY_HASH as W14_BUILDER_POLICY_HASH,
    _first_json_array,
)
from readfirst.llm import (  # noqa: E402
    chat_text,
    has_api_key,
    missing_api_key_message,
    model_name,
)
from readfirst.memory.log import parse_srt_blocks  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
if load_dotenv is not None:
    load_dotenv(ROOT / ".env", override=False)
    load_dotenv(ROOT / ".env.example", override=False)


from readfirst.memory.builders.multiscale_summaries import BUILDER_POLICY, BUILDER_POLICY_HASH, SYSTEM_RULES  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def window_batches(
    entries: list[dict[str, Any]], window_seconds: float, *, id_prefix: str = "W"
) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for entry in sorted(entries, key=lambda row: (float(row["start"]), str(row.get("id") or ""))):
        bucket = int(math.floor(float(entry["start"]) / window_seconds))
        grouped.setdefault(bucket, []).append(entry)
    windows = []
    for index, (bucket, rows) in enumerate(sorted(grouped.items()), 1):
        start = bucket * window_seconds
        end = max(float(row["end"]) for row in rows)
        windows.append(
            {
                "id": f"{id_prefix}{index:06d}",
                "start": float(start),
                "end": float(max(start, end)),
                "source_ids": [str(row.get("id") or "") for row in rows],
                "_source_rows": [
                    {
                        "id": str(row.get("id") or ""),
                        "start": float(row["start"]),
                        "end": float(row["end"]),
                        "text": str(row.get("text") or "").strip(),
                    }
                    for row in rows
                    if str(row.get("text") or "").strip()
                ],
            }
        )
        _refresh_source_text(windows[-1])
    return windows


def _refresh_source_text(window: dict[str, Any]) -> None:
    rows = sorted(
        window.get("_source_rows") or [],
        key=lambda row: (float(row["start"]), float(row["end"]), str(row["id"])),
    )
    window["source_ids"] = [str(row["id"]) for row in rows]
    window["source_text"] = "\n".join(
        f"[{float(row['start']):.3f}-{float(row['end']):.3f}] {row['text']}"
        for row in rows
    )


def native_asr_entries(source: dict[str, Any]) -> tuple[Path, list[dict[str, Any]]]:
    subtitle = Path(str((source.get("config") or {}).get("subtitle") or ""))
    if not subtitle.exists():
        raise ValueError(f"missing W-17 native subtitle source {subtitle}")
    entries = []
    for index, block in enumerate(parse_srt_blocks(str(subtitle)), 1):
        text = str(block.get("text") or "").strip()
        if not text:
            continue
        entries.append(
            {
                "id": f"native_asr:A{index:06d}",
                "start": float(block["start"]),
                "end": float(block["end"]),
                "text": f"[speech/audio] {text}",
            }
        )
    return subtitle, entries


def add_native_asr(
    windows: list[dict[str, Any]],
    native_asr: list[dict[str, Any]],
    target_seconds: float,
) -> list[dict[str, Any]]:
    eligible = [
        row
        for row in native_asr
        if float(row["end"]) - float(row["start"]) <= target_seconds + 1e-6
    ]
    for window in windows:
        nominal_end = float(window["start"]) + target_seconds
        extra = [
            row
            for row in eligible
            if float(window["start"]) <= float(row["start"]) < nominal_end
        ]
        existing = {str(row["id"]) for row in window.get("_source_rows") or []}
        window.setdefault("_source_rows", []).extend(
            row for row in extra if str(row["id"]) not in existing
        )
        if extra:
            window["end"] = max(
                float(window["end"]), max(float(row["end"]) for row in extra)
            )
        _refresh_source_text(window)
    return windows


def _request_prompt(windows: list[dict[str, Any]], scale: str) -> str:
    blocks = []
    for window in windows:
        blocks.append(
            f"{window['id']} scale={scale} window={window['start']:.3f}-{window['end']:.3f}\n"
            f"Lower-level captions:\n{window['source_text']}"
        )
    return (
        SYSTEM_RULES
        + f"\n\nTarget scale: {scale}. Required IDs: "
        + ", ".join(window["id"] for window in windows)
        + "\n\n"
        + "\n\n".join(blocks)
    )


SUMMARY_TOKEN_SCALE = 3.0


def summarize_window_group(
    windows: list[dict[str, Any]], *, scale: str, api_timeout: int
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    parsed: dict[str, str] = {}
    attempts: list[dict[str, Any]] = []

    def request(group: list[dict[str, Any]]) -> None:
        if not group:
            return
        raw = chat_text(
            _request_prompt(group, scale),
            max_tokens=max(
                900,
                int(BUILDER_POLICY["summary_tokens_per_window"][scale]
                    * SUMMARY_TOKEN_SCALE) * len(group),
            ),
            temperature=0.0,
            timeout=api_timeout,
            backend="minimax",
        ) or ""
        required = {str(window["id"]) for window in group}
        recovered = {
            str(item.get("id") or "").upper(): str(item.get("summary") or "").strip()
            for item in _first_json_array(raw)
            if str(item.get("id") or "").upper() in required
            and str(item.get("summary") or "").strip()
        }
        parsed.update(recovered)
        missing = [window for window in group if window["id"] not in parsed]
        attempts.append(
            {
                "scale": scale,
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

    request(windows)
    return parsed, attempts


def _validate_fine_source(payload: dict[str, Any], path: Path) -> None:
    config = payload.get("config") or {}
    required = {
        "builder_policy_hash": W14_BUILDER_POLICY_HASH,
        "model_backend": "minimax",
        "answer_free": True,
        "question_conditioned": False,
        "segment_seconds": 10.0,
        "sample_fps": 1.0,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"invalid W-14 fine-caption source {path}: {key}")
    if int((payload.get("summary") or {}).get("missing_segments") or 0) != 0:
        raise ValueError(f"incomplete W-14 fine-caption source {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--windows-per-call", type=int, default=8)
    parser.add_argument(
        "--summary-token-scale", type=float, default=3.0,
        help="Multiply the per-window output budget. The fine captions carry "
             "speech, so their summaries run long and a budget of one "
             "truncates the JSON array; the paper's memory was built with 3.")
    parser.add_argument("--api-timeout", type=int, default=180)
    parser.add_argument("--video-limit", type=int, default=0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    global SUMMARY_TOKEN_SCALE
    SUMMARY_TOKEN_SCALE = float(args.summary_token_scale)
    if args.windows_per_call <= 0:
        parser.error("windows-per-call must be positive")
    if not has_api_key("minimax"):
        raise SystemExit(missing_api_key_message("minimax"))

    inputs = sorted(Path(args.input_dir).glob("*.json"))
    if args.video_limit:
        inputs = inputs[: args.video_limit]
    output_dir = Path(args.output_dir)

    def build(input_path: Path) -> dict[str, Any]:
        source = json.loads(input_path.read_text(encoding="utf-8"))
        _validate_fine_source(source, input_path)
        video_id = str((source.get("config") or {}).get("video_id") or input_path.stem)
        source_hash = _sha256_file(input_path)
        subtitle_path, native_asr = native_asr_entries(source)
        subtitle_hash = _sha256_file(subtitle_path)
        output = output_dir / f"{video_id}.json"
        previous: dict[str, Any] = {}
        if args.resume and output.exists():
            previous = json.loads(output.read_text(encoding="utf-8"))
            old = previous.get("config") or {}
            expected = {
                "builder_policy_hash": BUILDER_POLICY_HASH,
                "model": model_name("minimax"),
                "source_sha256": source_hash,
                "subtitle_sha256": subtitle_hash,
                "windows_per_call": args.windows_per_call,
                "summary_token_scale": args.summary_token_scale,
            }
            for key, value in expected.items():
                if old.get(key) != value:
                    raise ValueError(f"cannot resume {output}: {key} changed")

        scales = dict(previous.get("scales") or {})
        attempts = list(previous.get("attempts") or [])
        lower = list(source.get("entries") or [])
        for seconds, scale in zip(
            BUILDER_POLICY["hierarchical_windows"], BUILDER_POLICY["granularity_names"]
        ):
            complete = list(scales.get(scale) or [])
            prefix = {"30sec": "T30-", "3min": "T3M-", "10min": "T10M-"}[scale]
            windows = window_batches(lower, float(seconds), id_prefix=prefix)
            add_native_asr(windows, native_asr, float(seconds))
            existing = {
                str(item.get("id") or ""): item
                for item in complete
                if item.get("id") and item.get("text")
            }
            pending = [window for window in windows if window["id"] not in existing]
            for offset in range(0, len(pending), args.windows_per_call):
                group = pending[offset : offset + args.windows_per_call]
                parsed, request_attempts = summarize_window_group(
                    group, scale=scale, api_timeout=args.api_timeout
                )
                attempts.extend(request_attempts)
                by_id = {window["id"]: window for window in group}
                for item_id, text in parsed.items():
                    window = by_id[item_id]
                    existing[item_id] = {
                        "id": item_id,
                        "start": window["start"],
                        "end": window["end"],
                        "timestamp": (window["start"] + window["end"]) / 2.0,
                        "text": text,
                        "source_ids": window["source_ids"],
                    }
                scales[scale] = [existing[key] for key in sorted(existing)]
                payload = {
                    "config": {
                        "builder_policy": BUILDER_POLICY,
                        "builder_policy_hash": BUILDER_POLICY_HASH,
                        "model_backend": "minimax",
                        "model": model_name("minimax"),
                        "video_id": video_id,
                        "source": str(input_path),
                        "source_sha256": source_hash,
                        "subtitle": str(subtitle_path),
                        "subtitle_sha256": subtitle_hash,
                        "windows_per_call": args.windows_per_call,
                "summary_token_scale": args.summary_token_scale,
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
                    "scales": scales,
                    "attempts": attempts,
                }
                _atomic_json(output, payload)
                print(
                    f"{video_id} {scale}: completed={len(existing)}/{len(windows)}",
                    flush=True,
                )
            lower = [existing[key] for key in sorted(existing)]

        expected = {
            scale: len(window_batches(
                list(source.get("entries") or [])
                if index == 0
                else list(scales[BUILDER_POLICY["granularity_names"][index - 1]]),
                float(seconds),
            ))
            for index, (seconds, scale) in enumerate(
                zip(BUILDER_POLICY["hierarchical_windows"], BUILDER_POLICY["granularity_names"])
            )
        }
        completed = {scale: len(scales.get(scale) or []) for scale in expected}
        payload = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
        payload["summary"] = {
            "expected_by_scale": expected,
            "completed_by_scale": completed,
            "missing": sum(expected[key] - completed[key] for key in expected),
            "api_calls": len(attempts),
        }
        _atomic_json(output, payload)
        return {
            "video_id": video_id,
            "output": str(output),
            "expected": expected,
            "completed": completed,
            "missing": payload["summary"]["missing"],
        }

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(build, path) for path in inputs]
        for future in as_completed(futures):
            item = future.result()
            results.append(item)
            print(f"finished {item}", flush=True)
    results.sort(key=lambda item: item["video_id"])
    manifest = {
        "config": {
            "builder_policy": BUILDER_POLICY,
            "builder_policy_hash": BUILDER_POLICY_HASH,
            "model_backend": "minimax",
            "model": model_name("minimax"),
            "input_dir": args.input_dir,
            "answer_free": True,
            "qa_annotations_opened": False,
        },
        "summary": {
            "videos": len(results),
            "missing": sum(int(item["missing"]) for item in results),
            "errors": 0,
        },
        "videos": results,
    }
    _atomic_json(Path(args.manifest), manifest)
    print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
