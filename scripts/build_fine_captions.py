#!/usr/bin/env python3
"""Build answer-free 10-second multimodal captions with MiniMax.

Each API request carries several independent segment contact sheets. Every
segment combines chronological one-frame-per-second CPU samples with
overlapping ASR. No QA annotation file is opened by this builder.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from readfirst.llm import chat_vision, has_api_key, missing_api_key_message, model_name  # noqa: E402
from readfirst.memory.log import find_video_path, fmt_time, parse_srt_blocks  # noqa: E402
from readfirst.vision.frames import encode_labeled_frames, grab_frames_by_indices  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
if load_dotenv is not None:
    load_dotenv(ROOT / ".env", override=False)
    load_dotenv(ROOT / ".env.example", override=False)


from readfirst.memory.builders.fine_captions import BUILDER_POLICY, BUILDER_POLICY_HASH, FRAME_PROTOCOL, SYSTEM_RULES  # noqa: E402


def video_info(path: str) -> tuple[int, float, float]:
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    duration = total / fps if total > 0 and fps > 0 else 0.0
    return total, fps, duration


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def segment_windows(
    duration: float,
    segment_seconds: float,
    sample_fps: float,
) -> list[dict[str, Any]]:
    if duration <= 0 or segment_seconds <= 0 or sample_fps <= 0:
        return []
    windows = []
    for index in range(max(1, math.ceil(duration / segment_seconds))):
        start = index * segment_seconds
        end = min(duration, (index + 1) * segment_seconds)
        step = 1.0 / sample_fps
        samples = []
        timestamp = start
        while timestamp < end:
            samples.append(min(duration - 0.001, timestamp))
            timestamp += step
        if not samples:
            samples = [max(0.0, min(duration - 0.001, start))]
        windows.append(
            {
                "id": f"S{index + 1:06d}",
                "start": float(start),
                "end": float(end),
                "sample_times": [max(0.0, float(value)) for value in samples],
            }
        )
    return windows


def _first_json_array(raw: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    text = str(raw or "")
    for index, char in enumerate(text):
        if char != "[":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def _caption_text(item: dict[str, Any]) -> str:
    labels = {
        "visual_event": "Visual event",
        "speech_audio": "Speech/audio",
        "entities_objects": "Entities/objects",
        "ocr": "OCR",
        "temporal_sequence": "Temporal sequence",
    }
    parts = []
    for key, label in labels.items():
        value = _clean_input_references(str(item.get(key) or ""))
        if value:
            parts.append(f"{label}: {value}")
    return "\n".join(parts)


def _clean_input_references(value: str) -> str:
    text = str(value or "").strip()
    text = re.sub(
        r"\bS\d{6}-F\d+\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\s*\(watermark\))?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\s*\((?:F\s*\d+\s*(?:,|and)?\s*)+\)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:frames?|F)\s*\d+(?:\s*[-–]\s*(?:F\s*)?\d+)?"
        r"(?:\s*,\s*(?:F\s*)?\d+)*(?:\s+onward)?(?:\s*:|\s+shows?\b)\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"[ \t]+", " ", text).strip()


def _transcript_for_window(
    blocks: list[dict[str, object]], start: float, end: float
) -> str:
    window_duration = max(0.0, end - start)
    rows = [
        f"[{fmt_time(float(row['start']))}-{fmt_time(float(row['end']))}] {row['text']}"
        for row in blocks
        if float(row["end"]) > start and float(row["start"]) < end
        and float(row["end"]) - float(row["start"]) <= window_duration + 1e-6
    ]
    return "\n".join(rows)[:6000]


def _request_prompt(segments: list[dict[str, Any]]) -> str:
    context = []
    for segment in segments:
        context.append(
            f"{segment['id']} window={fmt_time(segment['start'])}-{fmt_time(segment['end'])}\n"
            f"ASR:\n{segment.get('transcript') or '(none)'}"
        )
    return (
        SYSTEM_RULES
        + "\n\n"
        + FRAME_PROTOCOL
        + " "
        + "Required segment IDs: "
        + ", ".join(segment["id"] for segment in segments)
        + "\n\nSegment metadata:\n"
        + "\n\n".join(context)
    )


def caption_segment_group(
    segments: list[dict[str, Any]],
    *,
    api_timeout: int,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    parsed: dict[str, dict[str, Any]] = {}
    attempts: list[dict[str, Any]] = []

    def request(group: list[dict[str, Any]]) -> None:
        if not group:
            return
        blocks = []
        for segment in group:
            segment_blocks, _ = encode_labeled_frames(
                segment["labeled_frames"], pack_grid=True, frame_maxsz=700
            )
            blocks.extend(segment_blocks)
        raw = chat_vision(
            blocks,
            _request_prompt(group),
            max_tokens=max(1000, 320 * len(group)),
            temperature=0.0,
            timeout=api_timeout,
            backend="minimax",
        ) or ""
        required = {str(segment["id"]) for segment in group}
        recovered = {
            str(item.get("id") or "").upper(): item
            for item in _first_json_array(raw)
            if str(item.get("id") or "").upper() in required and _caption_text(item)
        }
        parsed.update(recovered)
        missing = [segment for segment in group if segment["id"] not in parsed]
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

    request(segments)
    return parsed, attempts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", required=True)
    parser.add_argument("--subtitle-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--segment-seconds", type=float, default=10.0)
    parser.add_argument("--sample-fps", type=float, default=1.0)
    parser.add_argument("--segments-per-call", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--api-timeout", type=int, default=180)
    parser.add_argument("--video-limit", type=int, default=0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.segment_seconds <= 0 or args.sample_fps <= 0 or args.segments_per_call <= 0:
        parser.error("segment/fps/call sizes must be positive")
    if not has_api_key("minimax"):
        raise SystemExit(missing_api_key_message("minimax"))

    subtitle_dir = Path(args.subtitle_dir)
    output_dir = Path(args.output_dir)
    subtitle_files = sorted(subtitle_dir.glob("*.srt"))
    if args.video_limit:
        subtitle_files = subtitle_files[: args.video_limit]

    def build(subtitle_path: Path) -> dict[str, Any]:
        video_id = subtitle_path.stem
        media = find_video_path(args.video_root, video_id)
        output = output_dir / f"{video_id}.json"
        if not media:
            return {"video_id": video_id, "error": "missing_video"}
        total_frames, fps, duration = video_info(media)
        if total_frames <= 0 or fps <= 0 or duration <= 0:
            return {"video_id": video_id, "error": "invalid_video"}
        transcript_blocks = parse_srt_blocks(str(subtitle_path))
        windows = segment_windows(duration, args.segment_seconds, args.sample_fps)
        previous: dict[str, Any] = {}
        if args.resume and output.exists():
            previous = json.loads(output.read_text(encoding="utf-8"))
            old = previous.get("config") or {}
            expected = {
                "builder_policy_hash": BUILDER_POLICY_HASH,
                "model": model_name("minimax"),
                "video_id": video_id,
                "segment_seconds": args.segment_seconds,
                "sample_fps": args.sample_fps,
                "segments_per_call": args.segments_per_call,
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

        pending = [window for window in windows if window["id"] not in entries]
        for offset in range(0, len(pending), args.segments_per_call):
            group = pending[offset : offset + args.segments_per_call]
            prepared = []
            for window in group:
                indices = [
                    min(total_frames - 1, max(0, int(round(value * fps))))
                    for value in window["sample_times"]
                ]
                samples = grab_frames_by_indices(media, indices)
                item = dict(window)
                item["transcript"] = _transcript_for_window(
                    transcript_blocks, window["start"], window["end"]
                )
                item["labeled_frames"] = [
                    (
                        f"{window['id']}-F{index + 1} {fmt_time(frame_index / fps)}",
                        frame,
                    )
                    for index, (frame_index, frame) in enumerate(samples)
                ]
                prepared.append(item)
            parsed, call_attempts = caption_segment_group(
                prepared, api_timeout=args.api_timeout
            )
            attempts.extend(call_attempts)
            by_id = {segment["id"]: segment for segment in prepared}
            for segment_id, item in parsed.items():
                segment = by_id[segment_id]
                entries[segment_id] = {
                    "id": segment_id,
                    "start": segment["start"],
                    "end": segment["end"],
                    "timestamp": (segment["start"] + segment["end"]) / 2.0,
                    "time": fmt_time((segment["start"] + segment["end"]) / 2.0),
                    "text": _caption_text(item),
                    "fields": {
                        key: _clean_input_references(str(item.get(key) or ""))
                        for key in (
                            "visual_event",
                            "speech_audio",
                            "entities_objects",
                            "ocr",
                            "temporal_sequence",
                        )
                    },
                }
            payload = {
                "config": {
                    "builder_policy": BUILDER_POLICY,
                    "builder_policy_hash": BUILDER_POLICY_HASH,
                    "model_backend": "minimax",
                    "model": model_name("minimax"),
                    "video_id": video_id,
                    "media": media,
                    "subtitle": str(subtitle_path),
                    "duration": duration,
                    "segment_seconds": args.segment_seconds,
                    "sample_fps": args.sample_fps,
                    "segments_per_call": args.segments_per_call,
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
                "entries": [entries[key] for key in sorted(entries)],
                "attempts": attempts,
            }
            payload["summary"] = {
                "expected_segments": len(windows),
                "completed_segments": len(entries),
                "missing_segments": len(windows) - len(entries),
                "api_calls": len(attempts),
            }
            _atomic_json(output, payload)
            print(
                f"{video_id}: completed={len(entries)}/{len(windows)} "
                f"missing={len(windows) - len(entries)}",
                flush=True,
            )
        return {
            "video_id": video_id,
            "output": str(output),
            "expected_segments": len(windows),
            "completed_segments": len(entries),
            "missing_segments": len(windows) - len(entries),
        }

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(build, path) for path in subtitle_files]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"finished {result}", flush=True)
    results.sort(key=lambda item: str(item.get("video_id") or ""))
    manifest = {
        "config": {
            "builder_policy": BUILDER_POLICY,
            "builder_policy_hash": BUILDER_POLICY_HASH,
            "model_backend": "minimax",
            "model": model_name("minimax"),
            "video_root": args.video_root,
            "subtitle_dir": args.subtitle_dir,
            "segment_seconds": args.segment_seconds,
            "sample_fps": args.sample_fps,
            "segments_per_call": args.segments_per_call,
            "answer_free": True,
            "qa_annotations_opened": False,
        },
        "summary": {
            "videos": len(results),
            "expected_segments": sum(int(item.get("expected_segments") or 0) for item in results),
            "completed_segments": sum(int(item.get("completed_segments") or 0) for item in results),
            "missing_segments": sum(int(item.get("missing_segments") or 0) for item in results),
            "errors": sum(bool(item.get("error")) for item in results),
        },
        "videos": results,
    }
    _atomic_json(Path(args.manifest), manifest)
    print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
