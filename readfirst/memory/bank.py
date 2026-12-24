"""The full-memory builder and the opaque retrieval toolkit over it.

Dataset-specific code ends at the memory factory. Everything above receives
records through one interface, so the reasoning stack never learns which
benchmark it is answering.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from threading import Lock
from typing import Any, Callable, Iterable, Sequence

from readfirst.memory.index import CPUBM25Index, question_timestamps
from readfirst.memory.log import (
    MemoryEntry,
    compile_egor1_bundle,
    compile_videomme_bundle,
    day_index,
    egolife_query_key,
    find_video_path,
)


MemoryResolver = Callable[[dict[str, Any]], dict[str, Any] | None]

BUILDER_POLICY = {
    "name": "w2_worldmm_scale_full_memory_builder_v2",
    "answer_free": True,
    "retrieval_backend": "cpu_bm25_full_bank",
    "query_conditioned_memory_construction": False,
    "embedding_or_vector_retrieval": False,
    "memory_types": ["episodic", "semantic", "visual"],
    "common_tool_protocol": [
        "search_episodic",
        "search_semantic",
        "inspect_visual",
        "zoom",
    ],
    "cross_scale_rerank": True,
    "query_time_use": "opaque_visibility_cutoff_only",
    "subtitle_timestamp_policy": "clip_to_real_media_duration_and_drop_out_of_range_blocks",
    "forbidden_builder_inputs": [
        "answer",
        "correct",
        "gold",
        "pred",
        "target_time",
        "time_reference",
    ],
}
BUILDER_POLICY_HASH = hashlib.sha256(
    json.dumps(BUILDER_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()

_SCALE_SECONDS = {
    "10sec": 10,
    "30sec": 30,
    "60sec": 60,
    "3min": 180,
    "10min": 600,
    "1h": 3600,
}
_FORBIDDEN_PROFILE_KEYS = {
    "answer",
    "correct",
    "gold",
    "pred",
    "target_time",
    "time_reference",
}


def _stable_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _sha256_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted({item.resolve() for item in paths if item.exists()}):
        digest.update(str(path).encode("utf-8"))
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def _source_files(profile: dict[str, Any]) -> list[Path]:
    kind = str(profile.get("builder_kind") or "")
    if kind == "ego_srt":
        root = Path(str(profile.get("caption_root") or ""))
        return list(root.glob("DenseCaption/*/DAY*/*.srt")) + list(
            root.glob("Transcript/*/DAY*/*.srt")
        )
    if kind == "hour_video_srt":
        root = Path(str(profile.get("subtitle_dir") or ""))
        files = list(root.glob("*.srt"))
        visual_root = Path(str(profile.get("visual_memory_dir") or ""))
        if str(profile.get("visual_memory_dir") or ""):
            files.extend(visual_root.glob("*.json"))
        return files
    return []


def builder_profile_hash(profile: dict[str, Any]) -> str:
    forbidden = _FORBIDDEN_PROFILE_KEYS.intersection(profile)
    if forbidden:
        raise ValueError(f"W-2 Builder profile contains forbidden keys: {sorted(forbidden)}")
    payload = {
        "builder_policy_hash": BUILDER_POLICY_HASH,
        "profile": profile,
        "source_tree_sha256": _sha256_files(_source_files(profile)),
    }
    return _stable_hash(payload)


def _record_id(record: dict[str, Any]) -> str:
    return _stable_hash(
        {
            key: record.get(key)
            for key in (
                "memory_type",
                "stream_id",
                "start",
                "end",
                "local_start",
                "local_end",
                "scale",
                "source",
                "text",
            )
        }
    )[:20]


def _from_entry(entry: MemoryEntry, memory_type: str = "episodic") -> dict[str, Any]:
    date = str(entry.metadata.get("date") or "")
    day_base = day_index(date) * 86400.0 if date else 0.0
    external_start = float(entry.sort_key if date else entry.start)
    external_end = day_base + float(entry.end) if date else float(entry.end)
    record = {
        "memory_type": memory_type,
        "stream_id": str(entry.stream_id),
        "start": external_start,
        "end": max(external_start, external_end),
        "local_start": float(entry.start),
        "local_end": float(entry.end),
        "date": date,
        "text": str(entry.text or "").strip(),
        "source": str(entry.text_source or "memory"),
        "scale": str(entry.granularity or "unknown"),
        "media_path": str(entry.media_path or ""),
    }
    record["memory_id"] = _record_id(record)
    return record


def _load_visual_records(root_value: str, stream_id: str) -> list[dict[str, Any]]:
    if not root_value:
        return []
    path = Path(root_value) / f"{stream_id}.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("entries") or []
    records = []
    for row in rows:
        if not isinstance(row, dict) or not str(row.get("text") or "").strip():
            continue
        timestamp = float(row.get("timestamp") or 0.0)
        record = {
            "memory_type": "visual",
            "stream_id": stream_id,
            "start": max(0.0, timestamp - 30.0),
            "end": timestamp + 30.0,
            "local_start": max(0.0, timestamp - 30.0),
            "local_end": timestamp + 30.0,
            "date": "",
            "text": str(row.get("text") or "").strip(),
            "source": "neutral_visual_memory",
            "scale": "60sec",
            "media_path": str((payload.get("config") or {}).get("media") or ""),
        }
        record["memory_id"] = _record_id(record)
        records.append(record)
    return records


def _full_video_record(stream_id: str, media_root: str, duration_hint: float) -> dict[str, Any] | None:
    media_path = find_video_path(media_root, stream_id)
    if not media_path:
        return None
    duration = max(0.0, float(duration_hint or 0.0))
    if duration <= 0.0:
        import cv2

        capture = cv2.VideoCapture(media_path)
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        capture.release()
        duration = frames / fps if frames > 0.0 and fps > 0.0 else 0.0
    record = {
        "memory_type": "visual",
        "stream_id": stream_id,
        "start": 0.0,
        "end": duration,
        "local_start": 0.0,
        "local_end": duration,
        "date": "",
        "text": "Uniform full-video visual media index.",
        "source": "full_video_media_index",
        "scale": "full_video",
        "media_path": media_path,
    }
    record["memory_id"] = _record_id(record)
    return record


def _focused_excerpt(text: str, query: str, limit: int = 2200) -> str:
    text = str(text or "").strip()
    if len(text) <= limit:
        return text
    terms = sorted(
        {
            token.casefold()
            for token in re.findall(r"[\w']+|[\u3400-\u9fff]", str(query or ""), re.UNICODE)
            if len(token) > 1 or re.match(r"[\u3400-\u9fff]", token)
        },
        key=len,
        reverse=True,
    )
    folded = text.casefold()
    positions = [folded.find(term) for term in terms if folded.find(term) >= 0]
    center = min(positions) if positions else 0
    start = max(0, min(len(text) - limit, center - limit // 3))
    prefix = "..." if start else ""
    suffix = "..." if start + limit < len(text) else ""
    return prefix + text[start : start + limit] + suffix


class _FullMemoryIndex:
    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        self.records = list(records)
        self.by_type = {
            kind: [record for record in self.records if record["memory_type"] == kind]
            for kind in ("episodic", "semantic", "visual")
        }
        self.indexes = {
            kind: CPUBM25Index([record["text"] for record in rows])
            for kind, rows in self.by_type.items()
        }
        self.bank_hash = _stable_hash(
            [
                {
                    "memory_id": record["memory_id"],
                    "text_sha256": hashlib.sha256(record["text"].encode("utf-8")).hexdigest(),
                }
                for record in self.records
            ]
        )


class BankToolkit:
    """Per-question state over one complete, query-independent memory bank."""

    protocol_version = "w2-common-memory-toolkit-v1"

    def __init__(
        self,
        bank: _FullMemoryIndex,
        resolver: MemoryResolver,
        *,
        before_key: float | None,
    ) -> None:
        self._bank = bank
        self._resolver = resolver
        self._before_key = before_key
        self._seen = {kind: set() for kind in ("episodic", "semantic", "visual")}
        self._lock = Lock()
        self._stats: Counter[str] = Counter()

    def _seen_exclusion(self, kind: str) -> set:
        """Which already-returned ids to exclude from candidates; overridable."""
        return self._seen[kind]

    @property
    def bank_hash(self) -> str:
        return self._bank.bank_hash

    def _visible(self, record: dict[str, Any]) -> bool:
        return self._before_key is None or float(record["start"]) <= self._before_key

    def _question_targets(self, query: str) -> list[float]:
        """Timestamp anchors parsed from the query; overridable by later toolkits."""
        return question_timestamps(query)

    def _retrieval_query(self, kind: str, query: str) -> str:
        """Query string handed to the BM25 index; overridable by later toolkits."""
        del kind
        return query

    def _tiebreak_key(self, record: dict[str, Any], score: float, index: int) -> tuple:
        """Ordering among equal BM25 scores; overridable by later toolkits."""
        del score
        return (float(record["start"]), index)

    def availability(self) -> dict[str, int]:
        counts = {
            kind: sum(self._visible(record) for record in self._bank.by_type[kind])
            for kind in ("episodic", "semantic", "visual")
        }
        return {
            "episodic": counts["episodic"],
            "semantic": counts["semantic"],
            "visual_memory": counts["visual"],
            "media": counts["episodic"] + counts["visual"],
        }

    def public_signature(self) -> dict[str, Any]:
        cutoff_hash = _stable_hash(self._before_key) if self._before_key is not None else "none"
        return {
            "protocol": self.protocol_version,
            "bank_hash": self.bank_hash,
            "visibility_hash": cutoff_hash,
            "availability": self.availability(),
        }

    def _rank(
        self,
        kind: str,
        query: str,
        *,
        limit: int,
        consume: bool,
        cross_scale: bool = True,
    ) -> list[tuple[dict[str, Any], float]]:
        records = self._bank.by_type[kind]
        if not records or limit <= 0:
            return []
        scores = self._bank.indexes[kind].scores(self._retrieval_query(kind, query))
        seen = self._seen_exclusion(kind) if consume else set()
        allowed = [
            index
            for index, record in enumerate(records)
            if self._visible(record) and record["memory_id"] not in seen
        ]
        allowed.sort(
            key=lambda index: (
                -scores[index],
                *self._tiebreak_key(records[index], scores[index], index),
            )
        )

        ordered: list[int] = []
        if kind in {"episodic", "visual"}:
            for target in self._question_targets(query):
                nearest = min(
                    allowed,
                    key=lambda index: (
                        0.0
                        if float(records[index]["start"]) <= target <= float(records[index]["end"])
                        else min(
                            abs(float(records[index]["start"]) - target),
                            abs(float(records[index]["end"]) - target),
                        ),
                        _SCALE_SECONDS.get(str(records[index]["scale"]), 10**9),
                        index,
                    ),
                    default=None,
                )
                if nearest is not None and nearest not in ordered:
                    ordered.append(nearest)

        if cross_scale:
            used_scales = {str(records[index]["scale"]) for index in ordered}
            for index in allowed:
                scale = str(records[index]["scale"])
                if scale not in used_scales:
                    used_scales.add(scale)
                    ordered.append(index)
                if len(ordered) >= limit:
                    break
        ordered.extend(index for index in allowed if index not in ordered)
        ordered = ordered[:limit]
        if consume:
            with self._lock:
                self._seen[kind].update(records[index]["memory_id"] for index in ordered)
        return [(records[index], float(scores[index])) for index in ordered]

    @staticmethod
    def _evidence(record: dict[str, Any], score: float, query: str) -> dict[str, Any]:
        return {
            "evidence_id": record["memory_id"],
            "start": float(record["start"]),
            "end": float(record["end"]),
            "date": str(record["date"]),
            "scale": str(record["scale"]),
            "source": str(record["source"]),
            "retrieval_score": float(score),
            "text": _focused_excerpt(record["text"], query),
        }

    def search(self, kind: str, query: str, *, limit: int) -> dict[str, Any]:
        if kind not in {"episodic", "semantic"}:
            raise ValueError(f"unsupported text memory kind: {kind}")
        query = str(query or "").strip()
        ranked = self._rank(kind, query, limit=limit, consume=True)
        self._stats[f"search_{kind}"] += 1
        return {
            "status": "ok" if ranked else "unavailable",
            "memory": kind,
            "evidence": [self._evidence(record, score, query) for record, score in ranked],
        }

    def _range_candidates(
        self, start: float | None, end: float | None, *, limit: int
    ) -> list[dict[str, Any]]:
        if start is None:
            return []
        end = float(end) if end is not None and end > start else float(start) + 1.0
        candidates = [
            record
            for record in self._bank.records
            if record["memory_type"] in {"episodic", "visual"}
            and self._visible(record)
            and float(record["end"]) >= float(start)
            and float(record["start"]) <= end
        ]
        candidates.sort(
            key=lambda record: (
                _SCALE_SECONDS.get(str(record["scale"]), 10**9),
                0 if record["memory_type"] == "visual" else 1,
                abs((float(record["start"]) + float(record["end"])) / 2.0 - (start + end) / 2.0),
            )
        )
        return candidates[:limit]

    def _resolve_segment(self, record: dict[str, Any], score: float) -> dict[str, Any] | None:
        card = {
            "stream_id": record["stream_id"],
            "start": record["local_start"],
            "end": record["local_end"],
            "text": record["text"],
            "retrieval_score": score,
        }
        resolved = self._resolver(card)
        if not resolved or not resolved.get("path"):
            return None
        segment = dict(resolved)
        segment["memory_start"] = float(record["start"])
        segment["memory_end"] = float(record["end"])
        segment["stream_id"] = str(record["stream_id"])
        segment["text"] = str(record["text"])
        segment["retrieval_score"] = float(score)
        return segment

    def visual_candidates(
        self,
        query: str,
        *,
        start: float | None,
        end: float | None,
        limit: int,
        mode: str,
    ) -> dict[str, Any]:
        query = str(query or "").strip()
        ranged = self._range_candidates(start, end, limit=max(limit * 3, 6))
        scored: list[tuple[dict[str, Any], float]] = [(record, 0.0) for record in ranged]
        if not scored:
            scored.extend(self._rank("visual", query, limit=limit, consume=True))
            episodic = self._rank(
                "episodic", query, limit=max(limit * 2, 4), consume=False, cross_scale=False
            )
            episodic.sort(
                key=lambda pair: (
                    _SCALE_SECONDS.get(str(pair[0]["scale"]), 10**9),
                    -pair[1],
                )
            )
            scored.extend(episodic[:limit])

        segments = []
        evidence = []
        used_paths: set[tuple[str, float, float]] = set()
        for record, score in scored:
            segment = self._resolve_segment(record, score)
            if segment is None:
                continue
            token = (
                str(segment.get("path") or ""),
                float(segment.get("hit_start") or segment.get("start") or 0.0),
                float(segment.get("hit_end") or segment.get("end") or 0.0),
            )
            if token in used_paths:
                continue
            used_paths.add(token)
            segments.append(segment)
            evidence.append(self._evidence(record, score, query))
            if len(segments) >= limit:
                break
        self._stats[mode] += 1
        return {
            "status": "ok" if segments else "unavailable",
            "evidence": evidence,
            "segments": segments,
        }

    def stats(self) -> dict[str, int]:
        return dict(self._stats)


class BankMemoryFactory:
    """Dataset-side lazy full-bank compiler; never passed to the Agent."""

    def __init__(self, profile: dict[str, Any], resolver: MemoryResolver) -> None:
        self.profile = dict(profile)
        self.resolver = resolver
        self.profile_hash = builder_profile_hash(self.profile)
        self._banks: dict[str, _FullMemoryIndex] = {}
        self._lock = Lock()
        kind = str(self.profile.get("builder_kind") or "")
        if kind not in {"ego_srt", "hour_video_srt"}:
            raise ValueError(f"unsupported W-2 builder_kind: {kind}")
        scales = list(self.profile.get("scales") or [])
        if not scales:
            raise ValueError("W-2 Builder requires non-empty scales")

    def _stream_key(self, row: dict[str, Any]) -> str:
        if self.profile["builder_kind"] == "ego_srt":
            return str(row.get("identity") or self.profile.get("subject") or "")
        return str(row.get("videoID") or "")

    def _compile(self, stream_key: str) -> _FullMemoryIndex:
        scales = list(self.profile["scales"])
        media_record = None
        if self.profile["builder_kind"] == "ego_srt":
            bundle = compile_egor1_bundle(
                str(self.profile["caption_root"]),
                stream_key,
                video_dir=str(self.profile.get("media_root") or ""),
                granularities=scales,
            )
        else:
            media_record = _full_video_record(
                stream_key,
                str(self.profile.get("media_root") or ""),
                0.0,
            )
            bundle = compile_videomme_bundle(
                stream_key,
                str(self.profile["subtitle_dir"]),
                video_dir=str(self.profile.get("media_root") or ""),
                duration_seconds=(
                    float(media_record["end"]) if media_record is not None else None
                ),
                granularities=scales,
            )
        records = [_from_entry(entry) for entry in bundle.entries if entry.text_available]
        records.extend(
            _load_visual_records(str(self.profile.get("visual_memory_dir") or ""), stream_key)
        )
        if self.profile["builder_kind"] == "hour_video_srt":
            if media_record is not None:
                records.append(media_record)
        return _FullMemoryIndex(records)

    def _bank(self, stream_key: str) -> _FullMemoryIndex:
        if not stream_key:
            raise ValueError("W-2 Builder could not determine memory stream")
        with self._lock:
            bank = self._banks.get(stream_key)
            if bank is None:
                bank = self._compile(stream_key)
                self._banks[stream_key] = bank
            return bank

    def toolkit(self, row: dict[str, Any]) -> BankToolkit:
        stream_key = self._stream_key(row)
        before_key = None
        if str(self.profile.get("query_time_policy") or "none") == "memory_before_query_time":
            before_key = egolife_query_key(row)
        return BankToolkit(self._bank(stream_key), self.resolver, before_key=before_key)

    def coverage(self) -> dict[str, Any]:
        counts: Counter[str] = Counter()
        scales: Counter[str] = Counter()
        for bank in self._banks.values():
            for record in bank.records:
                counts[record["memory_type"]] += 1
                scales[record["scale"]] += 1
        return {
            "streams": len(self._banks),
            "memory_type_counts": dict(counts),
            "scale_counts": dict(scales),
            "builder_profile_hash": self.profile_hash,
            "builder_policy_hash": BUILDER_POLICY_HASH,
        }
