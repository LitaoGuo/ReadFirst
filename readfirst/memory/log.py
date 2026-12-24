#!/usr/bin/env python3
"""Unified timestamped memory log construction.

Dataset-specific code is intentionally limited to compiling raw captions,
subtitles, and video pointers into the same MemoryEntry representation. The
downstream agent should operate on this representation rather than on benchmark
formats directly.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence


VIDEO_EXTS = (".mp4", ".mkv", ".webm")


@dataclass
class MemoryEntry:
    stream_id: str
    start: float
    end: float
    text: str
    text_source: str
    media_path: str = ""
    granularity: str = "raw"
    sort_key: float = 0.0
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def text_available(self) -> bool:
        return bool(self.text.strip())

    @property
    def visual_available(self) -> bool:
        return bool(self.media_path)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class MemoryBundle:
    """Adapter output: timestamped entries plus topology metadata."""

    entries: List[MemoryEntry]
    memory_topology: str
    memory_span_seconds: float
    text_source_type: str
    preferred_scales: List[str]
    visual_available: bool
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "memory_entries": len(self.entries),
            "memory_topology": self.memory_topology,
            "memory_span_seconds": self.memory_span_seconds,
            "text_source_type": self.text_source_type,
            "preferred_scales": self.preferred_scales,
            "visual_available": self.visual_available,
            "metadata": self.metadata,
        }


def clock_seconds(value) -> float:
    """Parse HHMMSSxx, HH:MM:SS, or numeric seconds."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        value = str(int(value)).zfill(8)
    s = str(value).strip()
    if ":" in s:
        parts = s.replace(",", ".").split(":")
        if len(parts) == 3:
            h, m, sec = parts
            return int(h) * 3600 + int(m) * 60 + float(sec)
    digits = re.sub(r"\D", "", s).zfill(8)
    if len(digits) >= 6:
        return int(digits[0:2]) * 3600 + int(digits[2:4]) * 60 + int(digits[4:6])
    return float(digits or 0)


def day_index(day) -> int:
    return int(re.sub(r"\D", "", str(day or "0")) or 0)


def egolife_sort_key(date, time_value) -> float:
    return day_index(date) * 86400.0 + clock_seconds(time_value)


def egolife_query_key(row: Dict) -> float:
    qt = row.get("query_time") or {}
    return egolife_sort_key(qt.get("date", "DAY0"), qt.get("time", "0"))


def fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def find_video_path(root: str, video_id_or_path: str) -> str:
    if not video_id_or_path:
        return ""
    p = Path(video_id_or_path)
    if p.exists():
        return str(p)
    rootp = Path(root) if root else Path("")
    raw = str(video_id_or_path)
    candidates = []
    if root:
        candidates.append(rootp / raw)
        if raw.startswith("data/"):
            candidates.append(rootp / raw.split("/", 2)[-1])
        raw_parts = Path(raw).parts
        matching_root_parts = [i for i, part in enumerate(raw_parts) if part == rootp.name]
        if matching_root_parts:
            candidates.append(rootp.joinpath(*raw_parts[matching_root_parts[-1] + 1 :]))
        stem = Path(raw).stem
        for ext in VIDEO_EXTS:
            candidates.append(rootp / (stem + ext))
            if len(stem) > 11:
                candidates.append(rootp / (stem[:11] + ext))
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return ""


def duration_scales(total_seconds: float) -> List[str]:
    """Choose text-log scales by stream duration, not benchmark name."""
    if total_seconds >= 24 * 3600:
        return ["30sec", "3min", "10min", "1h"]
    if total_seconds >= 3600:
        return ["10sec", "30sec", "3min", "10min"]
    return ["10sec", "30sec", "3min"]


def parse_scale_seconds(scale: str) -> int:
    s = scale.lower().strip()
    if s.endswith("sec"):
        return int(re.sub(r"\D", "", s) or 0)
    if s.endswith("min"):
        return int(re.sub(r"\D", "", s) or 0) * 60
    if s.endswith("h"):
        return int(re.sub(r"\D", "", s) or 0) * 3600
    return 0


def infer_bundle_topology(entries: Sequence[MemoryEntry]) -> str:
    streams = {entry.stream_id for entry in entries}
    span = memory_span_seconds(entries)
    if len(streams) > 1 or span >= 24 * 3600:
        return "multi_stream_long_memory"
    return "single_stream_video"


def memory_span_seconds(entries: Sequence[MemoryEntry]) -> float:
    keys = [entry.sort_key for entry in entries if entry.text_available]
    if not keys:
        ends = [entry.end for entry in entries]
        return max(ends) if ends else 0.0
    return max(keys) - min(keys)


def text_source_type(entries: Sequence[MemoryEntry]) -> str:
    if not any(entry.text_available for entry in entries):
        return "no_text"
    sources = {entry.text_source for entry in entries if entry.text_available}
    if sources == {"subtitle"}:
        return "subtitle"
    if sources == {"egolife_caption"}:
        return "prepared_caption"
    return "+".join(sorted(sources))


def preferred_scales(entries: Sequence[MemoryEntry]) -> List[str]:
    scales = []
    for entry in entries:
        if entry.granularity and entry.granularity not in scales:
            scales.append(entry.granularity)
    order = {"10sec": 0, "30sec": 1, "3min": 2, "10min": 3, "1h": 4, "none": 9}
    return sorted(scales, key=lambda scale: order.get(scale, 8))


def egolife_srt_base_time(path: Path, subject: str, date: str) -> float:
    pattern = rf"{re.escape(subject)}_{re.escape(date)}_(\d{{8}})\.srt$"
    match = re.search(pattern, path.name)
    if not match:
        match = re.search(r"_DAY\d+_(\d{8})\.srt$", path.name)
    return clock_seconds(match.group(1)) if match else 0.0


def build_egolife_clip_index(video_dir: str, subject: str) -> Dict[str, List[Dict[str, object]]]:
    root = Path(video_dir) if video_dir else Path("")
    if root and root.name != subject and (root / subject).exists():
        root = root / subject
    index: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    if not root.exists():
        return index
    for path in sorted(root.glob("DAY*/*.mp4")):
        match = re.search(r"(DAY\d+).*?_(\d{8})\.mp4$", path.name)
        if not match:
            continue
        date = match.group(1)
        index[date].append({"path": str(path), "start": clock_seconds(match.group(2))})
    for items in index.values():
        items.sort(key=lambda item: float(item["start"]))
    return index


def egolife_clip_for_time(
    index: Dict[str, List[Dict[str, object]]],
    date: str,
    seconds: float,
) -> str:
    for item in index.get(str(date), []):
        start = float(item["start"])
        if start <= seconds < start + 30:
            return str(item["path"])
    return ""


def aggregate_egolife_srt_blocks(
    blocks: Sequence[Dict[str, object]],
    subject: str,
    date: str,
    scale: str,
    source: str,
    clip_index: Optional[Dict[str, List[Dict[str, object]]]] = None,
) -> List[MemoryEntry]:
    seconds = parse_scale_seconds(scale)
    if seconds <= 0:
        return []
    buckets: Dict[int, List[Dict[str, object]]] = defaultdict(list)
    for block in blocks:
        start = float(block["start"])
        buckets[int(start // seconds)].append(block)
    entries: List[MemoryEntry] = []
    for bucket, items in buckets.items():
        items.sort(key=lambda item: float(item["start"]))
        start = bucket * seconds
        end = max(float(item["end"]) for item in items)
        text = " ".join(str(item.get("text", "")).strip() for item in items if str(item.get("text", "")).strip())
        if not text:
            continue
        media_path = ""
        if clip_index and scale == "30sec":
            media_path = egolife_clip_for_time(clip_index, date, start)
        entries.append(
            MemoryEntry(
                stream_id=f"{subject}:{date}",
                start=start,
                end=end,
                text=text,
                text_source=source,
                media_path=media_path,
                granularity=scale,
                sort_key=day_index(date) * 86400.0 + start,
                metadata={
                    "dataset": "ego_r1",
                    "subject": subject,
                    "date": date,
                    "source": source,
                },
            )
        )
    entries.sort(key=lambda entry: entry.sort_key)
    return entries


def compile_egor1_log(
    caption_root: str,
    subject: str,
    video_dir: str = "",
    granularities: Optional[Sequence[str]] = None,
) -> List[MemoryEntry]:
    """Compile Ego-R1/EgoLife DenseCaption + Transcript SRT files."""
    if granularities is None:
        granularities = ["30sec", "3min", "10min", "1h"]
    root = Path(caption_root)
    clip_index = build_egolife_clip_index(video_dir, subject) if video_dir else {}
    entries: List[MemoryEntry] = []
    for source_dir, source_name in [
        (root / "DenseCaption" / subject, "dense_caption"),
        (root / "Transcript" / subject, "transcript"),
    ]:
        if not source_dir.exists():
            continue
        blocks_by_day: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for path in sorted(source_dir.glob("DAY*/*.srt")):
            date = path.parent.name
            base = egolife_srt_base_time(path, subject, date)
            for block in parse_srt_blocks(str(path)):
                start = base + float(block["start"])
                end = base + float(block["end"])
                blocks_by_day[date].append({"start": start, "end": end, "text": block["text"]})
        for date, blocks in blocks_by_day.items():
            for scale in granularities:
                entries.extend(
                    aggregate_egolife_srt_blocks(
                        blocks,
                        subject=subject,
                        date=date,
                        scale=scale,
                        source=source_name,
                        clip_index=clip_index,
                    )
                )
    entries.sort(key=lambda entry: (entry.sort_key, entry.granularity, entry.text_source))
    return entries


def compile_egor1_bundle(
    caption_root: str,
    subject: str,
    video_dir: str = "",
    granularities: Optional[Sequence[str]] = None,
) -> MemoryBundle:
    entries = compile_egor1_log(
        caption_root,
        subject=subject,
        video_dir=video_dir,
        granularities=granularities,
    )
    return MemoryBundle(
        entries=entries,
        memory_topology=infer_bundle_topology(entries),
        memory_span_seconds=memory_span_seconds(entries),
        text_source_type=text_source_type(entries),
        preferred_scales=preferred_scales(entries),
        visual_available=any(entry.visual_available for entry in entries),
        metadata={"adapter": "ego_r1_srt_caption_transcript", "subject": subject},
    )


def parse_srt_timestamp(ts: str) -> float:
    ts = re.sub(r"[,.]+", ".", ts.strip())
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_srt_blocks(path: str) -> List[Dict[str, object]]:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    text = re.sub(r"<[^>]+>", "", text)
    lines = text.splitlines()
    timing_rows = [index for index, line in enumerate(lines) if "-->" in line]
    out = []
    for position, index in enumerate(timing_rows):
        tline = lines[index].strip()
        left, right = [part.strip() for part in tline.split("-->", 1)]
        next_index = timing_rows[position + 1] if position + 1 < len(timing_rows) else len(lines)
        rows = [
            line.strip()
            for line in lines[index + 1 : next_index]
            if line.strip() and not re.match(r"^\d+$", line.strip())
        ]
        if not rows:
            continue
        out.append(
            {
                "start": parse_srt_timestamp(left),
                "end": parse_srt_timestamp(right),
                "text": " ".join(rows),
            }
        )
    return out


def aggregate_subtitle_blocks(
    blocks: Sequence[Dict[str, object]],
    scale: str,
    stream_id: str,
    text_source: str,
    media_path: str,
) -> List[MemoryEntry]:
    seconds = parse_scale_seconds(scale)
    if seconds <= 0:
        return []
    buckets: Dict[int, List[Dict[str, object]]] = {}
    for block in blocks:
        start = float(block["start"])
        bucket = int(start // seconds)
        buckets.setdefault(bucket, []).append(block)
    out = []
    for bucket, items in buckets.items():
        items.sort(key=lambda x: float(x["start"]))
        start = bucket * seconds
        end = max(float(x["end"]) for x in items)
        text = " ".join(str(x["text"]) for x in items)
        out.append(
            MemoryEntry(
                stream_id=stream_id,
                start=start,
                end=end,
                text=text,
                text_source=text_source,
                media_path=media_path,
                granularity=scale,
                sort_key=start,
                metadata={"dataset": "videomme", "video_id": stream_id},
            )
        )
    out.sort(key=lambda x: x.sort_key)
    return out


def compile_videomme_log(
    video_id: str,
    subtitle_dir: str,
    video_dir: str = "",
    duration_seconds: Optional[float] = None,
    granularities: Optional[Sequence[str]] = None,
) -> List[MemoryEntry]:
    """Compile a Video-MME subtitle/video item into MemoryEntry objects."""
    media_path = find_video_path(video_dir, video_id)
    sub_path = Path(subtitle_dir) / f"{video_id}.srt"
    if not sub_path.exists():
        return [
            MemoryEntry(
                stream_id=video_id,
                start=0.0,
                end=float(duration_seconds or 0.0),
                text="",
                text_source="no_text",
                media_path=media_path,
                granularity="none",
                sort_key=0.0,
                metadata={"dataset": "videomme", "video_id": video_id, "no_subtitle": True},
            )
        ]
    blocks = parse_srt_blocks(str(sub_path))
    if duration_seconds is not None and float(duration_seconds) > 0.0:
        duration = float(duration_seconds)
        bounded = []
        for source in blocks:
            start = max(0.0, float(source["start"]))
            if start >= duration:
                continue
            end = min(duration, max(start, float(source["end"])))
            if end <= start:
                continue
            item = dict(source)
            item["start"] = start
            item["end"] = end
            bounded.append(item)
        blocks = bounded
    if not blocks:
        return [
            MemoryEntry(
                stream_id=video_id,
                start=0.0,
                end=float(duration_seconds or 0.0),
                text="",
                text_source="empty_subtitle",
                media_path=media_path,
                granularity="none",
                sort_key=0.0,
                metadata={"dataset": "videomme", "video_id": video_id, "empty_subtitle": True},
            )
        ]
    total = duration_seconds or max(float(block["end"]) for block in blocks)
    if granularities is None:
        granularities = duration_scales(total)
    entries: List[MemoryEntry] = []
    for gran in granularities:
        entries.extend(
            aggregate_subtitle_blocks(
                blocks,
                scale=gran,
                stream_id=video_id,
                text_source="subtitle",
                media_path=media_path,
            )
        )
    entries.sort(key=lambda x: (x.sort_key, x.granularity))
    return entries


def compile_videomme_bundle(
    video_id: str,
    subtitle_dir: str,
    video_dir: str = "",
    duration_seconds: Optional[float] = None,
    granularities: Optional[Sequence[str]] = None,
) -> MemoryBundle:
    entries = compile_videomme_log(
        video_id,
        subtitle_dir,
        video_dir=video_dir,
        duration_seconds=duration_seconds,
        granularities=granularities,
    )
    return MemoryBundle(
        entries=entries,
        memory_topology=infer_bundle_topology(entries),
        memory_span_seconds=memory_span_seconds(entries),
        text_source_type=text_source_type(entries),
        preferred_scales=preferred_scales(entries),
        visual_available=any(entry.visual_available for entry in entries),
        metadata={"adapter": "videomme_subtitle_video", "video_id": video_id},
    )
