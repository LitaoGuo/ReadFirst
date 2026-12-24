"""The multi-scale textual memory.

Every window of video at every scale becomes a text record, and the union
over scales is the memory the reader searches. Episodic records at the
finest scale merge what is visible with what is spoken in the same window;
coarser scales summarise bottom-up, each summary citing the finer records it
distils. No record ever sees a question, an option or a label.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from readfirst.memory.builders.multiscale_summaries import (
    BUILDER_POLICY_HASH as MULTISCALE_BUILDER_POLICY_HASH,
)
from readfirst.memory.log import find_video_path, parse_srt_blocks
from readfirst.memory.bank import _FullMemoryIndex, _record_id
from readfirst.memory.dense_segments import (
    BUILDER_POLICY_HASH as W14_BUILDER_POLICY_HASH,
    DenseSegmentMemoryFactory,
    builder_profile_hash as w14_builder_profile_hash,
)


BUILDER_POLICY = {
    "name": "w18_worldmm_style_multimodal_multiscale_memory_builder_v3",
    "parent_builder_policy_hash": W14_BUILDER_POLICY_HASH,
    "multiscale_builder_policy_hash": MULTISCALE_BUILDER_POLICY_HASH,
    "answer_free": True,
    "retrieval_backend": "cpu_bm25_full_bank",
    "sparse_retrieval_implementation": "exact_inverted_bm25_v1",
    "embedding_or_vector_retrieval": False,
    "episodic_source_policy": (
        "replace_hour_video_raw_asr_scales_with_complete_minimax_multimodal_hierarchy"
    ),
    "native_asr_policy": (
        "retain_coarse_asr_at_its_true_interval_when_it_cannot_be_fused_into_fine_caption"
    ),
    "summary_asr_policy": "fuse_native_asr_only_at_equal_or_coarser_summary_windows",
    "fine_scale": "10sec_multiframe_plus_asr",
    "summary_scales": ["30sec", "3min", "10min"],
    "question_conditioned_preprocessing": False,
    "common_tool_protocol": [
        "search_episodic",
        "search_semantic",
        "inspect_visual",
        "zoom",
    ],
}
BUILDER_POLICY_HASH = hashlib.sha256(
    json.dumps(BUILDER_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def builder_profile_hash(profile: dict[str, Any]) -> str:
    root_value = str(profile.get("multiscale_memory_dir") or "")
    sources = {}
    if root_value:
        sources = {
            str(path.resolve()): _sha256_file(path)
            for path in sorted(Path(root_value).glob("*.json"))
        }
    return hashlib.sha256(
        json.dumps(
            {
                "builder_policy_hash": BUILDER_POLICY_HASH,
                "w14_source_bound_profile_hash": w14_builder_profile_hash(profile),
                "multiscale_sources": sources,
            },
            ensure_ascii=True,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _load_multiscale_records(
    root_value: str, stream_key: str
) -> list[dict[str, Any]]:
    if not root_value:
        return []
    path = Path(root_value) / f"{stream_key}.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload.get("config") or {}
    required = {
        "builder_policy_hash": MULTISCALE_BUILDER_POLICY_HASH,
        "model_backend": "minimax",
        "answer_free": True,
        "question_conditioned": False,
        "video_id": stream_key,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"invalid W-18 multiscale source {path}: {key}")
    if int((payload.get("summary") or {}).get("missing") or 0) != 0:
        raise ValueError(f"incomplete W-18 multiscale source {path}")
    fine_source = Path(str(config.get("source") or ""))
    if not fine_source.exists() or _sha256_file(fine_source) != str(
        config.get("source_sha256") or ""
    ):
        raise ValueError(f"stale W-18 fine-caption source for {path}")
    fine_payload = json.loads(fine_source.read_text(encoding="utf-8"))
    subtitle_source = Path(str(config.get("subtitle") or ""))
    if not subtitle_source.exists() or _sha256_file(subtitle_source) != str(
        config.get("subtitle_sha256") or ""
    ):
        raise ValueError(f"stale W-18 native subtitle source for {path}")
    media_path = str((fine_payload.get("config") or {}).get("media") or "")

    records = []
    scales = payload.get("scales") or {}
    for scale in BUILDER_POLICY["summary_scales"]:
        for item in scales.get(scale) or []:
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            start = float(item.get("start") or 0.0)
            end = max(start, float(item.get("end") or start))
            record = {
                "memory_type": "episodic",
                "stream_id": stream_key,
                "start": start,
                "end": end,
                "local_start": start,
                "local_end": end,
                "date": "",
                "text": text,
                "source": "minimax_answer_free_multimodal_summary",
                "scale": scale,
                "media_path": media_path,
                "support_memory_ids": list(item.get("source_ids") or []),
            }
            record["memory_id"] = _record_id(record)
            records.append(record)
    return records


def _replace_hour_video_asr_hierarchy(
    records: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    native_asr: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not summaries:
        return records
    replaced_scales = {"10sec", "30sec", "3min", "10min"}
    retained = [
        record
        for record in records
        if not (
            record.get("memory_type") == "episodic"
            and record.get("source") == "subtitle"
            and str(record.get("scale") or "") in replaced_scales
        )
    ]
    return [*retained, *summaries, *native_asr]


def _load_coarse_native_asr_records(
    profile: dict[str, Any], stream_key: str
) -> list[dict[str, Any]]:
    subtitle = Path(str(profile.get("subtitle_dir") or "")) / f"{stream_key}.srt"
    if not subtitle.exists():
        return []
    fine_seconds = float(profile.get("visual_memory_interval_seconds") or 10.0)
    media_path = find_video_path(str(profile.get("media_root") or ""), stream_key)
    records = []
    for block in parse_srt_blocks(str(subtitle)):
        start = float(block["start"])
        end = max(start, float(block["end"]))
        text = str(block.get("text") or "").strip()
        if not text or end - start <= fine_seconds + 1e-6:
            continue
        record = {
            "memory_type": "episodic",
            "stream_id": stream_key,
            "start": start,
            "end": end,
            "local_start": start,
            "local_end": end,
            "date": "",
            "text": text,
            "source": "native_subtitle",
            "scale": "native_asr",
            "media_path": media_path,
        }
        record["memory_id"] = _record_id(record)
        records.append(record)
    return records


class MultiscaleMemoryFactory(DenseSegmentMemoryFactory):
    def __init__(self, profile: dict[str, Any], resolver) -> None:
        super().__init__(profile, resolver)
        self.profile_hash = builder_profile_hash(self.profile)

    def _compile(self, stream_key: str) -> _FullMemoryIndex:
        bank = super()._compile(stream_key)
        summaries = _load_multiscale_records(
            str(self.profile.get("multiscale_memory_dir") or ""), stream_key
        )
        if self.profile.get("builder_kind") != "hour_video_srt":
            return bank
        native_asr = _load_coarse_native_asr_records(self.profile, stream_key)
        return _FullMemoryIndex(
            _replace_hour_video_asr_hierarchy(bank.records, summaries, native_asr)
        )

    def coverage(self) -> dict[str, Any]:
        value = super().coverage()
        value["builder_profile_hash"] = self.profile_hash
        value["builder_policy_hash"] = BUILDER_POLICY_HASH
        return value


__all__ = [
    "BUILDER_POLICY",
    "BUILDER_POLICY_HASH",
    "MultiscaleMemoryFactory",
    "_load_multiscale_records",
    "_load_coarse_native_asr_records",
    "_replace_hour_video_asr_hierarchy",
    "builder_profile_hash",
]
