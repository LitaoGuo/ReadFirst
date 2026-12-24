"""The normalised egocentric hierarchy, 30 seconds to one hour.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from readfirst.memory.builders.ego_fine_captions import (
    BUILDER_POLICY_HASH as W20_BUILDER_POLICY_HASH,
)
from readfirst.memory.builders.ego_multiscale_summaries import (
    BUILDER_POLICY_HASH as W21_BUILDER_POLICY_HASH,
)
from readfirst.memory.bank import _FullMemoryIndex, _record_id
from readfirst.memory.multiscale import (
    BUILDER_POLICY_HASH as W18_BUILDER_POLICY_HASH,
    MultiscaleMemoryFactory,
    builder_profile_hash as w18_builder_profile_hash,
)


BUILDER_POLICY = {
    "name": "w22_normalized_egocentric_and_hour_multiscale_memory_v1",
    "parent_builder_policy_hash": W18_BUILDER_POLICY_HASH,
    "ego_fine_builder_policy_hash": W20_BUILDER_POLICY_HASH,
    "ego_multiscale_builder_policy_hash": W21_BUILDER_POLICY_HASH,
    "answer_free": True,
    "retrieval_backend": "cpu_bm25_full_bank",
    "embedding_or_vector_retrieval": False,
    "ego_source_policy": (
        "atomically_replace_raw_ego_episodic_scales_only_when_complete_fine_and_hierarchy_exist"
    ),
    "ego_scales": ["30sec", "3min", "10min", "1h"],
    "hour_video_policy": "inherit_complete_w18_multimodal_hierarchy_and_native_asr",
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
    sources = {}
    for key in ("ego_fine_memory_dir", "ego_multiscale_memory_dir"):
        root_value = str(profile.get(key) or "")
        if not root_value:
            continue
        for path in sorted(Path(root_value).glob("*.json")):
            sources[str(path.resolve())] = _sha256_file(path)
    return hashlib.sha256(
        json.dumps(
            {
                "builder_policy_hash": BUILDER_POLICY_HASH,
                "w18_source_bound_profile_hash": w18_builder_profile_hash(profile),
                "ego_sources": sources,
            },
            ensure_ascii=True,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _read_complete_source(
    root_value: str,
    subject: str,
    *,
    policy_hash: str,
    missing_key: str,
) -> tuple[Path, dict[str, Any]] | None:
    if not root_value:
        return None
    path = Path(root_value) / f"{subject}.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload.get("config") or {}
    required = {
        "builder_policy_hash": policy_hash,
        "model_backend": "minimax",
        "answer_free": True,
        "question_conditioned": False,
        "subject": subject,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"invalid W-22 ego source {path}: {key}")
    if int((payload.get("summary") or {}).get(missing_key) or 0) != 0:
        raise ValueError(f"incomplete W-22 ego source {path}")
    return path, payload


def _ego_hierarchy_records(
    profile: dict[str, Any], subject: str
) -> list[dict[str, Any]]:
    fine_source = _read_complete_source(
        str(profile.get("ego_fine_memory_dir") or ""),
        subject,
        policy_hash=W20_BUILDER_POLICY_HASH,
        missing_key="missing_events",
    )
    multiscale_source = _read_complete_source(
        str(profile.get("ego_multiscale_memory_dir") or ""),
        subject,
        policy_hash=W21_BUILDER_POLICY_HASH,
        missing_key="missing",
    )
    if fine_source is None and multiscale_source is None:
        return []
    if fine_source is None or multiscale_source is None:
        raise ValueError(f"W-22 requires both complete ego hierarchy sources for {subject}")
    fine_path, fine = fine_source
    _, multiscale = multiscale_source
    multiscale_config = multiscale.get("config") or {}
    if Path(str(multiscale_config.get("source") or "")).resolve() != fine_path.resolve():
        raise ValueError(f"W-22 hierarchy source path mismatch for {subject}")
    if str(multiscale_config.get("source_sha256") or "") != _sha256_file(fine_path):
        raise ValueError(f"W-22 stale fine hierarchy source for {subject}")

    records = []
    sources = [("30sec", fine.get("entries") or [])]
    sources.extend(
        (scale, (multiscale.get("scales") or {}).get(scale) or [])
        for scale in ("3min", "10min", "1h")
    )
    for scale, entries in sources:
        for item in entries:
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            start = float(item.get("start") or 0.0)
            end = max(start, float(item.get("end") or start))
            record = {
                "memory_type": "episodic",
                "stream_id": str(item.get("stream_id") or subject),
                "start": start,
                "end": end,
                "local_start": float(item.get("local_start", start)),
                "local_end": float(item.get("local_end", end)),
                "date": str(item.get("date") or ""),
                "text": text,
                "source": (
                    "minimax_answer_free_normalized_ego_fine"
                    if scale == "30sec"
                    else "minimax_answer_free_normalized_ego_summary"
                ),
                "scale": scale,
                "media_path": str(item.get("media_path") or ""),
                "support_memory_ids": list(item.get("source_ids") or []),
            }
            record["memory_id"] = _record_id(record)
            records.append(record)
    return records


def _replace_ego_episodic_hierarchy(
    records: list[dict[str, Any]], hierarchy: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not hierarchy:
        return records
    scales = set(BUILDER_POLICY["ego_scales"])
    retained = [
        record
        for record in records
        if not (
            record.get("memory_type") == "episodic"
            and str(record.get("scale") or "") in scales
        )
    ]
    return [*retained, *hierarchy]


class EgoMultiscaleMemoryFactory(MultiscaleMemoryFactory):
    def __init__(self, profile: dict[str, Any], resolver) -> None:
        super().__init__(profile, resolver)
        self.profile_hash = builder_profile_hash(self.profile)

    def _compile(self, stream_key: str) -> _FullMemoryIndex:
        bank = super()._compile(stream_key)
        if self.profile.get("builder_kind") != "ego_srt":
            return bank
        hierarchy = _ego_hierarchy_records(self.profile, stream_key)
        return _FullMemoryIndex(_replace_ego_episodic_hierarchy(bank.records, hierarchy))

    def coverage(self) -> dict[str, Any]:
        value = super().coverage()
        value["builder_profile_hash"] = self.profile_hash
        value["builder_policy_hash"] = BUILDER_POLICY_HASH
        return value


__all__ = [
    "BUILDER_POLICY",
    "BUILDER_POLICY_HASH",
    "EgoMultiscaleMemoryFactory",
    "_ego_hierarchy_records",
    "_replace_ego_episodic_hierarchy",
    "builder_profile_hash",
]
