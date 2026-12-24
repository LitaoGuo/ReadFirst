"""Bind the egocentric memory to the selective rerank toolkit.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

from readfirst.memory.builders.fine_captions import (
    BUILDER_POLICY_HASH as W14_BUILDER_POLICY_HASH,
)
from readfirst.memory.log import egolife_query_key
from readfirst.memory.multiscale import _load_multiscale_records
from readfirst.memory.ego_multiscale import (
    BUILDER_POLICY as W22_BUILDER_POLICY,
    BUILDER_POLICY_HASH as W22_BUILDER_POLICY_HASH,
    EgoMultiscaleMemoryFactory,
    _ego_hierarchy_records,
    builder_profile_hash as w22_builder_profile_hash,
)
from readfirst.retrieval.selective_rerank import SelectiveRerankToolkit


BUILDER_POLICY = deepcopy(W22_BUILDER_POLICY)
BUILDER_POLICY.update(
    {
        "name": "w26_complete_multiscale_fail_closed_memory_v1",
        "parent_builder_policy_hash": W22_BUILDER_POLICY_HASH,
        "configured_multiscale_source_policy": (
            "require_complete_hash_bound_sources_or_fail_without_legacy_fallback"
        ),
    }
)
BUILDER_POLICY_HASH = hashlib.sha256(
    json.dumps(BUILDER_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


def builder_profile_hash(profile: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            {
                "builder_policy_hash": BUILDER_POLICY_HASH,
                "w22_source_bound_profile_hash": w22_builder_profile_hash(profile),
            },
            ensure_ascii=True,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _require_complete_sources(profile: dict[str, Any], stream_key: str) -> None:
    kind = str(profile.get("builder_kind") or "")
    if kind == "ego_srt":
        fine_root = str(profile.get("ego_fine_memory_dir") or "")
        coarse_root = str(profile.get("ego_multiscale_memory_dir") or "")
        if not fine_root and not coarse_root:
            return
        if not fine_root or not coarse_root:
            raise ValueError(f"W-26 requires paired ego hierarchy roots for {stream_key}")
        for root in (fine_root, coarse_root):
            if not (Path(root) / f"{stream_key}.json").exists():
                raise ValueError(f"missing configured W-26 ego source for {stream_key}: {root}")
        if not _ego_hierarchy_records(profile, stream_key):
            raise ValueError(f"empty configured W-26 ego hierarchy for {stream_key}")
        return

    if kind != "hour_video_srt":
        return
    fine_root = str(profile.get("visual_memory_dir") or "")
    coarse_root = str(profile.get("multiscale_memory_dir") or "")
    if not fine_root and not coarse_root:
        return
    if not fine_root or not coarse_root:
        raise ValueError(f"W-26 requires paired hour-video hierarchy roots for {stream_key}")
    fine_path = Path(fine_root) / f"{stream_key}.json"
    coarse_path = Path(coarse_root) / f"{stream_key}.json"
    if not fine_path.exists() or not coarse_path.exists():
        raise ValueError(f"missing configured W-26 hour-video source for {stream_key}")
    fine = json.loads(fine_path.read_text(encoding="utf-8"))
    if str((fine.get("config") or {}).get("builder_policy_hash") or "") != W14_BUILDER_POLICY_HASH:
        raise ValueError(f"invalid configured W-26 fine source for {stream_key}")
    if int((fine.get("summary") or {}).get("missing_segments") or 0) != 0:
        raise ValueError(f"incomplete configured W-26 fine source for {stream_key}")
    coarse = json.loads(coarse_path.read_text(encoding="utf-8"))
    if Path(str((coarse.get("config") or {}).get("source") or "")).resolve() != fine_path.resolve():
        raise ValueError(f"W-26 hierarchy source path mismatch for {stream_key}")
    if not _load_multiscale_records(coarse_root, stream_key):
        raise ValueError(f"empty configured W-26 hour-video hierarchy for {stream_key}")


class EgoSelectiveMemoryFactory(EgoMultiscaleMemoryFactory):
    def __init__(self, profile: dict[str, Any], resolver) -> None:
        super().__init__(profile, resolver)
        self.profile_hash = builder_profile_hash(self.profile)

    def _compile(self, stream_key: str):
        _require_complete_sources(self.profile, stream_key)
        return super()._compile(stream_key)

    def coverage(self) -> dict[str, Any]:
        value = super().coverage()
        value["builder_profile_hash"] = self.profile_hash
        value["builder_policy_hash"] = BUILDER_POLICY_HASH
        return value

    def toolkit(self, row: dict[str, Any]) -> SelectiveRerankToolkit:
        stream_key = self._stream_key(row)
        before_key = None
        if str(self.profile.get("query_time_policy") or "none") == "memory_before_query_time":
            before_key = egolife_query_key(row)
        return SelectiveRerankToolkit(self._bank(stream_key), self.resolver, before_key=before_key)


__all__ = [
    "BUILDER_POLICY",
    "BUILDER_POLICY_HASH",
    "SelectiveRerankToolkit",
    "EgoSelectiveMemoryFactory",
    "_require_complete_sources",
    "builder_profile_hash",
]
