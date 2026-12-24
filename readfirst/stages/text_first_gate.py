"""Mask visual access while reading and independently check the answer."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

from readfirst.stages.reading_loop import (
    CORE_POLICY as W35_CORE_POLICY,
    CORE_POLICY_HASH as W35_CORE_POLICY_HASH,
    ReadingToolkit,
)


class TextMaskedToolkit(ReadingToolkit):

    protocol_version = "w48-text-masked-memory-toolkit-v1"

    def availability(self) -> dict[str, int]:
        counts = dict(super().availability())
        counts["visual_memory"] = 0
        counts["media"] = 0
        return counts

    def visual_candidates(
        self,
        query: str,
        *,
        start: float | None,
        end: float | None,
        limit: int,
        mode: str,
    ) -> dict[str, Any]:
        del query, start, end, limit
        self._stats[mode] += 1
        return {"status": "unavailable", "evidence": [], "segments": []}


def _sibling_toolkit(toolkit_cls: type[ReadingToolkit], source: ReadingToolkit) -> Any:

    return toolkit_cls(source._bank, source._resolver, before_key=source._before_key)


def _history_from_stage_result(stage_result: dict[str, Any]) -> list[dict[str, Any]]:

    outputs = stage_result["stage_outputs"]
    trace = stage_result["trace"]
    return [outputs[f"round_{index}"] for index in range(1, len(trace) + 1)]


def _new_calls_counter() -> dict[str, int]:
    return {
        "controller": 0,
        "episodic": 0,
        "semantic": 0,
        "text": 0,
        "vision": 0,
        "zoom": 0,
        "fusion": 0,
        "repair": 0,
    }


_GATE_RULE = {
    "name": "final_responder_resample_self_consistency",
    "description": "Escalate when two answers to the same evidence differ.",
    "resampled_call": "final_responder_only_no_new_retrieval",
    "history_reused_byte_identical": True,
}


def _make_core_policy(mode: str, *, stage2_fires_on_gate: bool) -> tuple[dict[str, Any], str]:
    policy = deepcopy(W35_CORE_POLICY)
    policy["name"] = f"readfirst_text_first_{mode}_v1"
    policy["parent_core_policy_hash"] = W35_CORE_POLICY_HASH
    policy["text_first"] = {
        "mode": mode,
        "stage1": "text_only_retrieval",
        "stage1_toolkit": TextMaskedToolkit.protocol_version,
        "gate": _GATE_RULE,
        "stage2_fires_on_gate": stage2_fires_on_gate,
        "final_answer_source": (
            "stage2_if_gate_fired_else_stage1" if stage2_fires_on_gate else "always_stage1"
        ),

    }
    policy_hash = hashlib.sha256(
        json.dumps(policy, ensure_ascii=True, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return policy, policy_hash


CORE_POLICY_GATED, CORE_POLICY_HASH_GATED = _make_core_policy(
    "gated", stage2_fires_on_gate=True
)


__all__ = [
    "CORE_POLICY_GATED",
    "CORE_POLICY_HASH_GATED",
    "TextMaskedToolkit",
]
