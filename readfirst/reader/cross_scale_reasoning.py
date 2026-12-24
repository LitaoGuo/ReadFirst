"""Reasoning over cross-scale retrieval.

The controller's searches reach every scale of the memory at once.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from readfirst.reader.evidence_certificates import (
    CORE_POLICY as W3_CORE_POLICY,
    CORE_POLICY_HASH as W3_CORE_POLICY_HASH,
)
from readfirst.retrieval.cross_scale import (
    DEFAULT_CANDIDATES_PER_SCALE,
    EPISODIC_CANDIDATES_PER_SCALE,
    CrossScaleToolkit,
)


CORE_POLICY = deepcopy(W3_CORE_POLICY)
CORE_POLICY.update(
    {
        "name": "w19_worldmm_standard_agent_reranked_iterative_aris_v1",
        "parent_core_policy_hash": W3_CORE_POLICY_HASH,
        "opaque_toolkit_protocol": CrossScaleToolkit.protocol_version,
    }
)
CORE_POLICY["tool_policy"] = {
    **CORE_POLICY["tool_policy"],
    "episodic_candidate_generation": "cpu_bm25_per_scale_full_bank",
    "episodic_candidates_per_scale": EPISODIC_CANDIDATES_PER_SCALE,
    "episodic_default_candidates_per_unlisted_scale": DEFAULT_CANDIDATES_PER_SCALE,
    "episodic_cross_scale_selection": "minimax_answer_free_id_reranker",
    "episodic_rerank_fill": (
        "global_cpu_bm25_fills_only_unselected_slots_without_exceeding_result_budget"
    ),
}
CORE_POLICY_HASH = hashlib.sha256(
    json.dumps(CORE_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


__all__ = [
    "CORE_POLICY",
    "CORE_POLICY_HASH",
]
