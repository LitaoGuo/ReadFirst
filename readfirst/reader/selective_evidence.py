"""Reasoning over a rerank that may return nothing.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from readfirst.reader.cross_scale_reasoning import (
    CORE_POLICY as W19_CORE_POLICY,
    CORE_POLICY_HASH as W19_CORE_POLICY_HASH,
)
from readfirst.retrieval.selective_rerank import SelectiveRerankToolkit


CORE_POLICY = deepcopy(W19_CORE_POLICY)
CORE_POLICY.update(
    {
        "name": "w25_worldmm_standard_selective_agent_reranked_iterative_aris_v1",
        "parent_core_policy_hash": W19_CORE_POLICY_HASH,
        "opaque_toolkit_protocol": SelectiveRerankToolkit.protocol_version,
    }
)
CORE_POLICY["tool_policy"] = {
    **CORE_POLICY["tool_policy"],
    "episodic_rerank_valid_empty": "return_unavailable_and_allow_agent_requery",
    "episodic_rerank_partial": "return_only_ids_selected_by_minimax",
    "episodic_rerank_fill": "cpu_bm25_only_when_reranker_response_is_unparseable",
    "causal_visibility": "record_end_at_or_before_query_time",
}
CORE_POLICY_HASH = hashlib.sha256(
    json.dumps(CORE_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


__all__ = [
    "CORE_POLICY",
    "CORE_POLICY_HASH",
]
