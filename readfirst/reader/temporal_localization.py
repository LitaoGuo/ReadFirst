"""One evidence-led temporal localisation policy, shared across datasets.

Where to look is decided from what was retrieved, not from the question
alone.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from readfirst.reader.selective_evidence import (
    CORE_POLICY as W25_CORE_POLICY,
    CORE_POLICY_HASH as W25_CORE_POLICY_HASH,
)


CONTROLLER_GUIDANCE = """Treat episodic search as the temporal localizer for visual inspection. When text is insufficient and visual evidence is needed, choose the narrowest directly relevant timestamped interval supported by retrieved evidence; use coarse summaries as context, not as a substitute for a more specific supported interval. First inspect that interval at moderate cost. Use Zoom on the same interval only when the visual observation is relevant to the queried event but the required temporal or spatial detail remains unresolved. If the observation is from the wrong event or actor, reformulate episodic search and localize a different interval before spending a Zoom call. A timestamp written in the question may directly ground an inspection range. Never derive a range from an answer option alone."""

CORE_POLICY = deepcopy(W25_CORE_POLICY)
CORE_POLICY.update(
    {
        "name": "w27_worldmm_standard_localize_then_zoom_iterative_aris_v1",
        "parent_core_policy_hash": W25_CORE_POLICY_HASH,
        "controller_prompt": "w27-evidence-led-localize-inspect-zoom-v1",
        "controller_temporal_policy": CONTROLLER_GUIDANCE,
    }
)
CORE_POLICY_HASH = hashlib.sha256(
    json.dumps(CORE_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


__all__ = [
    "CONTROLLER_GUIDANCE",
    "CORE_POLICY",
    "CORE_POLICY_HASH",
]
