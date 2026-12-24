"""The policy the builder for the 10-second captions built from contact sheets runs with, and its hash.
"""
from __future__ import annotations

import json
import hashlib


SYSTEM_RULES = """Build concise answer-free multimodal event memory from independent short video segments.

For every segment, integrate only its labeled chronological frames and supplied ASR lines. Describe visible actors, actions, objects, scene, readable text, speech/audio content, and any directly visible within-segment order or change. Compress repeated shots and repeated details while preserving discriminative facts. Mention speech or audio only when supported by supplied ASR. Stay factual and neutral. Do not infer unseen actions, identity, intent, or events between sampled frames. Do not mention frame IDs, images, contact sheets, timestamps, or the input format. Do not answer any benchmark question or recommend an answer choice.

Return one JSON array and no markdown. Each object must have exactly these fields:
{"id":"S000001","visual_event":"...","speech_audio":"...","entities_objects":"...","ocr":"...","temporal_sequence":"..."}
Use an empty string when a field is unsupported."""

FRAME_PROTOCOL = (
    "Each image is one contact sheet for one segment. Its chronological frames "
    "are labeled <segment-id>-F1, <segment-id>-F2, ... at one frame per second; "
    "the final short segment may contain fewer frames. Do not mix evidence "
    "between segment IDs."
)

BUILDER_POLICY = {
    "name": "w14_minimax_answer_free_10sec_1fps_caption_builder_v6",
    "answer_free": True,
    "question_conditioned": False,
    "qa_annotations_opened": False,
    "model_backend": "minimax",
    "segment_seconds": 10.0,
    "sample_fps": 1.0,
    "segments_per_call": 8,
    "frame_sampling": "one_frame_per_second_from_segment_start_cpu_opencv",
    "frame_protocol": FRAME_PROTOCOL,
    "transcript_context": (
        "overlapping_stepfun_asr_only_when_native_interval_is_not_coarser_than_segment"
    ),
    "coarse_transcript_policy": "retain_as_separate_native_interval_memory_downstream",
    "deterministic_postprocessing": "remove_input_frame_number_references",
    "embedding_or_vector_model": False,
    "prompt": SYSTEM_RULES,
}

BUILDER_POLICY_HASH = hashlib.sha256(
    json.dumps(BUILDER_POLICY, ensure_ascii=True, sort_keys=True).encode("utf-8")
).hexdigest()


__all__ = [
    "BUILDER_POLICY",
    "BUILDER_POLICY_HASH",
    "FRAME_PROTOCOL",
    "SYSTEM_RULES",
]
