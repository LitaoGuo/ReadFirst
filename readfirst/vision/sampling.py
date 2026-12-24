"""Frame sampling and zoom blocks for the visual stages.

The zoom reads its frame count and radius from the visual_sampling entry
of CORE_POLICY below, which is why the policy and the prompt versions it
records travel with these helpers.
"""
from __future__ import annotations

from readfirst.vision.frames import (
    crop_atlas_grid,
    crop_cell,
    encode_frame_b64,
    encode_labeled_frames,
    even_indices_in_range,
    grab_frames_by_indices,
    image_block,
    label_frame,
)
from typing import Any
from pathlib import Path
import math
from readfirst.types import FORBIDDEN_CORE_KEYS


STAGE_ORDER = ("text", "vision", "zoom", "fusion")


TEXT_PROMPT_VERSION = "u25-shared-text-evidence-v1"


VISION_PROMPT_VERSION = "u25-shared-visual-inspection-v2"


ZOOM_PROMPT_VERSION = "u25-shared-temporal-spatial-zoom-v1"


FUSION_PROMPT_VERSION = "u25-shared-evidence-fusion-v1"


CORE_POLICY = {
    "name": "u25_strict_end_to_end_progressive_aris",
    "model_backend": "minimax",
    "stage_order": list(STAGE_ORDER),
    "early_exit": "first_supported_stage_at_shared_threshold",
    "support_threshold": 0.72,
    "text_prompt": TEXT_PROMPT_VERSION,
    "vision_prompt": VISION_PROMPT_VERSION,
    "zoom_prompt": ZOOM_PROMPT_VERSION,
    "fusion_prompt": FUSION_PROMPT_VERSION,
    "visual_sampling": {
        "segments": 2,
        "base_frames": 12,
        "base_radius_seconds": 35.0,
        "zoom_frames": 20,
        "zoom_radius_seconds": 16.0,
        "spatial_zoom": "base-selected full frame plus cell crop plus 3x3 atlas",
    },
    "fusion_max_tokens": 420,
    "equivalent_option_resolution": "canonical_first_label_for_identical_normalized_text",
    "forbidden_core_routes": sorted(FORBIDDEN_CORE_KEYS),
}


def _video_info(path: str) -> tuple[int, float, float]:
    if not path or not Path(path).exists():
        return 0, 0.0, 0.0
    import cv2

    cap = cv2.VideoCapture(path)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    duration = frames / fps if frames > 0 and fps > 0 else 0.0
    return frames, fps, duration


def _sample_segments(
    segments: list[dict[str, Any]],
    *,
    nframes: int,
    radius: float,
    max_segments: int,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, Any]], str, str]:
    usable = [item for item in segments if item.get("path") and Path(str(item["path"])).exists()][:max_segments]
    if not usable:
        return [], [], "", ""
    per_segment = max(2, int(math.ceil(nframes / len(usable))))
    all_frames: list[tuple[int, int, Any]] = []
    notes: list[str] = []
    transcripts: list[str] = []
    for segment_index, segment in enumerate(usable):
        path = str(segment["path"])
        total, fps, duration = _video_info(path)
        if total <= 0 or fps <= 0:
            continue
        hit_start = float(segment.get("hit_start") or segment.get("start") or 0.0)
        hit_end = float(segment.get("hit_end") or segment.get("end") or hit_start)
        center = (hit_start + hit_end) / 2.0
        start = max(0.0, min(hit_start - radius, center - 1.0))
        end = min(duration, max(hit_end + radius, center + 1.0))
        if end <= start:
            start, end = 0.0, duration
        start_idx = max(0, min(total - 1, int(round(start * fps))))
        end_idx = max(start_idx, min(total - 1, int(round(end * fps))))
        samples = grab_frames_by_indices(path, even_indices_in_range(start_idx, end_idx, per_segment))
        for frame_index, frame in samples:
            all_frames.append((segment_index, frame_index, frame))
        notes.append(f"window{segment_index + 1}={start:.1f}-{end:.1f}s")
        text = str(segment.get("text") or "").strip()
        if text:
            transcripts.append(f"[{start:.1f}-{end:.1f}s] {text}")
    all_frames = all_frames[:nframes]
    labeled = [(f"F{index:02d}", frame) for index, (_, _, frame) in enumerate(all_frames, 1)]
    blocks, _ = encode_labeled_frames(labeled, pack_grid=False, frame_maxsz=448)
    frame_map = ", ".join(
        f"F{index:02d}=window{segment_index + 1}:frame{frame_index}"
        for index, (segment_index, frame_index, _) in enumerate(all_frames, 1)
    )
    return blocks, all_frames, "; ".join(notes + [frame_map]), "\n".join(transcripts)


def _zoom_blocks(
    segments: list[dict[str, Any]],
    base_frames: list[tuple[int, int, Any]],
    focus_frame: int,
    focus_cell: str,
) -> tuple[list[dict[str, Any]], str, str]:
    if not base_frames:
        return [], "", ""
    selected_index = max(0, min(len(base_frames) - 1, focus_frame - 1))
    segment_index, _, selected_frame = base_frames[selected_index]
    segment = segments[min(segment_index, len(segments) - 1)]
    blocks, _, note, transcript = _sample_segments(
        [segment],
        nframes=int(CORE_POLICY["visual_sampling"]["zoom_frames"]),
        radius=float(CORE_POLICY["visual_sampling"]["zoom_radius_seconds"]),
        max_segments=1,
    )
    crop = crop_cell(selected_frame, focus_cell)
    blocks.append(image_block(encode_frame_b64(label_frame(selected_frame, "ZOOM-FULL"), maxsz=1000, quality=88)))
    if getattr(crop, "size", 0) > 0:
        blocks.append(image_block(encode_frame_b64(label_frame(crop, "ZOOM-CROP"), maxsz=1000, quality=88)))
    atlas = crop_atlas_grid(selected_frame, tile_size=320)
    blocks.append(image_block(encode_frame_b64(atlas, maxsz=1400, quality=88)))
    return blocks, f"{note}; detail=F{selected_index + 1:02d}/{focus_cell}", transcript


__all__ = [
    "_sample_segments",
    "_video_info",
    "_zoom_blocks",
]
