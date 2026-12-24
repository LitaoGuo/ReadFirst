"""Default text and vision calls, and parsing of what they return.
"""
from __future__ import annotations

import base64
from typing import Any, Sequence

from readfirst.llm import chat_text, chat_vision


def _default_text_call(prompt: str, max_tokens: int) -> str | None:
    return chat_text(prompt, max_tokens=max_tokens, temperature=0.0, backend="minimax")


def _compact_vision_blocks(
    blocks: Sequence[dict[str, Any]], max_blocks: int = 12
) -> list[dict[str, Any]]:
    import cv2
    import numpy as np

    selected = list(blocks)
    if len(selected) > max_blocks:
        detail_count = min(3, len(selected))
        temporal = selected[:-detail_count]
        keep_temporal = max(1, max_blocks - detail_count)
        indices = [
            round(index * (len(temporal) - 1) / max(keep_temporal - 1, 1))
            for index in range(keep_temporal)
        ]
        selected = [temporal[index] for index in dict.fromkeys(indices)] + selected[-detail_count:]

    compact = []
    for block in selected:
        source = block.get("source") if isinstance(block, dict) else None
        data = source.get("data") if isinstance(source, dict) else ""
        if not data:
            continue
        try:
            encoded = np.frombuffer(base64.b64decode(data), dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                continue
            height, width = image.shape[:2]
            if max(height, width) > 320:
                scale = 320.0 / max(height, width)
                image = cv2.resize(
                    image,
                    (max(1, int(width * scale)), max(1, int(height * scale))),
                )
            ok, payload = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                compact.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64.b64encode(payload.tobytes()).decode("ascii"),
                        },
                    }
                )
        except Exception:
            continue
    return compact


def _default_vision_call(
    blocks: Sequence[dict[str, Any]], prompt: str, max_tokens: int
) -> str | None:
    raw = chat_vision(blocks, prompt, max_tokens=max_tokens, temperature=0.0, backend="minimax")
    if raw:
        return raw
    compact = _compact_vision_blocks(blocks)
    if not compact:
        return None
    compact_prompt = prompt.encode("ascii", "backslashreplace").decode("ascii")
    raw = chat_vision(
        compact,
        compact_prompt,
        max_tokens=max_tokens,
        temperature=0.0,
        backend="minimax",
    )
    if raw:
        return raw

    last_index = len(blocks) - 1
    representative_indices = list(
        dict.fromkeys(round(last_index * fraction) for fraction in (0.25, 0.5, 0.75))
    )
    for index in representative_indices:
        single = _compact_vision_blocks([blocks[index]], max_blocks=1)
        if not single:
            continue
        representative_prompt = (
            compact_prompt
            + f"\n\nTransport fallback: the only attached image is original frame "
            f"{index + 1} of {len(blocks)}. Preserve that index if returning focus_frame."
        )
        raw = chat_vision(
            single,
            representative_prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            backend="minimax",
        )
        if raw:
            return raw
    return None


__all__ = [
    "_default_text_call",
    "_default_vision_call",
]
