"""Frame access and image encoding for the visual stages.\n\nReads frames by index, labels and packs them into contact sheets, crops\ngrid cells, and builds the image blocks each model backend expects.\n"""

import cv2
from typing import Dict, List, Sequence, Tuple
import base64
import numpy as np


SPATIAL_CELLS = {
    "top-left": (0, 0),
    "top-center": (0, 1),
    "top-right": (0, 2),
    "middle-left": (1, 0),
    "center": (1, 1),
    "middle-right": (1, 2),
    "bottom-left": (2, 0),
    "bottom-center": (2, 1),
    "bottom-right": (2, 2),
}


def grab_frames_by_indices(video_path: str, indices: Sequence[int]) -> List[Tuple[int, object]]:
    out = []
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return out
    idxs = sorted(set(max(0, min(total - 1, int(ix))) for ix in indices))
    for ix in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, ix)
        ok, frame = cap.read()
        if not ok:
            continue
        out.append((ix, frame))
    cap.release()
    return out


def encode_frame_b64(frame, maxsz: int = 448, quality: int = 85) -> str:
    h, w = frame.shape[:2]
    if max(h, w) > maxsz:
        scale = maxsz / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode()


def label_frame(frame, label: str):
    out = frame.copy()
    width = max(74, 14 + len(str(label)) * 12)
    cv2.rectangle(out, (0, 0), (width, 24), (0, 0, 0), -1)
    cv2.putText(out, label, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def pack_grid4_labeled(frames_with_labels: Sequence[Tuple[str, object]]):
    panels = [label_frame(frame, label) for label, frame in frames_with_labels[:4]]
    if not panels:
        return None
    cell_h = max(frame.shape[0] for frame in panels)
    cell_w = max(frame.shape[1] for frame in panels)
    gap = 4
    canvas = np.full((cell_h * 2 + gap, cell_w * 2 + gap, 3), 255, dtype=np.uint8)
    for i, frame in enumerate(panels):
        row, col = divmod(i, 2)
        y = row * (cell_h + gap)
        x = col * (cell_w + gap)
        h, w = frame.shape[:2]
        canvas[y : y + h, x : x + w] = frame
    return canvas


def even_indices_in_range(start: int, end: int, nframes: int) -> List[int]:
    if nframes <= 0 or end < start:
        return []
    if nframes == 1 or start == end:
        return [max(0, start)]
    return sorted(set(int(round(start + i * (end - start) / max(nframes - 1, 1))) for i in range(nframes)))


def resize_for_panel(frame, maxsz: int):
    h, w = frame.shape[:2]
    if max(h, w) <= maxsz:
        return frame
    scale = maxsz / max(h, w)
    return cv2.resize(frame, (int(w * scale), int(h * scale)))


def encode_labeled_frames(frames: Sequence[Tuple[str, object]], pack_grid: bool, frame_maxsz: int) -> Tuple[List[Dict[str, object]], str]:
    if not frames:
        return [], "none"
    if pack_grid:
        blocks = []
        for start in range(0, len(frames), 4):
            panels = [(label, resize_for_panel(frame, frame_maxsz)) for label, frame in frames[start : start + 4]]
            grid = pack_grid4_labeled(panels)
            if grid is not None:
                blocks.append(image_block(encode_frame_b64(grid, maxsz=frame_maxsz * 2 + 8, quality=84)))
        return blocks, "grid4"
    return [
        image_block(encode_frame_b64(label_frame(frame, label), maxsz=frame_maxsz, quality=86))
        for label, frame in frames
    ], "frames"


def image_block(b64: str) -> Dict[str, object]:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}


def crop_cell(frame, cell: str, margin: float = 0.15):
    h, w = frame.shape[:2]
    row, col = SPATIAL_CELLS[cell]
    y0 = max(0, int((row / 3 - margin) * h))
    y1 = min(h, int(((row + 1) / 3 + margin) * h))
    x0 = max(0, int((col / 3 - margin) * w))
    x1 = min(w, int(((col + 1) / 3 + margin) * w))
    return frame[y0:y1, x0:x1]


def crop_atlas_grid(frame, tile_size: int = 384, margin: float = 0.02):
    """Build a labeled 3x3 local-detail atlas from one frame."""
    h, w = frame.shape[:2]
    gap = 6
    canvas = np.full((tile_size * 3 + gap * 2, tile_size * 3 + gap * 2, 3), 255, dtype=np.uint8)
    for name, (row, col) in SPATIAL_CELLS.items():
        y0 = max(0, int((row / 3 - margin) * h))
        y1 = min(h, int(((row + 1) / 3 + margin) * h))
        x0 = max(0, int((col / 3 - margin) * w))
        x1 = min(w, int(((col + 1) / 3 + margin) * w))
        crop = frame[y0:y1, x0:x1]
        if getattr(crop, "size", 0) <= 0:
            continue
        ch, cw = crop.shape[:2]
        scale = min(tile_size / max(ch, 1), tile_size / max(cw, 1))
        resized = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))))
        panel = np.full((tile_size, tile_size, 3), 245, dtype=np.uint8)
        rh, rw = resized.shape[:2]
        y = max(0, (tile_size - rh) // 2)
        x = max(0, (tile_size - rw) // 2)
        panel[y : y + rh, x : x + rw] = resized[: tile_size - y, : tile_size - x]
        panel = label_frame(panel, name)
        yy = row * (tile_size + gap)
        xx = col * (tile_size + gap)
        canvas[yy : yy + tile_size, xx : xx + tile_size] = panel
    return canvas


__all__ = [
    "encode_labeled_frames",
    "grab_frames_by_indices",
    "crop_atlas_grid",
    "crop_cell",
    "encode_frame_b64",
    "image_block",
    "label_frame",
    "even_indices_in_range",
]
