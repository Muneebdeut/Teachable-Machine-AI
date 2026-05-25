"""In-memory session store — images kept in RAM, models saved to disk for export."""
from __future__ import annotations

import io
from typing import Dict, List, Tuple

from PIL import Image

# session_id → class_name → list of raw image bytes
SESSION_DATA: Dict[str, Dict[str, List[bytes]]] = {}


def get_session(session_id: str) -> Dict[str, List[bytes]]:
    if session_id not in SESSION_DATA:
        SESSION_DATA[session_id] = {}
    return SESSION_DATA[session_id]


def add_sample(session_id: str, class_name: str, raw: bytes) -> None:
    get_session(session_id).setdefault(class_name, []).append(raw)


def get_class_images(session_id: str, class_name: str) -> List[bytes]:
    return get_session(session_id).get(class_name, [])


def delete_sample(session_id: str, class_name: str, index: int) -> bool:
    d = get_session(session_id)
    lst = d.get(class_name, [])
    if index < 0 or index >= len(lst):
        return False
    lst.pop(index)
    if not lst:
        d.pop(class_name, None)
    return True


def delete_class(session_id: str, class_name: str) -> None:
    get_session(session_id).pop(class_name, None)


def reset_session(session_id: str) -> None:
    SESSION_DATA.pop(session_id, None)


def get_summary(session_id: str) -> dict:
    d = get_session(session_id)
    counts = {k: len(v) for k, v in d.items()}
    return {
        "classes": counts,
        "total_classes": len(counts),
        "total_images": sum(counts.values()),
    }


def get_thumbnails(session_id: str, class_name: str) -> List[Tuple[int, bytes]]:
    """Return (index, thumbnail_jpeg_bytes) for each sample."""
    out: List[Tuple[int, bytes]] = []
    for idx, raw in enumerate(get_class_images(session_id, class_name)):
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img.thumbnail((96, 96))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=75)
            out.append((idx, buf.getvalue()))
        except Exception:
            pass
    return out
