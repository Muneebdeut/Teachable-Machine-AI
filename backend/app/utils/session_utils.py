import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import HTTPException

from app.core.config import SESSIONS_DIR, SESSION_TTL_MINUTES


def sanitize_session_id(session_id: str) -> str:
    session_id = session_id.strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="Session ID is required.")
    return re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)


def get_session_model_path(session_id: str) -> Path:
    safe_id = sanitize_session_id(session_id)
    p = SESSIONS_DIR / safe_id / "model.pkl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def delete_session_data(session_id: str) -> dict:
    safe_id = sanitize_session_id(session_id)
    d = SESSIONS_DIR / safe_id
    if d.exists():
        shutil.rmtree(d)
    return {"session_id": safe_id, "deleted": True}


def cleanup_old_sessions() -> dict:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    deleted = []
    for d in SESSIONS_DIR.iterdir():
        if not d.is_dir():
            continue
        if now - datetime.fromtimestamp(d.stat().st_mtime) > timedelta(minutes=SESSION_TTL_MINUTES):
            shutil.rmtree(d)
            deleted.append(d.name)
    return {"deleted_sessions": deleted, "deleted_count": len(deleted)}
