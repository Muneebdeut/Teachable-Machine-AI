import io
from typing import List

from fastapi import HTTPException, UploadFile
from PIL import Image

import app.store as store
from app.core.config import ALLOWED_IMAGE_EXTENSIONS, MAX_IMAGE_SIZE_BYTES


def sanitize_class_name(class_name: str) -> str:
    """
    Validate and return the class name as-is (stripped).
    Class names are stored purely in memory (not on disk), so we do NOT
    replace spaces or special chars — doing so caused a mismatch between
    the name the frontend sends ('Class 1') and the name stored ('Class_1'),
    which broke prediction labels and dataset-summary lookups.
    """
    cleaned = class_name.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Class name cannot be empty.")
    if len(cleaned) > 100:
        raise HTTPException(status_code=400, detail="Class name too long (max 100 chars).")
    return cleaned


async def save_uploaded_images(session_id: str, class_name: str, files: List[UploadFile]) -> dict:
    safe_name = sanitize_class_name(class_name)
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    saved = 0
    for file in files:
        ext = ("." + file.filename.rsplit(".", 1)[-1].lower()) if "." in (file.filename or "") else ""
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Invalid file type: {file.filename}")

        raw = await file.read()
        if len(raw) > MAX_IMAGE_SIZE_BYTES:
            raise HTTPException(status_code=400, detail=f"File too large: {file.filename}")

        try:
            Image.open(io.BytesIO(raw)).verify()
        except Exception:
            raise HTTPException(status_code=400, detail=f"Invalid image: {file.filename}")

        store.add_sample(session_id, safe_name, raw)
        saved += 1

    return {"class_name": safe_name, "saved_count": saved}


def get_dataset_summary(session_id: str) -> dict:
    return store.get_summary(session_id)


def delete_class_dataset(session_id: str, class_name: str) -> dict:
    safe_name = sanitize_class_name(class_name)
    store.delete_class(session_id, safe_name)
    return {"class_name": safe_name, "deleted": True, "message": "Class deleted."}
