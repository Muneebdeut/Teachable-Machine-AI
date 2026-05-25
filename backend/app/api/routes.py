import base64
from typing import Annotated, List

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

import app.store as store
from app.ml_engine import predict_image, train_model
from app.utils.file_utils import delete_class_dataset, get_dataset_summary, save_uploaded_images
from app.utils.session_utils import cleanup_old_sessions, delete_session_data, get_session_model_path

router = APIRouter()


@router.get("/health")
def health_check():
    return {"status": "healthy", "service": "Teachable Machine Backend"}


@router.post("/upload-sample")
async def upload_sample(
    session_id: Annotated[str, Form(...)],
    class_name: Annotated[str, Form(...)],
    files: Annotated[List[UploadFile], File(...)],
):
    result = await save_uploaded_images(session_id, class_name, files)
    return {"message": "Uploaded successfully.", "data": result}


@router.get("/dataset-summary")
def dataset_summary(session_id: str):
    return {"message": "OK", "data": get_dataset_summary(session_id)}


@router.get("/thumbnails")
def get_thumbnails(session_id: str, class_name: str):
    thumbs = store.get_thumbnails(session_id, class_name)
    items = [{"index": idx, "thumbnail": base64.b64encode(b).decode()} for idx, b in thumbs]
    return {"data": items}


# FIX: Changed DELETE with Form body → POST with Form body for reliable client support
@router.post("/delete-sample")
def delete_sample(
    session_id: Annotated[str, Form(...)],
    class_name: Annotated[str, Form(...)],
    index: Annotated[int, Form(...)],
):
    ok = store.delete_sample(session_id, class_name, index)
    if not ok:
        raise HTTPException(status_code=404, detail="Sample not found.")
    return {"message": "Sample deleted.", "data": {"index": index}}


# FIX: Changed DELETE with Form body → POST with Form body
@router.post("/delete-class")
def delete_class(
    session_id: Annotated[str, Form(...)],
    class_name: Annotated[str, Form(...)],
):
    result = delete_class_dataset(session_id, class_name)
    return {"message": result["message"], "data": result}


@router.post("/train")
def train(session_id: Annotated[str, Form(...)]):
    result = train_model(session_id)
    return {"message": "Training complete.", "data": result}


@router.post("/predict")
def predict(
    session_id: Annotated[str, Form(...)],
    file: Annotated[UploadFile, File(...)],
):
    result = predict_image(session_id, file)
    return {"message": "Prediction complete.", "data": result}


# FIX: Changed DELETE with Form body → POST with Form body
@router.post("/reset-session")
def reset_session(session_id: Annotated[str, Form(...)]):
    store.reset_session(session_id)
    delete_session_data(session_id)
    return {"message": "Session reset.", "data": {"session_id": session_id}}


@router.post("/cleanup-old-sessions")
def cleanup_sessions():
    result = cleanup_old_sessions()
    return {"message": "Cleanup done.", "data": result}


@router.get("/export-model")
def export_model(session_id: str):
    model_path = get_session_model_path(session_id)
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="Model not found. Train first.")
    return FileResponse(
        path=model_path,
        filename="teachable_machine_model.pkl",
        media_type="application/octet-stream",
    )
