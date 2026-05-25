import io
from functools import lru_cache
from typing import Dict

import joblib
import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torchvision import models, transforms

import app.store as store
from app.core.config import IMAGE_SIZE, MIN_CLASSES_REQUIRED, MIN_IMAGES_PER_CLASS, RANDOM_STATE, TEST_SIZE
from app.utils.session_utils import get_session_model_path


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# FIX: Cache the feature extractor so it is only loaded once, not on every predict call.
# Also FIX: replace only the final Linear layer (not the whole classifier) so the
# AdaptiveAvgPool2d still runs and features are properly pooled to shape (576,).
@lru_cache(maxsize=1)
def load_feature_extractor(device_str: str):
    device = torch.device(device_str)
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    # Replace only the last Linear so pooling + Hardswish still execute,
    # giving a proper 576-d feature vector instead of a raw spatial tensor.
    model.classifier[-1] = torch.nn.Identity()
    model.eval()
    model.to(device)
    return model


def extract_features(raw_bytes: bytes, extractor, transform, device) -> np.ndarray:
    image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = extractor(tensor)
    return features.cpu().numpy().flatten()


def train_model(session_id: str) -> Dict:
    summary = store.get_summary(session_id)
    class_counts = summary["classes"]

    if len(class_counts) < MIN_CLASSES_REQUIRED:
        raise HTTPException(status_code=400, detail=f"Need at least {MIN_CLASSES_REQUIRED} classes.")

    for cls, count in class_counts.items():
        if count < MIN_IMAGES_PER_CLASS:
            raise HTTPException(
                status_code=400,
                detail=f"Class '{cls}' needs at least {MIN_IMAGES_PER_CLASS} images (has {count}).",
            )

    device = get_device()
    transform = get_transform()
    # FIX: pass device as string so lru_cache can hash it
    extractor = load_feature_extractor(str(device))

    features, labels = [], []
    failed_images = 0
    for cls_name, images in store.get_session(session_id).items():
        for raw in images:
            try:
                feat = extract_features(raw, extractor, transform, device)
                features.append(feat)
                labels.append(cls_name)
            except Exception as img_err:
                failed_images += 1  # count but continue

    if len(features) == 0:
        raise HTTPException(
            status_code=400,
            detail=f"No valid images could be processed for training. "
                   f"({failed_images} image(s) failed to load). "
                   f"Please re-upload your samples.",
        )
    if len(set(labels)) < MIN_CLASSES_REQUIRED:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least {MIN_CLASSES_REQUIRED} classes with valid images "
                   f"(only {len(set(labels))} found after processing).",
        )

    X = np.array(features)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    # FIX: When dataset is too small for a meaningful train/test split
    # (fewer than 10 samples total), train on all data and report training accuracy.
    # This prevents sklearn ValueError with stratified split on tiny datasets.
    USE_SPLIT = len(features) >= 10

    clf = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)

    if USE_SPLIT:
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
            )
        except ValueError:
            # Stratify failed (too few samples per class for split)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
            )
        clf.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, clf.predict(X_test))
    else:
        # Too few samples: train on everything, report train-set accuracy
        clf.fit(X, y)
        accuracy = accuracy_score(y, clf.predict(X))

    model_package = {
        "classifier": clf,
        "label_encoder": label_encoder,
        "class_names": list(label_encoder.classes_),
        "class_distribution": class_counts,
        "image_size": IMAGE_SIZE,
        "feature_extractor": "mobilenet_v3_small",
        "accuracy": float(accuracy),
        "total_images": len(labels),
    }

    model_path = get_session_model_path(session_id)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_package, model_path)

    return {
        "accuracy": round(float(accuracy), 4),
        "accuracy_percentage": round(float(accuracy) * 100, 2),
        "classes": list(label_encoder.classes_),
        "class_distribution": class_counts,
        "total_images": len(labels),
    }


def predict_image(session_id: str, image_file) -> Dict:
    model_path = get_session_model_path(session_id)
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="Model not trained yet.")

    try:
        pkg = joblib.load(model_path)
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to load model. Please retrain.")

    device = get_device()
    transform = get_transform()
    # FIX: reuse cached extractor
    extractor = load_feature_extractor(str(device))

    try:
        image = Image.open(image_file.file).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = extractor(tensor).cpu().numpy().flatten().reshape(1, -1)

    clf = pkg["classifier"]
    label_encoder = pkg["label_encoder"]
    class_names = pkg["class_names"]

    pred_idx = clf.predict(feat)[0]
    predicted_class = label_encoder.inverse_transform([pred_idx])[0]
    probs = clf.predict_proba(feat)[0]
    prob_dict = {cn: round(float(p) * 100, 2) for cn, p in zip(class_names, probs)}

    return {
        "predicted_class": predicted_class,
        "confidence": prob_dict[predicted_class],
        "probabilities": prob_dict,
        "model_accuracy": round(float(pkg.get("accuracy", 0)) * 100, 2),
        "feature_extractor": pkg.get("feature_extractor", "mobilenet_v3_small"),
        "image_size": pkg.get("image_size", IMAGE_SIZE),
    }
