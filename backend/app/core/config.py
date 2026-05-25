from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
SESSIONS_DIR = BASE_DIR / "sessions"
SESSION_TTL_MINUTES = 60

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
IMAGE_SIZE = 224
MIN_CLASSES_REQUIRED = 2
MIN_IMAGES_PER_CLASS = 2
TEST_SIZE = 0.2
RANDOM_STATE = 42
