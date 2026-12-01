import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]

def model_path(key: str, default: str) -> Path:
    value = Path(os.getenv(key, default))
    return value if value.is_absolute() else (ROOT / value).resolve()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{ROOT / 'road_safety.db'}"
)

CORS_ORIGINS = [
    x.strip()
    for x in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    if x.strip()
]

DYNAMIC_MODEL_PATH = model_path(
    "DYNAMIC_MODEL_PATH",
    "../teammate-models/best_dynamic_model_FIXED.pt"
)

STATIC_MODEL_PATH = model_path(
    "STATIC_MODEL_PATH",
    "../teammate-models/best_static_model_FIXED.pt"
)

LANE_MODEL_PATH = model_path(
    "LANE_MODEL_PATH",
    "../teammate-models/lane_best_FIXED.pt"
)

POTHOLE_MODEL_PATH = model_path(
    "POTHOLE_MODEL_PATH",
    "../teammate-models/pothole_best.pt"
)

# Backward-compatible setting
OBSTACLE_MODEL_PATH = STATIC_MODEL_PATH

ENABLE_DEMO_DETECTIONS = (
    os.getenv("ENABLE_DEMO_DETECTIONS", "false").lower() == "true"
)

VIDEO_FRAME_STRIDE = max(1, int(os.getenv("VIDEO_FRAME_STRIDE", "15")))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))

UPLOAD_DIR = ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
