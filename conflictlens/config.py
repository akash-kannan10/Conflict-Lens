"""Central configuration and scientific constants for ConflictLens."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set, Tuple

# ---------------------------------------------------------------------------
# Project identity
# ---------------------------------------------------------------------------
APP_NAME = "ConflictLens"
APP_TITLE = (
    "AI-Assisted Near-Miss Detection and Road Safety Intelligence Platform "
    "for Indian Mixed-Traffic Intersections"
)
APP_VERSION = "1.0.0"
HACKATHON_NAME = "Road Safety Hackathon 2027, IIT Madras"
HACKATHON_THEME = "Protecting Two-Wheeler Riders and Pedestrians"

# ---------------------------------------------------------------------------
# Paths (all local-first, relative to project root)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
MODELS_DIR: Path = BASE_DIR / "models"
CLIPS_DIR: Path = OUTPUTS_DIR / "clips"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"
VIDEOS_DIR: Path = OUTPUTS_DIR / "videos"
HEATMAPS_DIR: Path = OUTPUTS_DIR / "heatmaps"
TEMP_DIR: Path = DATA_DIR / "temp"
DB_PATH: Path = DATA_DIR / "conflictlens.db"

for _d in (DATA_DIR, OUTPUTS_DIR, MODELS_DIR, CLIPS_DIR, REPORTS_DIR, VIDEOS_DIR, HEATMAPS_DIR, TEMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Video and model configuration
# ---------------------------------------------------------------------------
SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")
SUPPORTED_VIDEO_TYPES: List[str] = ["mp4", "avi", "mov", "mkv"]

# Preferred lightweight pretrained Ultralytics YOLO nano checkpoints.
# The loader selects the first checkpoint compatible with the installed version.
MODEL_CANDIDATES: List[str] = ["yolo26n.pt", "yolo11n.pt", "yolov8n.pt"]
DEFAULT_TRACKER_CONFIG = "bytetrack.yaml"

# Processing defaults (CPU-friendly)
DEFAULT_CONFIDENCE: float = 0.30
DEFAULT_IMGSZ: int = 640
IMGSZ_OPTIONS: List[int] = [320, 480, 640, 800, 960]
DEFAULT_FRAME_SKIP: int = 2
DEFAULT_MAX_DURATION_SEC: int = 120
DEFAULT_PET_THRESHOLD_SEC: float = 3.0
DEFAULT_ZONE_GAP_GRACE_SEC: float = 0.6
DEFAULT_CLIP_PADDING_SEC: float = 2.0
LOW_CONFIDENCE_EVENT_THRESHOLD: float = 0.45
MIN_TRACK_POINTS_FOR_RELIABILITY: int = 3

# ---------------------------------------------------------------------------
# Supported COCO road-user and animal classes
# (Only classes genuinely present in standard COCO-pretrained YOLO weights)
# ---------------------------------------------------------------------------
COCO_ROAD_USER_CLASSES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
}

CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "person": "Pedestrian",
    "bicycle": "Bicycle",
    "cycle": "Cycle",
    "motorcycle": "Motorcycle",
    "bike": "Bike / Motorcycle",
    "car": "Car",
    "bus": "Bus",
    "truck": "Truck",
    "vehicle": "Vehicle",
    "auto_rickshaw": "Auto-Rickshaw",
    "tempo": "Tempo",
    "lorry": "Lorry",
}

PEDESTRIAN_CLASSES: Set[str] = {"person"}
TWO_WHEELER_CLASSES: Set[str] = {"motorcycle", "bicycle", "bike", "cycle"}
MOTORCYCLE_CLASSES: Set[str] = {"motorcycle", "bike"}
BICYCLE_CLASSES: Set[str] = {"bicycle", "cycle"}
VEHICLE_CLASSES: Set[str] = {
    "car", "bus", "truck", "lorry", "motorcycle", "bicycle", "bike", "cycle", "vehicle",
    "auto_rickshaw", "tempo",
}
MOTOR_VEHICLE_CLASSES: Set[str] = {
    "car", "bus", "truck", "lorry", "motorcycle", "bike", "vehicle",
    "auto_rickshaw", "tempo",
}
HEAVY_VEHICLE_CLASSES: Set[str] = {"bus", "truck", "lorry", "tempo"}
ANIMAL_CLASSES: Set[str] = {
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
}

# BGR colors for OpenCV drawing (aligned with dark-navy dashboard palette)
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "person": (94, 94, 245),       # coral-red
    "bicycle": (110, 210, 90),     # green
    "motorcycle": (48, 178, 255),  # amber-orange
    "car": (245, 165, 66),         # restrained blue
    "bus": (220, 120, 200),        # muted purple
    "truck": (190, 145, 70),       # steel blue
    "lorry": (190, 145, 70),
    "vehicle": (220, 190, 100),
    "auto_rickshaw": (60, 200, 210),
    "tempo": (80, 170, 220),
}
DEFAULT_ANIMAL_COLOR_BGR: Tuple[int, int, int] = (80, 200, 210)

# Hex colors for Plotly / UI
THEME_COLORS: Dict[str, str] = {
    "bg_dark": "#0A1120",
    "bg_panel": "#111B30",
    "bg_card": "#16233D",
    "border": "#263859",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "accent_blue": "#3B82F6",
    "accent_cyan": "#38BDF8",
    "status_red": "#EF4444",
    "status_amber": "#F59E0B",
    "status_green": "#22C55E",
}

# ---------------------------------------------------------------------------
# Standard scientific honesty labels
# ---------------------------------------------------------------------------
CANDIDATE_LABEL = "Potential Conflict Candidates – Human Verification Required"
AUDIT_LABEL = "Suggested Safety Audit Checks – Engineering Review Required"
REVIEW_STATUSES: Tuple[str, ...] = ("Needs Review", "Confirmed", "Rejected")

CALIBRATION_LIMITATION = (
    "This system estimates approximate zone-based Post-Encroachment Time (PET) "
    "from video timestamps and a user-defined image-space conflict zone. "
    "It does not perform 3D/ground-plane camera calibration, physical speed "
    "estimation (km/h), or crash-probability prediction."
)
THRESHOLD_DISCLAIMER = (
    "There is no universally accepted near-miss PET threshold. The configured "
    "value is a screening parameter for prioritizing human review, not a "
    "validated crash-risk boundary."
)
EXPOSURE_DISCLAIMER = (
    "Candidate conflict rate per 1,000 detected zone passages is an "
    "exposure-aware screening metric, not an established crash probability. "
    "It depends on camera angle, detection recall, occlusion, and zone geometry."
)
COMPARISON_DISCLAIMER = (
    "Before-and-after comparisons are strictly observational. Differences in "
    "traffic volume, weather, lighting, time of day, camera placement, or "
    "conflict-zone geometry can confound results. These comparisons do not "
    "independently prove that an intervention caused a change in safety."
)
STATIONARY_CAMERA_NOTICE = (
    "ConflictLens is designed strictly for stationary cameras (fixed CCTV, "
    "mounted roadside cameras, or tripod-mounted smartphones). Handheld or "
    "moving footage invalidates image-space conflict zones and trajectory analysis."
)
INDIAN_TRAFFIC_CLASS_NOTE = (
    "Pretrained COCO YOLO models natively detect person, bicycle, motorcycle, "
    "car, bus, truck, and standard animal classes. India-specific vehicle types "
    "such as auto-rickshaws, e-rickshaws, tractors, and handcarts are not "
    "dedicated COCO classes and may be missed or grouped under other classes."
)

# ---------------------------------------------------------------------------
# UI navigation pages
# ---------------------------------------------------------------------------
NAV_PAGES: List[str] = [
    "Overview",
    "Analyze Video",
    "Conflict Investigation",
    "Heatmaps",
    "Recommendations",
    "Before-and-After Comparison",
    "Reports",
    "About and Limitations",
]
