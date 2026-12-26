"""Ultralytics YOLO nano detector wrapper with supported road-user class filtering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from config import COCO_ROAD_USER_CLASSES, MODEL_CANDIDATES, MODELS_DIR


@dataclass
class ModelInfo:
    """Metadata describing the loaded detection model."""

    model_name: str
    model_path: str
    ultralytics_version: str
    device: str
    supported_class_ids: List[int]
    supported_class_names: Dict[int, str]
    fallback_used: bool
    note: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_name": self.model_name,
            "model_path": self.model_path,
            "ultralytics_version": self.ultralytics_version,
            "device": self.device,
            "supported_class_ids": self.supported_class_ids,
            "supported_class_names": {str(k): v for k, v in self.supported_class_names.items()},
            "fallback_used": self.fallback_used,
            "note": self.note,
        }


class RoadUserDetector:
    """Loads a lightweight pretrained Ultralytics YOLO nano checkpoint.

    Prefers ``yolo26n.pt`` when supported by the installed Ultralytics version,
    falling back transparently to ``yolo11n.pt`` or ``yolov8n.pt``.
    """

    def __init__(
        self,
        model_candidates: Optional[List[str]] = None,
        models_dir: Path = MODELS_DIR,
        device: Optional[str] = None,
    ) -> None:
        self.model_candidates = list(model_candidates or MODEL_CANDIDATES)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._requested_device = device
        self.model = None
        self.info: Optional[ModelInfo] = None

    def _detect_device(self) -> str:
        if self._requested_device:
            return self._requested_device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def load(self) -> ModelInfo:
        """Load the first compatible YOLO nano checkpoint and verify supported classes."""
        try:
            import ultralytics
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is not installed in the active environment. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        ultralytics_version = str(getattr(ultralytics, "__version__", "unknown"))
        device = self._detect_device()
        errors: List[str] = []

        for idx, candidate in enumerate(self.model_candidates):
            local_path = self.models_dir / candidate
            target = str(local_path)
            try:
                model = YOLO(target)
                resolved_path = str(local_path) if local_path.exists() else candidate

                raw_names: Dict[int, str] = {int(k): str(v).lower() for k, v in getattr(model, "names", {}).items()}
                indian_and_fallback_names = {
                    "person", "bicycle", "cycle", "motorcycle", "bike", "car", "vehicle",
                    "bus", "truck", "lorry", "auto_rickshaw", "autorickshaw", "auto",
                    "tempo", "pedestrian",
                }
                supported = {
                    cid: cname
                    for cid, cname in raw_names.items()
                    if (cid in COCO_ROAD_USER_CLASSES and cname == COCO_ROAD_USER_CLASSES[cid])
                    or cname in indian_and_fallback_names
                }
                if not supported:
                    # Fallback to matching by class name if ordering differs
                    valid_names = set(COCO_ROAD_USER_CLASSES.values()) | {
                        "cycle", "bike", "vehicle", "lorry", "auto_rickshaw",
                        "autorickshaw", "auto", "tempo", "pedestrian",
                    }
                    supported = {cid: cname for cid, cname in raw_names.items() if cname in valid_names}

                fallback_used = idx > 0
                note = (
                    f"Preferred model '{self.model_candidates[0]}' could not be loaded; "
                    f"using compatible alternative '{candidate}'."
                    if fallback_used
                    else f"Loaded preferred checkpoint '{candidate}'."
                )
                self.model = model
                self.info = ModelInfo(
                    model_name=candidate,
                    model_path=resolved_path,
                    ultralytics_version=ultralytics_version,
                    device=device,
                    supported_class_ids=sorted(supported.keys()),
                    supported_class_names=supported,
                    fallback_used=fallback_used,
                    note=note,
                )
                return self.info
            except Exception as exc:
                errors.append(f"{candidate}: {exc}")

        joined = " | ".join(errors) if errors else "No candidate checkpoints configured."
        raise RuntimeError(
            "Could not load or download any supported YOLO nano model checkpoint. "
            f"Details: {joined}. "
            "If running offline, place a compatible pretrained weight file (e.g. "
            f"yolo26n.pt, yolo11n.pt, or yolov8n.pt) inside '{self.models_dir}'."
        )

    def ensure_loaded(self) -> ModelInfo:
        if self.model is None or self.info is None:
            return self.load()
        return self.info

    def get_class_name(self, class_id: int) -> Optional[str]:
        if self.info is None:
            return COCO_ROAD_USER_CLASSES.get(int(class_id))
        return self.info.supported_class_names.get(int(class_id))
