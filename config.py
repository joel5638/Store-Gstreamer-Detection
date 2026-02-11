"""
Config loader for store person re-ID pipeline.

Loads from config.yaml by default.  CLI flags can override individual values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


# ---------------------------------------------------------------------------
#  Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CameraConfig:
    """One camera source (webcam / RTSP / video file / USB / ONVIF / GigE)."""
    id: str = "camera0"
    name: str = "Default Camera"
    type: str = "webcam"        # webcam | rtsp | video | usb | onvif | gige
    device: int = 0             # webcam / USB device index
    url: str = ""               # RTSP / ONVIF stream URL
    path: str = ""              # video file path
    device_id: str = ""         # GigE Vision camera id
    width: int = 640
    height: int = 480
    fps: int = 30
    enabled: bool = True
    tasks: list[str] = field(default_factory=list)  # empty = all enabled tasks


@dataclass
class DetectionConfig:
    model: str = "yolov8m.pt"
    confidence_threshold: float = 0.65
    person_class_id: int = 0
    min_box_area: int = 3000


@dataclass
class ReIDConfig:
    feature_dim: int = 2048
    crop_height: int = 256
    crop_width: int = 128
    top_k: int = 5
    similarity_threshold: float = 0.55
    gallery_max_age_frames: int = 9000
    gallery_max_features: int = 30
    ema_alpha: float = 0.3


@dataclass
class ProfileConfig:
    output_dir: str = "profiles"
    save_crops: bool = True
    max_body_images_per_person: int = 50


# --- Analytics task configs ------------------------------------------------

@dataclass
class PersonReIDTaskConfig:
    enabled: bool = True


@dataclass
class ObjectDetectionTaskConfig:
    enabled: bool = False
    model: str = "yolov8m.pt"
    classes: list[int] = field(default_factory=list)
    confidence_threshold: float = 0.50


@dataclass
class DwellDetectionTaskConfig:
    enabled: bool = False
    model: str = "yolov8m.pt"
    confidence_threshold: float = 0.50
    dwell_threshold_seconds: float = 30.0
    max_disappeared_frames: int = 90


@dataclass
class AnalyticsConfig:
    person_reid: PersonReIDTaskConfig = field(default_factory=PersonReIDTaskConfig)
    object_detection: ObjectDetectionTaskConfig = field(default_factory=ObjectDetectionTaskConfig)
    dwell_detection: DwellDetectionTaskConfig = field(default_factory=DwellDetectionTaskConfig)


# --- Top-level pipeline config ---------------------------------------------

@dataclass
class PipelineConfig:
    backend: str = "gst"
    display: bool = True
    redis_url: str = ""
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    reid: ReIDConfig = field(default_factory=ReIDConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    cameras: list[CameraConfig] = field(default_factory=list)


# ---------------------------------------------------------------------------
#  YAML loader
# ---------------------------------------------------------------------------

def _merge(dc_class, yaml_dict: dict):
    """Create a dataclass instance from a dict, ignoring unknown keys."""
    if yaml_dict is None:
        return dc_class()
    known = {f.name for f in dc_class.__dataclass_fields__.values()}
    return dc_class(**{k: v for k, v in yaml_dict.items() if k in known})


def load_config(path: str = "config.yaml") -> PipelineConfig:
    """Load pipeline config from a YAML file."""
    p = Path(path)
    if not p.exists():
        print(f"[config] {path} not found — using defaults", flush=True)
        return PipelineConfig(cameras=[CameraConfig()])

    with open(p) as f:
        raw = yaml.safe_load(f) or {}

    pipeline_raw = raw.get("pipeline", {})
    detection = _merge(DetectionConfig, raw.get("detection"))
    reid = _merge(ReIDConfig, raw.get("reid"))
    profile = _merge(ProfileConfig, raw.get("profile"))

    # --- analytics tasks ---
    analytics_raw = raw.get("analytics", {})
    person_reid_task = _merge(PersonReIDTaskConfig, analytics_raw.get("person_reid"))
    objdet_task = _merge(ObjectDetectionTaskConfig, analytics_raw.get("object_detection"))
    dwell_task = _merge(DwellDetectionTaskConfig, analytics_raw.get("dwell_detection"))
    analytics = AnalyticsConfig(
        person_reid=person_reid_task,
        object_detection=objdet_task,
        dwell_detection=dwell_task,
    )

    # --- cameras ---
    cameras = []
    for cam in raw.get("cameras", []):
        c = _merge(CameraConfig, cam)
        if c.enabled:
            cameras.append(c)

    if not cameras:
        cameras = [CameraConfig()]

    return PipelineConfig(
        backend=pipeline_raw.get("backend", "gst"),
        display=pipeline_raw.get("display", True),
        redis_url=pipeline_raw.get("redis_url", ""),
        detection=detection,
        reid=reid,
        profile=profile,
        analytics=analytics,
        cameras=cameras,
    )
