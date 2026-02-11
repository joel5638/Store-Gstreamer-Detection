"""Config for store person re-ID pipeline (GStreamer / DeepStream)."""

from dataclasses import dataclass, field


@dataclass
class SourceConfig:
    stream_url: str = ""
    video_path: str = ""
    camera_id: int = 0
    width: int = 1920
    height: int = 1080
    fps: str = "30/1"


@dataclass
class DetectionConfig:
    confidence_threshold: float = 0.6
    person_class_id: int = 0
    min_box_area: int = 2000


@dataclass
class ReIDConfig:
    feature_dim: int = 2048
    crop_height: int = 256
    crop_width: int = 128
    top_k: int = 5
    similarity_threshold: float = 0.35
    gallery_max_age_frames: int = 300


@dataclass
class ProfileConfig:
    output_dir: str = "profiles"
    save_crops: bool = True
    max_body_images_per_person: int = 50


@dataclass
class PipelineConfig:
    backend: str = "gst"  # "gst" | "deepstream"
    source: SourceConfig = field(default_factory=SourceConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    reid: ReIDConfig = field(default_factory=ReIDConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
