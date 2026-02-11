"""
Tracking metadata schema aligned with in-store intelligence plan.

Publish this to Redis so cross-telemetry algorithms (asset, people, inventory)
can consume video-based locations and improve accuracy via data fusion.
"""

from dataclasses import dataclass, field
import json
from typing import Any


METADATA_SOURCE = "store-person-reid-v1"


@dataclass
class TrackingMetadata:
    """Per-person, per-frame metadata for Redis / fusion."""

    person_id: str
    track_id: str
    camera_id: str
    timestamp: float
    bounding_box: tuple[float, float, float, float]  # x, y, w, h
    reid_feature_vector: list[float]
    confidence_score: float
    velocity: float
    occlusion_level: float
    camera_transition_flag: bool
    metadata_source: str = METADATA_SOURCE

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "track_id": self.track_id,
            "camera_id": self.camera_id,
            "timestamp": self.timestamp,
            "bounding_box": {"x": self.bounding_box[0], "y": self.bounding_box[1], "w": self.bounding_box[2], "h": self.bounding_box[3]},
            "reid_feature_vector": self.reid_feature_vector,
            "confidence_score": self.confidence_score,
            "velocity": self.velocity,
            "occlusion_level": self.occlusion_level,
            "camera_transition_flag": self.camera_transition_flag,
            "metadata_source": self.metadata_source,
        }


def build_metadata(
    person_id: str,
    track_id: str,
    camera_id: str,
    timestamp: float,
    x: float, y: float, w: float, h: float,
    reid_feature_vector: list[float],
    confidence_score: float,
    velocity: float = 0.0,
    occlusion_level: float = 0.0,
    camera_transition_flag: bool = False,
) -> TrackingMetadata:
    return TrackingMetadata(
        person_id=person_id,
        track_id=track_id,
        camera_id=camera_id,
        timestamp=timestamp,
        bounding_box=(x, y, w, h),
        reid_feature_vector=reid_feature_vector,
        confidence_score=confidence_score,
        velocity=velocity,
        occlusion_level=occlusion_level,
        camera_transition_flag=camera_transition_flag,
        metadata_source=METADATA_SOURCE,
    )


def to_redis_message(meta: TrackingMetadata) -> str:
    """JSON string ready to publish to Redis (e.g. channel or stream)."""
    return json.dumps(meta.to_dict())
