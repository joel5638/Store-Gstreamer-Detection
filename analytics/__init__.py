"""Analytics tasks — each task processes frames from its own GStreamer tee branch."""

from analytics.base import BaseAnalytics
from analytics.person_reid import PersonReIDTask
from analytics.object_detection import ObjectDetectionTask
from analytics.dwell_detection import DwellDetectionTask

TASK_REGISTRY: dict[str, type[BaseAnalytics]] = {
    "person_reid": PersonReIDTask,
    "object_detection": ObjectDetectionTask,
    "dwell_detection": DwellDetectionTask,
}

__all__ = [
    "BaseAnalytics",
    "PersonReIDTask",
    "ObjectDetectionTask",
    "DwellDetectionTask",
    "TASK_REGISTRY",
]
