"""Base class for all analytics tasks that consume a GStreamer tee branch."""

from __future__ import annotations

import abc
from typing import Any

import numpy as np


class BaseAnalytics(abc.ABC):
    """
    Each analytics task receives BGR frames from its own appsink (one branch
    of the GStreamer tee).  Subclasses implement ``process_frame`` with their
    specific CV logic.

    Lifecycle:
        1. __init__  — load models, allocate state
        2. process_frame  — called per frame (in the task's own thread)
        3. draw_overlay   — draw results onto the shared display frame
        4. summary        — called once at shutdown for final report
    """

    name: str = "base"

    @abc.abstractmethod
    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp: float,
        camera_id: str,
    ) -> dict[str, Any]:
        """Run CV on *frame* and return a result dict."""
        ...

    def draw_overlay(self, display: np.ndarray, result: dict[str, Any]) -> None:
        """Optional: draw bounding boxes / labels onto *display*."""
        pass

    def summary(self) -> str:
        """Optional: one-line summary printed at shutdown."""
        return ""
