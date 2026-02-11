"""Dwell-time detection analytics task.

Tracks how long each detected person stays within a zone (or the full
frame) and emits an alert when the dwell time exceeds a configurable
threshold.  Works with *any* upstream person detector (re-uses YOLO).
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from analytics.base import BaseAnalytics


class _TrackedEntity:
    """Internal state for one tracked centroid."""
    __slots__ = ("person_id", "cx", "cy", "first_seen", "last_seen", "alerted")

    def __init__(self, person_id: str, cx: float, cy: float, ts: float):
        self.person_id = person_id
        self.cx = cx
        self.cy = cy
        self.first_seen = ts
        self.last_seen = ts
        self.alerted = False

    @property
    def dwell_seconds(self) -> float:
        return self.last_seen - self.first_seen


class DwellDetectionTask(BaseAnalytics):
    """Flag persons who remain in-frame (or in a zone) beyond a time threshold."""

    name = "dwell_detection"

    def __init__(
        self,
        model_path: str = "yolov8m.pt",
        confidence_threshold: float = 0.50,
        dwell_threshold_seconds: float = 30.0,
        max_disappeared_frames: int = 90,
    ):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf = confidence_threshold
        self.dwell_threshold = dwell_threshold_seconds
        self.max_disappeared = max_disappeared_frames

        # simple centroid tracker state
        self._next_id = 0
        self._tracked: dict[int, _TrackedEntity] = {}
        self._disappeared: dict[int, int] = {}
        self._total_alerts = 0

    # -- lightweight centroid tracker ------------------------------------------

    def _register(self, cx: float, cy: float, ts: float) -> int:
        oid = self._next_id
        self._next_id += 1
        self._tracked[oid] = _TrackedEntity(f"dwell_{oid}", cx, cy, ts)
        self._disappeared[oid] = 0
        return oid

    def _update_centroids(self, centroids: list[tuple[float, float]], ts: float) -> list[int]:
        """Match new centroids to existing tracked objects by nearest distance."""
        if len(self._tracked) == 0:
            return [self._register(cx, cy, ts) for cx, cy in centroids]

        ids = list(self._tracked.keys())
        existing = np.array([(self._tracked[i].cx, self._tracked[i].cy) for i in ids])
        if len(centroids) == 0:
            for oid in ids:
                self._disappeared[oid] += 1
                if self._disappeared[oid] > self.max_disappeared:
                    del self._tracked[oid]
                    del self._disappeared[oid]
            return []

        new_pts = np.array(centroids)
        dist = np.linalg.norm(existing[:, None, :] - new_pts[None, :, :], axis=2)

        used_rows, used_cols = set(), set()
        assignments: list[int] = [- 1] * len(centroids)

        # greedy nearest
        flat = dist.flatten()
        order = flat.argsort()
        for idx in order:
            r, c = divmod(int(idx), len(centroids))
            if r in used_rows or c in used_cols:
                continue
            oid = ids[r]
            self._tracked[oid].cx = centroids[c][0]
            self._tracked[oid].cy = centroids[c][1]
            self._tracked[oid].last_seen = ts
            self._disappeared[oid] = 0
            assignments[c] = oid
            used_rows.add(r)
            used_cols.add(c)

        # mark disappeared
        for r, oid in enumerate(ids):
            if r not in used_rows:
                self._disappeared[oid] += 1
                if self._disappeared[oid] > self.max_disappeared:
                    del self._tracked[oid]
                    del self._disappeared[oid]

        # register new
        for c in range(len(centroids)):
            if c not in used_cols:
                assignments[c] = self._register(centroids[c][0], centroids[c][1], ts)

        return assignments

    # -- BaseAnalytics ---------------------------------------------------------

    def process_frame(self, frame, frame_index, timestamp, camera_id) -> dict[str, Any]:
        results = self.model(frame, verbose=False, conf=self.conf, classes=[0])
        centroids: list[tuple[float, float]] = []
        boxes: list[tuple[int, int, int, int]] = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                centroids.append((cx, cy))
                boxes.append((int(x1), int(y1), int(x2), int(y2)))

        oids = self._update_centroids(centroids, timestamp)

        dwellers: list[dict] = []
        for i, oid in enumerate(oids):
            if oid < 0:
                continue
            ent = self._tracked.get(oid)
            if ent is None:
                continue
            dwell_s = ent.dwell_seconds
            alerted = dwell_s >= self.dwell_threshold
            if alerted and not ent.alerted:
                ent.alerted = True
                self._total_alerts += 1
                print(f"[dwell] ALERT: {ent.person_id} dwelling {dwell_s:.1f}s "
                      f"at ({ent.cx:.0f},{ent.cy:.0f}) cam={camera_id}", flush=True)
            dwellers.append({
                "track_id": oid, "person_id": ent.person_id,
                "box": boxes[i], "dwell_seconds": dwell_s, "alerted": alerted,
            })

        return {"dwellers": dwellers}

    def draw_overlay(self, display, result):
        for d in result.get("dwellers", []):
            x1, y1, x2, y2 = d["box"]
            dwell_s = d["dwell_seconds"]
            alerted = d["alerted"]

            color = (0, 0, 255) if alerted else (0, 200, 200)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

            label = f'dwell {dwell_s:.1f}s'
            if alerted:
                label = "ALERT " + label

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(display, (x1, y2), (x1 + tw + 4, y2 + th + 8), color, -1)
            cv2.putText(display, label, (x1 + 2, y2 + th + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    def summary(self) -> str:
        return f"dwell_detection: {self._total_alerts} alerts"
