"""Person detection: returns (x, y, w, h) per person."""

import numpy as np
from ultralytics import YOLO


class PersonDetector:
    def __init__(self, confidence: float = 0.6, min_box_area: int = 2000, person_class_id: int = 0):
        self.confidence = confidence
        self.min_box_area = min_box_area
        self.person_class_id = person_class_id
        self.model = YOLO("yolov8m.pt")

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Returns (N, 5) [x1, y1, x2, y2, conf]. Convert to (x,y,w,h) as x1,y1,x2-x1,y2-y1."""
        results = self.model(
            frame,
            conf=self.confidence,
            classes=[self.person_class_id],
            verbose=False,
        )
        out = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()[:, None]
            out.append(np.hstack([xyxy, conf]))
        if not out:
            return np.empty((0, 5), dtype=np.float32)
        dets = np.concatenate(out, axis=0).astype(np.float32)
        if self.min_box_area > 0:
            w = dets[:, 2] - dets[:, 0]
            h = dets[:, 3] - dets[:, 1]
            keep = (w * h) >= self.min_box_area
            dets = dets[keep]
        return dets
