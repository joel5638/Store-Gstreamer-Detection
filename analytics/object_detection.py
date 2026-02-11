"""General object-detection analytics task (multi-class YOLO)."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from analytics.base import BaseAnalytics

# COCO class names (first 80)
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

PALETTE = [
    (30, 144, 255), (0, 200, 0), (255, 105, 180), (255, 165, 0),
    (147, 112, 219), (0, 206, 209), (255, 69, 0), (124, 252, 0),
    (255, 215, 0), (70, 130, 180),
]


class ObjectDetectionTask(BaseAnalytics):
    """Detect multiple COCO object classes per frame."""

    name = "object_detection"

    def __init__(self, model_path: str = "yolov8m.pt",
                 classes: list[int] | None = None,
                 confidence_threshold: float = 0.50):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.classes = classes          # None = all classes
        self.conf = confidence_threshold
        self._total_detections = 0

    def process_frame(self, frame, frame_index, timestamp, camera_id) -> dict[str, Any]:
        results = self.model(frame, verbose=False, conf=self.conf, classes=self.classes)
        objects: list[dict] = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = COCO_NAMES[cls_id] if cls_id < len(COCO_NAMES) else f"class_{cls_id}"
                objects.append({
                    "class_id": cls_id, "label": label,
                    "box": (int(x1), int(y1), int(x2), int(y2)),
                    "confidence": conf,
                })
        self._total_detections += len(objects)
        return {"objects": objects}

    def draw_overlay(self, display, result):
        for obj in result.get("objects", []):
            x1, y1, x2, y2 = obj["box"]
            cls_id = obj["class_id"]
            color = PALETTE[cls_id % len(PALETTE)]
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

            label = f'{obj["label"]} {obj["confidence"]:.2f}'
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(display, (x1, y2), (x1 + tw + 4, y2 + th + 8), color, -1)
            cv2.putText(display, label, (x1 + 2, y2 + th + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    def summary(self) -> str:
        return f"object_detection: {self._total_detections} total detections"
