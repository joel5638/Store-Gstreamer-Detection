"""Person Re-ID analytics task — detects people and maintains stable IDs."""

from __future__ import annotations

import math
import threading
from typing import Any

import cv2
import numpy as np

from analytics.base import BaseAnalytics
from detection.detector import PersonDetector
from reid.features import FeatureExtractor
from reid.gallery import ReIDGallery
from reid.similarity import cosine_similarity_matrix
from reid.topk import retrieve_top_k
from store_profile.visiting_profile import ProfileStore
from metadata.schema import build_metadata
from publish.redis_publisher import RedisPublisher

COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
    (0, 128, 255), (128, 0, 255), (255, 0, 128), (0, 255, 128),
]


class PersonReIDTask(BaseAnalytics):
    name = "person_reid"

    def __init__(
        self,
        detector: PersonDetector,
        feature_extractor: FeatureExtractor,
        gallery: ReIDGallery,
        gallery_lock: threading.Lock,
        profiles: ProfileStore,
        publisher: RedisPublisher,
        person_counter: list[int],
        counter_lock: threading.Lock,
        reid_cfg: Any,
    ):
        self.detector = detector
        self.fe = feature_extractor
        self.gallery = gallery
        self.gallery_lock = gallery_lock
        self.profiles = profiles
        self.publisher = publisher
        self.person_counter = person_counter
        self.counter_lock = counter_lock
        self.cfg = reid_cfg
        self.last_pose: dict[str, tuple[float, float, float]] = {}
        self.id_color_map: dict[str, tuple[int, int, int]] = {}

    def _make_person_id(self) -> str:
        with self.counter_lock:
            pid = f"person_{self.person_counter[0]}"
            self.person_counter[0] += 1
        return pid

    @staticmethod
    def _occlusion_level(box, other_boxes, frame_area) -> float:
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        if area <= 0:
            return 1.0
        overlap = 0.0
        for o in other_boxes:
            ix1, iy1 = max(x1, o[0]), max(y1, o[1])
            ix2, iy2 = min(x2, o[2]), min(y2, o[3])
            if ix2 > ix1 and iy2 > iy1:
                overlap += (ix2 - ix1) * (iy2 - iy1)
        return min(1.0, overlap / area)

    def process_frame(self, frame, frame_index, timestamp, camera_id) -> dict[str, Any]:
        with self.gallery_lock:
            self.gallery.set_frame(frame_index)

        dets = self.detector.detect(frame)
        persons = []

        if len(dets) == 0:
            return {"detections": dets, "persons": persons}

        # crop with padding
        crops = []
        for row in dets:
            x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            bw, bh = x2 - x1, y2 - y1
            pad_x, pad_y = int(bw * 0.1), int(bh * 0.05)
            x1p, y1p = max(0, x1 - pad_x), max(0, y1 - pad_y)
            x2p = min(frame.shape[1], x2 + pad_x)
            y2p = min(frame.shape[0], y2 + pad_y)
            crop = frame[y1p:y2p, x1p:x2p]
            if crop.size == 0:
                crop = np.zeros((self.cfg.crop_height, self.cfg.crop_width, 3), dtype=np.uint8)
            crops.append(crop)

        query_feats = self.fe.extract(crops)

        with self.gallery_lock:
            gallery_ids, gallery_feats = self.gallery.get_all_gallery_features()

        if gallery_feats.size > 0:
            sim = cosine_similarity_matrix(query_feats, gallery_feats)
            topk = retrieve_top_k(sim, self.cfg.top_k, min_similarity=-1.0)
        else:
            topk = [[] for _ in range(len(crops))]

        claimed: set[str] = set()
        frame_area = frame.shape[0] * frame.shape[1]

        for i, top_list in enumerate(topk):
            x1, y1, x2, y2 = int(dets[i][0]), int(dets[i][1]), int(dets[i][2]), int(dets[i][3])
            w, h = x2 - x1, y2 - y1
            cx, cy = x1 + w / 2.0, y1 + h / 2.0
            conf = float(dets[i][4]) if dets[i].shape[0] > 4 else 1.0

            best = None
            for gidx, score in top_list:
                gid = gallery_ids[gidx]
                if gid not in claimed:
                    best = (gidx, gid, score)
                    break

            from_gallery = best is not None and best[2] >= self.cfg.similarity_threshold
            if from_gallery:
                person_id, reid_conf = best[1], float(best[2])
                claimed.add(person_id)
            else:
                person_id, reid_conf = self._make_person_id(), 0.0

            with self.gallery_lock:
                self.gallery.add(person_id, query_feats[i], frame_index)

            self.profiles.update_seen(person_id, timestamp, camera_id, float(x1), float(y1), float(w), float(h))

            velocity = 0.0
            if person_id in self.last_pose:
                t0, cx0, cy0 = self.last_pose[person_id]
                dt = timestamp - t0
                if dt > 0:
                    velocity = math.hypot(cx - cx0, cy - cy0) / dt
            self.last_pose[person_id] = (timestamp, cx, cy)

            other_boxes = [dets[j] for j in range(len(dets)) if j != i]
            occlusion = self._occlusion_level((x1, y1, x2, y2), other_boxes, frame_area)

            meta = build_metadata(
                person_id=person_id, track_id=person_id,
                camera_id=camera_id, timestamp=timestamp,
                x=float(x1), y=float(y1), w=float(w), h=float(h),
                reid_feature_vector=query_feats[i].tolist(),
                confidence_score=conf, velocity=velocity,
                occlusion_level=occlusion, camera_transition_flag=from_gallery,
            )
            self.publisher.publish(meta)

            persons.append({
                "person_id": person_id, "box": (x1, y1, x2, y2),
                "confidence": conf, "reid_conf": reid_conf,
                "from_gallery": from_gallery, "velocity": velocity,
            })

        return {"detections": dets, "persons": persons}

    def draw_overlay(self, display, result):
        for p in result.get("persons", []):
            pid = p["person_id"]
            x1, y1, x2, y2 = p["box"]
            if pid not in self.id_color_map:
                self.id_color_map[pid] = COLORS[len(self.id_color_map) % len(COLORS)]
            color = self.id_color_map[pid]

            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            label = f"{pid}"
            if p["from_gallery"]:
                label += f" re-ID:{p['reid_conf']:.2f}"
            else:
                label += " NEW"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(display, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(display, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    def summary(self) -> str:
        return f"person_reid: {len(self.profiles.all_profiles())} unique persons"
