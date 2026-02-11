"""
Run store person re-ID on a single camera using GStreamer (appsink -> Python).

Called once per camera; shared gallery / profiles / counter are passed in so
multiple cameras can re-identify the same person across views.
"""

import math
import sys
import time
import threading

import cv2
import numpy as np

# GStreamer
try:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
except Exception as e:
    print("GStreamer Python bindings (PyGObject, Gst 1.0) required:", e)
    sys.exit(1)

from config import PipelineConfig, CameraConfig
from pipeline.gst_builder import build_gst_pipeline
from detection.detector import PersonDetector
from reid.features import FeatureExtractor
from reid.gallery import ReIDGallery
from reid.similarity import cosine_similarity_matrix
from reid.topk import retrieve_top_k
from store_profile.visiting_profile import ProfileStore
from metadata.schema import build_metadata
from publish.redis_publisher import RedisPublisher


# ---- helpers --------------------------------------------------------------

def sample_to_bgr(sample) -> np.ndarray | None:
    buf = sample.get_buffer()
    caps = sample.get_caps()
    h = caps.get_structure(0).get_value("height")
    w = caps.get_structure(0).get_value("width")
    ok, map_info = buf.map(Gst.MapFlags.READ)
    if not ok:
        return None
    arr = np.ndarray((h, w, 3), dtype=np.uint8, buffer=map_info.data)
    out = arr.copy()
    buf.unmap(map_info)
    return out


def _occlusion_level(box, other_boxes, frame_area) -> float:
    x1, y1, x2, y2 = box
    area = (x2 - x1) * (y2 - y1)
    if area <= 0:
        return 1.0
    overlap = 0.0
    for o in other_boxes:
        ox1, oy1, ox2, oy2 = o[0], o[1], o[2], o[3]
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        if ix2 > ix1 and iy2 > iy1:
            overlap += (ix2 - ix1) * (iy2 - iy1)
    return min(1.0, overlap / area)


# ---- per-camera colours --------------------------------------------------

COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
    (0, 128, 255), (128, 0, 255), (255, 0, 128), (0, 255, 128),
]


# ---- main loop for ONE camera --------------------------------------------

def run_camera(
    config: PipelineConfig,
    cam: CameraConfig,
    detector: PersonDetector,
    feature_extractor: FeatureExtractor,
    gallery: ReIDGallery,
    gallery_lock: threading.Lock,
    profiles: ProfileStore,
    publisher: RedisPublisher,
    person_counter: list[int],
    counter_lock: threading.Lock,
    stop_event: threading.Event,
):
    """Process one camera. Designed to run in its own thread."""

    tag = f"[{cam.id}]"
    pipeline_str = build_gst_pipeline(cam)
    print(f"{tag} GStreamer: {pipeline_str}", flush=True)

    Gst.init(None)
    pipeline = Gst.parse_launch(pipeline_str)
    appsink = pipeline.get_by_name("sink")
    appsink.set_property("emit-signals", True)

    pipeline.set_state(Gst.State.PLAYING)
    win_name = f"Re-ID — {cam.name} ({cam.id})"
    print(f"{tag} Playing — press 'q' in any video window or Ctrl+C to stop", flush=True)

    frame_index = 0
    last_pose: dict[str, tuple[float, float, float]] = {}
    id_color_map: dict[str, tuple[int, int, int]] = {}
    fps_timer = time.time()
    fps_count = 0
    fps_display = 0.0

    def _make_person_id() -> str:
        with counter_lock:
            pid = f"person_{person_counter[0]}"
            person_counter[0] += 1
        return pid

    try:
        while not stop_event.is_set():
            sample = appsink.emit("try-pull-sample", Gst.SECOND)
            if sample is None:
                bus = pipeline.get_bus()
                msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if msg:
                    if msg.type == Gst.MessageType.ERROR:
                        err, _ = msg.parse_error()
                        print(f"{tag} GStreamer ERROR: {err.message}", flush=True)
                    else:
                        print(f"{tag} End of stream", flush=True)
                    break
                continue

            frame = sample_to_bgr(sample)
            if frame is None:
                continue

            idx = frame_index
            frame_index += 1
            ts = time.time()
            camera_id = cam.id

            with gallery_lock:
                gallery.set_frame(idx)

            # FPS
            fps_count += 1
            elapsed = ts - fps_timer
            if elapsed >= 1.0:
                fps_display = fps_count / elapsed
                fps_count = 0
                fps_timer = ts

            display = frame.copy() if config.display else None
            dets = detector.detect(frame)

            if idx % 30 == 0:
                print(f"{tag} Frame {idx}: {len(dets)} person(s)  FPS: {fps_display:.1f}", flush=True)

            if len(dets) > 0:
                # --- crop with padding ---
                crops = []
                for row in dets:
                    x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                    bw, bh = x2 - x1, y2 - y1
                    pad_x, pad_y = int(bw * 0.1), int(bh * 0.05)
                    x1p = max(0, x1 - pad_x)
                    y1p = max(0, y1 - pad_y)
                    x2p = min(frame.shape[1], x2 + pad_x)
                    y2p = min(frame.shape[0], y2 + pad_y)
                    crop = frame[y1p:y2p, x1p:x2p]
                    if crop.size == 0:
                        crop = np.zeros((config.reid.crop_height, config.reid.crop_width, 3), dtype=np.uint8)
                    crops.append(crop)

                query_feats = feature_extractor.extract(crops)

                with gallery_lock:
                    gallery_ids, gallery_feats = gallery.get_all_gallery_features()

                if gallery_feats.size > 0:
                    sim = cosine_similarity_matrix(query_feats, gallery_feats)
                    topk = retrieve_top_k(sim, config.reid.top_k, min_similarity=-1.0)
                else:
                    topk = [[] for _ in range(len(crops))]

                claimed_ids: set[str] = set()
                frame_area = frame.shape[0] * frame.shape[1]

                for i, (crop, top_list) in enumerate(zip(crops, topk)):
                    x1, y1, x2, y2 = int(dets[i][0]), int(dets[i][1]), int(dets[i][2]), int(dets[i][3])
                    w, h = x2 - x1, y2 - y1
                    cx, cy = x1 + w / 2.0, y1 + h / 2.0
                    conf = float(dets[i][4]) if dets[i].shape[0] > 4 else 1.0

                    # best unclaimed gallery match
                    best_match = None
                    for gidx, score in top_list:
                        gid = gallery_ids[gidx]
                        if gid not in claimed_ids:
                            best_match = (gidx, gid, score)
                            break

                    if idx % 30 == 0 and best_match:
                        print(f"{tag}   det[{i}] -> {best_match[1]} score={best_match[2]:.3f}", flush=True)

                    from_gallery = best_match is not None and best_match[2] >= config.reid.similarity_threshold
                    if from_gallery:
                        person_id = best_match[1]
                        reid_conf = float(best_match[2])
                        claimed_ids.add(person_id)
                    else:
                        person_id = _make_person_id()
                        reid_conf = 0.0

                    with gallery_lock:
                        gallery.add(person_id, query_feats[i], idx)

                    profiles.update_seen(person_id, ts, camera_id, float(x1), float(y1), float(w), float(h))

                    # velocity
                    velocity = 0.0
                    if person_id in last_pose:
                        t0, cx0, cy0 = last_pose[person_id]
                        dt = ts - t0
                        if dt > 0:
                            velocity = math.hypot(cx - cx0, cy - cy0) / dt
                    last_pose[person_id] = (ts, cx, cy)

                    other_boxes = [dets[j] for j in range(len(dets)) if j != i]
                    occlusion = _occlusion_level((x1, y1, x2, y2), other_boxes, frame_area)

                    meta = build_metadata(
                        person_id=person_id, track_id=person_id,
                        camera_id=camera_id, timestamp=ts,
                        x=float(x1), y=float(y1), w=float(w), h=float(h),
                        reid_feature_vector=query_feats[i].tolist(),
                        confidence_score=conf, velocity=velocity,
                        occlusion_level=occlusion, camera_transition_flag=from_gallery,
                    )
                    publisher.publish(meta)

                    # --- draw ---
                    if display is not None:
                        if person_id not in id_color_map:
                            id_color_map[person_id] = COLORS[len(id_color_map) % len(COLORS)]
                        color = id_color_map[person_id]
                        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

                        label = f"{person_id}"
                        if from_gallery:
                            label += f" re-ID:{reid_conf:.2f}"
                        else:
                            label += " NEW"

                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                        cv2.rectangle(display, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
                        cv2.putText(display, label, (x1 + 2, y1 - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

            # HUD
            if display is not None:
                hud = f"FPS: {fps_display:.1f} | Persons: {len(dets)} | Total IDs: {len(profiles.all_profiles())}"
                cv2.putText(display, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(display, f"{cam.name}", (10, display.shape[0] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
                cv2.imshow(win_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    stop_event.set()
                    break

    except KeyboardInterrupt:
        stop_event.set()

    pipeline.set_state(Gst.State.NULL)
    if config.display:
        cv2.destroyWindow(win_name)
    print(f"{tag} Stopped", flush=True)
