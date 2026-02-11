"""Run store person re-ID using GStreamer pipeline (appsink -> Python)."""

import sys
import time

import cv2
import numpy as np

# GStreamer
try:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst, GLib
except Exception as e:
    print("GStreamer Python bindings (PyGObject, Gst 1.0) required:", e)
    sys.exit(1)

from config import PipelineConfig
from pipeline.gst_builder import build_gst_pipeline
from detection.detector import PersonDetector
from reid.features import FeatureExtractor
from reid.gallery import ReIDGallery
from reid.similarity import cosine_similarity_matrix
from reid.topk import retrieve_top_k
from profile.visiting_profile import ProfileStore


def sample_to_bgr(sample) -> np.ndarray:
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


def run(config: PipelineConfig):
    src = config.source
    if src.stream_url:
        pipeline_str = build_gst_pipeline(stream_url=src.stream_url)
    elif src.video_path:
        pipeline_str = build_gst_pipeline(video_path=src.video_path)
    else:
        pipeline_str = build_gst_pipeline(camera_id=src.camera_id, width=src.width, height=src.height, fps=src.fps)

    Gst.init(None)
    pipeline = Gst.parse_launch(pipeline_str)
    appsink = pipeline.get_by_name("sink")
    appsink.set_property("emit-signals", True)

    detector = PersonDetector(
        confidence=config.detection.confidence_threshold,
        min_box_area=config.detection.min_box_area,
    )
    fe = FeatureExtractor(
        height=config.reid.crop_height,
        width=config.reid.crop_width,
    )
    gallery = ReIDGallery(max_age_frames=config.reid.gallery_max_age_frames)
    profiles = ProfileStore(max_body_images=config.profile.max_body_images_per_person)

    next_id = [1]
    frame_index = [0]

    def on_new_sample(sink):
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        frame = sample_to_bgr(sample)
        if frame is None:
            return Gst.FlowReturn.OK

        idx = frame_index[0]
        frame_index[0] += 1
        gallery.set_frame(idx)

        dets = detector.detect(frame)
        if len(dets) == 0:
            return Gst.FlowReturn.OK

        crops = []
        for row in dets:
            x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                crop = np.zeros((config.reid.crop_height, config.reid.crop_width, 3), dtype=np.uint8)
            crops.append(crop)

        query_feats = fe.extract(crops)
        gallery_ids, gallery_feats = gallery.get_all_gallery_features()

        if gallery_feats.size > 0:
            sim = cosine_similarity_matrix(query_feats, gallery_feats)
            topk = retrieve_top_k(sim, config.reid.top_k, config.reid.similarity_threshold)
        else:
            topk = [[] for _ in range(len(crops))]

        ts = time.time()
        camera_id = "camera0"
        for i, (crop, top_list) in enumerate(zip(crops, topk)):
            x1, y1, x2, y2 = int(dets[i][0]), int(dets[i][1]), int(dets[i][2]), int(dets[i][3])
            w, h = x2 - x1, y2 - y1
            if top_list and top_list[0][1] >= config.reid.similarity_threshold:
                person_id = gallery_ids[top_list[0][0]]
            else:
                person_id = f"p{next_id[0]}"
                next_id[0] += 1
            gallery.add(person_id, query_feats[i], idx)
            profiles.update_seen(person_id, ts, camera_id, float(x1), float(y1), float(w), float(h))

        return Gst.FlowReturn.OK

    appsink.connect("new-sample", on_new_sample)
    loop = GLib.MainLoop()

    def on_bus_message(bus, message):
        if message.type in (Gst.MessageType.EOS, Gst.MessageType.ERROR):
            loop.quit()
        return True

    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", on_bus_message)
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except KeyboardInterrupt:
        pass
    pipeline.set_state(Gst.State.NULL)

    print("Profiles:", len(profiles.all_profiles()))
    for p in profiles.all_profiles():
        print(" ", p.to_dict())
