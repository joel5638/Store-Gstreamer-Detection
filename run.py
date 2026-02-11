#!/usr/bin/env python3
"""
Store Person Re-ID — multi-camera pipeline entry-point.

Usage:
    python3 run.py                          # load config.yaml (default)
    python3 run.py --config my_setup.yaml   # custom config
    python3 run.py --camera 0               # quick single-webcam override
    python3 run.py --video recording.mp4    # quick single-video override
"""

import argparse
import sys
import threading
import time

from config import load_config, PipelineConfig, CameraConfig
from detection.detector import PersonDetector
from reid.features import FeatureExtractor
from reid.gallery import ReIDGallery
from reid.similarity import cosine_similarity_matrix
from reid.topk import retrieve_top_k
from store_profile.visiting_profile import ProfileStore
from publish.redis_publisher import RedisPublisher


def parse_args() -> tuple[PipelineConfig, list[CameraConfig] | None]:
    """Parse CLI and load YAML config.  CLI flags override config.yaml."""
    p = argparse.ArgumentParser(description="Store Person Re-ID (multi-camera)")
    p.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    p.add_argument("--camera", type=int, default=None, help="Quick-start: webcam device index (overrides config)")
    p.add_argument("--video", type=str, default=None, help="Quick-start: video file path (overrides config)")
    p.add_argument("--stream", type=str, default=None, help="Quick-start: RTSP URL (overrides config)")
    p.add_argument("--no-display", action="store_true", help="Disable video windows")
    p.add_argument("--redis-url", type=str, default=None, help="Redis URL override")
    args = p.parse_args()

    cfg = load_config(args.config)

    # CLI overrides
    if args.no_display:
        cfg.display = False
    if args.redis_url:
        cfg.redis_url = args.redis_url

    # Quick-start single source overrides
    override_cams = None
    if args.camera is not None:
        override_cams = [CameraConfig(id="camera0", name=f"Webcam {args.camera}", type="webcam", device=args.camera)]
    elif args.video is not None:
        override_cams = [CameraConfig(id="video0", name="Video File", type="video", path=args.video)]
    elif args.stream is not None:
        override_cams = [CameraConfig(id="stream0", name="RTSP Stream", type="rtsp", url=args.stream)]

    return cfg, override_cams


def main():
    cfg, override_cams = parse_args()
    cameras = override_cams if override_cams else cfg.cameras

    if not cameras:
        print("No cameras configured. Edit config.yaml or pass --camera / --video / --stream.", flush=True)
        sys.exit(1)

    print(f"[main] {len(cameras)} camera(s) configured", flush=True)
    for c in cameras:
        print(f"  {c.id:20s}  {c.type:8s}  {c.name}", flush=True)

    # --- shared resources (thread-safe) ---
    print("[main] Loading YOLO detector...", flush=True)
    detector = PersonDetector(
        model_path=cfg.detection.model,
        confidence=cfg.detection.confidence_threshold,
        min_box_area=cfg.detection.min_box_area,
    )
    print("[main] Loading ResNet50 feature extractor...", flush=True)
    fe = FeatureExtractor(height=cfg.reid.crop_height, width=cfg.reid.crop_width)
    print("[main] Models loaded", flush=True)

    gallery = ReIDGallery(
        max_age_frames=cfg.reid.gallery_max_age_frames,
        max_features=cfg.reid.gallery_max_features,
        ema_alpha=cfg.reid.ema_alpha,
    )
    gallery_lock = threading.Lock()
    profiles = ProfileStore(max_body_images=cfg.profile.max_body_images_per_person)
    publisher = RedisPublisher(redis_url=cfg.redis_url or None)

    person_counter = [1]          # shared across all cameras
    counter_lock = threading.Lock()
    stop_event = threading.Event()

    # --- launch one thread per camera ---
    from app.run_gst import run_camera

    threads: list[threading.Thread] = []
    for cam in cameras:
        t = threading.Thread(
            target=run_camera,
            kwargs=dict(
                config=cfg,
                cam=cam,
                detector=detector,
                feature_extractor=fe,
                gallery=gallery,
                gallery_lock=gallery_lock,
                profiles=profiles,
                publisher=publisher,
                person_counter=person_counter,
                counter_lock=counter_lock,
                stop_event=stop_event,
            ),
            daemon=True,
            name=f"cam-{cam.id}",
        )
        threads.append(t)
        t.start()

    # wait for all threads (Ctrl+C or 'q' sets stop_event)
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
    except KeyboardInterrupt:
        stop_event.set()

    for t in threads:
        t.join(timeout=5)

    # --- summary ---
    print("\n=== Person Store Visiting Profiles ===", flush=True)
    all_p = profiles.all_profiles()
    print(f"Total unique persons: {len(all_p)}", flush=True)
    for p in all_p:
        d = p.to_dict()
        cam_set = {pos["camera"] for pos in d["positions"]}
        print(f"  {d['person_id']:16s}  cameras={cam_set}  "
              f"enter={d['enter_time']:.1f}  exit={d['exit_time']:.1f}  "
              f"positions={len(d['positions'])}", flush=True)


if __name__ == "__main__":
    main()
