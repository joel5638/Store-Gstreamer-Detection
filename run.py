#!/usr/bin/env python3
"""
Store Person Re-ID — multi-camera pipeline entry-point.

Uses GStreamer tee-based stream splitting: each camera's decoded video is
fanned out to N analytics tasks (person_reid, object_detection,
dwell_detection) running in parallel threads.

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
from store_profile.visiting_profile import ProfileStore
from publish.redis_publisher import RedisPublisher
from analytics.base import BaseAnalytics


def parse_args() -> tuple[PipelineConfig, list[CameraConfig] | None]:
    """Parse CLI and load YAML config.  CLI flags override config.yaml."""
    p = argparse.ArgumentParser(description="Store Person Re-ID (multi-camera, tee-split)")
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


def _resolve_tasks_for_camera(
    cam: CameraConfig,
    cfg: PipelineConfig,
    # shared resources for person_reid task
    detector: PersonDetector,
    feature_extractor: FeatureExtractor,
    gallery: ReIDGallery,
    gallery_lock: threading.Lock,
    profiles: ProfileStore,
    publisher: RedisPublisher,
    person_counter: list[int],
    counter_lock: threading.Lock,
) -> tuple[list[BaseAnalytics], list[str]]:
    """
    Build the list of analytics task instances for a given camera.

    If the camera has a ``tasks`` list, only those tasks are created.
    Otherwise all globally-enabled tasks are created.
    """
    from analytics.person_reid import PersonReIDTask
    from analytics.object_detection import ObjectDetectionTask
    from analytics.dwell_detection import DwellDetectionTask

    acfg = cfg.analytics
    wanted = set(cam.tasks) if cam.tasks else None  # None = all enabled

    tasks: list[BaseAnalytics] = []
    names: list[str] = []

    # --- person_reid ---
    if acfg.person_reid.enabled and (wanted is None or "person_reid" in wanted):
        tasks.append(PersonReIDTask(
            detector=detector,
            feature_extractor=feature_extractor,
            gallery=gallery,
            gallery_lock=gallery_lock,
            profiles=profiles,
            publisher=publisher,
            person_counter=person_counter,
            counter_lock=counter_lock,
            reid_cfg=cfg.reid,
        ))
        names.append("person_reid")

    # --- object_detection ---
    if acfg.object_detection.enabled and (wanted is None or "object_detection" in wanted):
        tasks.append(ObjectDetectionTask(
            model_path=acfg.object_detection.model,
            classes=acfg.object_detection.classes or None,
            confidence_threshold=acfg.object_detection.confidence_threshold,
        ))
        names.append("object_detection")

    # --- dwell_detection ---
    if acfg.dwell_detection.enabled and (wanted is None or "dwell_detection" in wanted):
        tasks.append(DwellDetectionTask(
            model_path=acfg.dwell_detection.model,
            confidence_threshold=acfg.dwell_detection.confidence_threshold,
            dwell_threshold_seconds=acfg.dwell_detection.dwell_threshold_seconds,
            max_disappeared_frames=acfg.dwell_detection.max_disappeared_frames,
        ))
        names.append("dwell_detection")

    return tasks, names


def main():
    cfg, override_cams = parse_args()
    cameras = override_cams if override_cams else cfg.cameras

    if not cameras:
        print("No cameras configured. Edit config.yaml or pass --camera / --video / --stream.", flush=True)
        sys.exit(1)

    print(f"[main] {len(cameras)} camera(s) configured", flush=True)
    for c in cameras:
        print(f"  {c.id:20s}  {c.type:8s}  {c.name}", flush=True)

    # --- analytics summary ---
    acfg = cfg.analytics
    enabled_tasks = []
    if acfg.person_reid.enabled:
        enabled_tasks.append("person_reid")
    if acfg.object_detection.enabled:
        enabled_tasks.append("object_detection")
    if acfg.dwell_detection.enabled:
        enabled_tasks.append("dwell_detection")
    print(f"[main] Globally enabled analytics tasks: {enabled_tasks}", flush=True)

    if not enabled_tasks:
        print("[main] ERROR: No analytics tasks enabled. Enable at least one in config.yaml.", flush=True)
        sys.exit(1)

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

    person_counter = [1]
    counter_lock = threading.Lock()
    stop_event = threading.Event()

    # --- launch one thread per camera ---
    from app.run_gst import run_camera

    threads: list[threading.Thread] = []
    for cam in cameras:
        tasks, task_names = _resolve_tasks_for_camera(
            cam, cfg, detector, fe, gallery, gallery_lock,
            profiles, publisher, person_counter, counter_lock,
        )
        if not tasks:
            print(f"[main] Skipping {cam.id} — no analytics tasks enabled for it", flush=True)
            continue

        print(f"[main] {cam.id} → tasks: {task_names}", flush=True)

        t = threading.Thread(
            target=run_camera,
            kwargs=dict(
                config=cfg,
                cam=cam,
                tasks=tasks,
                task_names=task_names,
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
