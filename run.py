#!/usr/bin/env python3
"""
Store Person Re-ID pipeline: GStreamer / DeepStream.

  python run.py --stream "rtsp://..."
  python run.py --video path/to/video.mp4
  python run.py --camera 0
  python run.py --backend deepstream --stream "rtsp://..."
"""

import argparse
import sys

from config import PipelineConfig, SourceConfig, DetectionConfig, ReIDConfig, ProfileConfig
from app.run_gst import run as run_gst


def parse_args():
    p = argparse.ArgumentParser(description="Store person re-ID (GStreamer / DeepStream)")
    p.add_argument("--stream", type=str, default="", help="RTSP stream URL")
    p.add_argument("--video", type=str, default="", help="Video file path")
    p.add_argument("--camera", type=int, default=0, help="Webcam device index")
    p.add_argument("--backend", type=str, default="gst", choices=("gst", "deepstream"))
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    args = p.parse_args()

    cfg = PipelineConfig(
        backend=args.backend,
        source=SourceConfig(
            stream_url=args.stream,
            video_path=args.video,
            camera_id=args.camera,
            width=args.width,
            height=args.height,
        ),
    )
    return cfg


def main():
    cfg = parse_args()
    if cfg.backend == "deepstream":
        from app.run_deepstream import run as run_ds
        run_ds(cfg)
    else:
        run_gst(cfg)


if __name__ == "__main__":
    main()
