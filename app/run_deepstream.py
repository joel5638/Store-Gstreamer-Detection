"""Run with NVIDIA DeepStream (nvstreammux, nvinfer, nvtracker)."""

import sys

from config import PipelineConfig
from pipeline.deepstream import build_deepstream_pipeline_string


def run(config: PipelineConfig):
    if not config.source.stream_url:
        print("DeepStream path requires --stream (RTSP URI)")
        sys.exit(1)
    pipeline_str = build_deepstream_pipeline_string(
        config.source.stream_url,
        width=config.source.width,
        height=config.source.height,
    )
    print("DeepStream pipeline (install DeepStream SDK and configure primary detector):")
    print(pipeline_str)
    print("\nTo run with metadata and visiting profiles, use the DeepStream Python API (pyds) and connect to nvtracker output.")
    sys.exit(0)
