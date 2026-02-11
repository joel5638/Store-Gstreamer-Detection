"""DeepStream (NV) pipeline: nvstreammux, nvinfer, nvtracker."""

# Example pipeline string for NVIDIA DeepStream.
# Requires DeepStream SDK; primary detector config for PeopleNet or YOLO.


def build_deepstream_pipeline_string(
    stream_url: str,
    batch_size: int = 1,
    width: int = 1920,
    height: int = 1080,
    primary_config: str = "config_infer_primary.txt",
) -> str:
    """
    Returns a gst-launch-style DeepStream pipeline string.
    Uses uridecodebin -> nvstreammux -> nvinfer (primary) -> nvtracker -> fakesink.
    Replace fakesink with nvdsosd + display/save for visualization.
    """
    return (
        f"uridecodebin uri={stream_url} ! "
        "nvstreammux batch-size={} width={} height={} ! "
        "nvinfer config-file-path={} ! "
        "nvtracker ll-lib-file=/opt/nvidia/deepstream/lib/libnvds_nvmultiobjecttracker.so ! "
        "fakesink"
    ).format(batch_size, width, height, primary_config)
