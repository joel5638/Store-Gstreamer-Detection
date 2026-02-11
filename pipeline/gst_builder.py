"""Build GStreamer pipeline for store cameras -> appsink (BGR frames)."""


def build_gst_pipeline(
    stream_url: str = "",
    video_path: str = "",
    camera_id: int = 0,
    width: int = 1920,
    height: int = 1080,
    fps: str = "30/1",
) -> str:
    """
    Returns a GStreamer pipeline string that ends with appsink.
    Use stream_url for RTSP, video_path for file, else camera_id for v4l2.
    """
    if stream_url:
        src = f'rtspsrc location="{stream_url}" latency=200 ! rtph264depay ! h264parse ! avdec_h264'
    elif video_path:
        src = f'filesrc location="{video_path}" ! decodebin'
    else:
        src = f'v4l2src device=/dev/video{camera_id} ! video/x-raw,width={width},height={height},framerate={fps}'

    tail = " ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink emit-signals=true max-buffers=1 drop=true"
    return src + tail
