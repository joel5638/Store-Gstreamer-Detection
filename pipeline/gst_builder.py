"""Build GStreamer pipeline strings for every supported camera type."""

from __future__ import annotations
from config import CameraConfig


APPSINK = "appsink name=sink emit-signals=true max-buffers=1 drop=true"


def build_gst_pipeline(cam: CameraConfig) -> str:
    """Return a GStreamer pipeline string that ends with an appsink in BGR."""

    fps_str = f"{cam.fps}/1"

    # --- source element ---------------------------------------------------
    if cam.type in ("rtsp", "onvif"):
        # RTSP / ONVIF — same GStreamer element, just a URL
        src = (
            f'rtspsrc location="{cam.url}" latency=200 '
            f"! rtph264depay ! h264parse ! avdec_h264"
        )
        convert = f" ! videoconvert ! video/x-raw,format=BGR ! {APPSINK}"
        return src + convert

    if cam.type == "video":
        src = f'filesrc location="{cam.path}" ! decodebin'
        convert = f" ! videoconvert ! video/x-raw,format=BGR ! {APPSINK}"
        return src + convert

    if cam.type == "gige":
        # GigE Vision via aravis (aravissrc)
        src = (
            f'aravissrc camera-name="{cam.device_id}" '
            f"! video/x-raw,width={cam.width},height={cam.height}"
        )
        convert = (
            f" ! videoconvert ! videoscale ! videorate"
            f" ! video/x-raw,format=BGR,width={cam.width},height={cam.height},framerate={fps_str}"
            f" ! {APPSINK}"
        )
        return src + convert

    # webcam / usb — V4L2
    device = cam.device if cam.device is not None else 0
    src = f"v4l2src device=/dev/video{device}"
    convert = (
        f" ! videoconvert ! videoscale ! videorate"
        f" ! video/x-raw,format=BGR,width={cam.width},height={cam.height},framerate={fps_str}"
        f" ! {APPSINK}"
    )
    return src + convert
