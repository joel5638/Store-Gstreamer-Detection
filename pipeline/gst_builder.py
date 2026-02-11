"""Build GStreamer pipeline strings for every supported camera type.

Two modes:
    1. Single-sink (legacy) — ``build_gst_pipeline``
    2. Tee-split (new)      — ``build_tee_pipeline``

The tee-split mode produces:

    source ! decode ! videoconvert ! tee name=t
      t. ! queue ! appsink name=sink_person_reid
      t. ! queue ! appsink name=sink_object_detection
      t. ! queue ! appsink name=sink_dwell_detection

Each branch has its own ``queue`` for threading and back-pressure isolation,
so a slow analytics task on one branch does not block the others.
"""

from __future__ import annotations

from config import CameraConfig


# ---------------------------------------------------------------------------
#  Common fragments
# ---------------------------------------------------------------------------

def _appsink(name: str = "sink") -> str:
    return f'appsink name={name} emit-signals=true max-buffers=2 drop=true sync=false'


def _source_element(cam: CameraConfig) -> str:
    """Return the GStreamer source + decode portion (no conversion yet)."""
    if cam.type in ("rtsp", "onvif"):
        return (
            f'rtspsrc location="{cam.url}" latency=200 '
            f"! rtph264depay ! h264parse ! avdec_h264"
        )
    if cam.type == "video":
        return f'filesrc location="{cam.path}" ! decodebin'
    if cam.type == "gige":
        return (
            f'aravissrc camera-name="{cam.device_id}" '
            f"! video/x-raw,width={cam.width},height={cam.height}"
        )
    # webcam / usb — V4L2
    device = cam.device if cam.device is not None else 0
    return f"v4l2src device=/dev/video{device}"


def _convert_caps(cam: CameraConfig) -> str:
    """videoconvert + scale + rate caps filter."""
    fps_str = f"{cam.fps}/1"
    return (
        f"videoconvert ! videoscale ! videorate"
        f" ! video/x-raw,format=BGR,width={cam.width},height={cam.height},"
        f"framerate={fps_str}"
    )


# ---------------------------------------------------------------------------
#  1. Single-sink pipeline (backwards compatible)
# ---------------------------------------------------------------------------

def build_gst_pipeline(cam: CameraConfig) -> str:
    """Return a GStreamer pipeline string that ends with a single appsink."""
    src = _source_element(cam)
    return f"{src} ! {_convert_caps(cam)} ! {_appsink()}"


# ---------------------------------------------------------------------------
#  2. Tee-split pipeline — one branch per analytics task
# ---------------------------------------------------------------------------

def build_tee_pipeline(cam: CameraConfig, task_names: list[str]) -> str:
    """Return a GStreamer pipeline with a ``tee`` that fans out to N appsinks.

    Each branch: ``tee. ! queue ! appsink name=sink_<task>``

    Parameters
    ----------
    cam : CameraConfig
    task_names : list[str]
        Analytics task identifiers, e.g. ``["person_reid", "dwell_detection"]``.
        The appsinks will be named ``sink_person_reid``, ``sink_dwell_detection``.

    Returns
    -------
    str
        Full GStreamer pipeline description.
    """
    if len(task_names) == 0:
        raise ValueError("build_tee_pipeline requires at least one task name")

    # Single task — no tee needed (simpler, lower overhead)
    if len(task_names) == 1:
        src = _source_element(cam)
        return f"{src} ! {_convert_caps(cam)} ! {_appsink(f'sink_{task_names[0]}')}"

    src = _source_element(cam)
    parts = [f"{src} ! {_convert_caps(cam)} ! tee name=t"]

    for tname in task_names:
        # leaky=downstream ensures slow consumers don't stall the tee
        parts.append(
            f"  t. ! queue max-size-buffers=2 leaky=downstream"
            f" ! {_appsink(f'sink_{tname}')}"
        )

    return " ".join(parts)
