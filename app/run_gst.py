"""
Run store person re-ID on a single camera using GStreamer tee-based stream
splitting — each analytics task pulls frames from its own appsink branch.

Pipeline architecture (example with 3 tasks):

    source → decode → videoconvert → tee name=t
        t. → queue → appsink (sink_person_reid)        → Thread A
        t. → queue → appsink (sink_object_detection)    → Thread B
        t. → queue → appsink (sink_dwell_detection)     → Thread C

Each task thread pulls frames independently.  A slow task on one branch
cannot block the others thanks to per-branch ``queue`` elements with
``leaky=downstream``.

The display loop runs on the camera thread and composites overlays from
all tasks onto the latest frame produced by the first task.
"""

import sys
import time
import threading
from typing import Any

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
from pipeline.gst_builder import build_tee_pipeline
from analytics.base import BaseAnalytics


# ---- helpers --------------------------------------------------------------

def sample_to_bgr(sample) -> np.ndarray | None:
    """Convert a GstSample to a BGR numpy array."""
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


# ---- per-task thread function ---------------------------------------------

def _task_loop(
    task: BaseAnalytics,
    appsink,
    camera_id: str,
    stop_event: threading.Event,
    shared: dict,
    shared_lock: threading.Lock,
    is_primary: bool,
    tag: str,
):
    """
    Pull frames from *appsink* and run ``task.process_frame`` in a loop.

    If *is_primary* is True, also store the latest frame for display
    compositing (only the first task does this to avoid redundant copies).
    """
    frame_index = 0
    fps_timer = time.time()
    fps_count = 0
    fps_display = 0.0

    while not stop_event.is_set():
        sample = appsink.emit("try-pull-sample", Gst.SECOND)
        if sample is None:
            # check for EOS / errors
            continue

        frame = sample_to_bgr(sample)
        if frame is None:
            continue

        ts = time.time()
        idx = frame_index
        frame_index += 1

        fps_count += 1
        elapsed = ts - fps_timer
        if elapsed >= 1.0:
            fps_display = fps_count / elapsed
            fps_count = 0
            fps_timer = ts

        result = task.process_frame(frame, idx, ts, camera_id)

        with shared_lock:
            shared[f"result_{task.name}"] = result
            shared[f"fps_{task.name}"] = fps_display
            if is_primary:
                shared["display_frame"] = frame

        if idx % 90 == 0:
            print(f"{tag} [{task.name}] frame {idx}  FPS: {fps_display:.1f}", flush=True)

    print(f"{tag} [{task.name}] thread exiting", flush=True)


# ---- main camera function -------------------------------------------------

def run_camera(
    config: PipelineConfig,
    cam: CameraConfig,
    tasks: list[BaseAnalytics],
    task_names: list[str],
    stop_event: threading.Event,
):
    """
    Build a tee-split GStreamer pipeline for *cam*, spawn one thread per
    analytics task, and run the display compositing loop (OpenCV windows
    require the thread that created them).
    """
    tag = f"[{cam.id}]"

    # --- build tee pipeline ---
    pipeline_str = build_tee_pipeline(cam, task_names)
    print(f"{tag} GStreamer tee pipeline:", flush=True)
    print(f"  {pipeline_str}", flush=True)

    Gst.init(None)
    pipeline = Gst.parse_launch(pipeline_str)

    # grab per-task appsinks
    appsinks: dict[str, Any] = {}
    for tname in task_names:
        sink = pipeline.get_by_name(f"sink_{tname}")
        if sink is None:
            print(f"{tag} ERROR: appsink 'sink_{tname}' not found in pipeline", flush=True)
            return
        sink.set_property("emit-signals", True)
        appsinks[tname] = sink

    pipeline.set_state(Gst.State.PLAYING)
    win_name = f"Analytics — {cam.name} ({cam.id})"
    print(f"{tag} Playing with {len(tasks)} task(s): {task_names}", flush=True)
    print(f"{tag} Press 'q' in video window or Ctrl+C to stop", flush=True)

    # shared state for cross-thread result + frame exchange
    shared: dict[str, Any] = {}
    shared_lock = threading.Lock()

    # --- start per-task threads ---
    task_threads: list[threading.Thread] = []
    for i, (task_obj, tname) in enumerate(zip(tasks, task_names)):
        t = threading.Thread(
            target=_task_loop,
            kwargs=dict(
                task=task_obj,
                appsink=appsinks[tname],
                camera_id=cam.id,
                stop_event=stop_event,
                shared=shared,
                shared_lock=shared_lock,
                is_primary=(i == 0),   # first task shares display frames
                tag=tag,
            ),
            daemon=True,
            name=f"{cam.id}-{tname}",
        )
        task_threads.append(t)
        t.start()

    # --- display / wait loop (current thread) ---
    fps_timer = time.time()
    fps_count = 0
    fps_display = 0.0

    try:
        while not stop_event.is_set():
            if not config.display:
                # headless mode — just wait for task threads
                time.sleep(0.5)
                if not any(t.is_alive() for t in task_threads):
                    break
                continue

            time.sleep(0.03)  # ~30 fps display rate

            with shared_lock:
                display_frame = shared.get("display_frame")
                snap = {k: v for k, v in shared.items() if k.startswith("result_")}

            if display_frame is None:
                continue

            # FPS
            now = time.time()
            fps_count += 1
            if now - fps_timer >= 1.0:
                fps_display = fps_count / (now - fps_timer)
                fps_count = 0
                fps_timer = now

            display = display_frame.copy()

            # overlay each task's latest results
            for task_obj in tasks:
                res = snap.get(f"result_{task_obj.name}")
                if res:
                    task_obj.draw_overlay(display, res)

            # HUD
            active = sum(1 for t in task_threads if t.is_alive())
            hud = f"Display FPS: {fps_display:.1f} | Active tasks: {active}/{len(tasks)}"
            cv2.putText(display, hud, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

            # task status bar at bottom
            y = display.shape[0] - 10
            for i, tname in enumerate(task_names):
                with shared_lock:
                    tfps = shared.get(f"fps_{tname}", 0.0)
                status = f"{tname}: {tfps:.0f}fps"
                cv2.putText(display, status, (10 + i * 200, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)

            cv2.putText(display, cam.name, (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

            cv2.imshow(win_name, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                stop_event.set()
                break

            # check for GStreamer errors
            bus = pipeline.get_bus()
            msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
            if msg:
                if msg.type == Gst.MessageType.ERROR:
                    err, _ = msg.parse_error()
                    print(f"{tag} GStreamer ERROR: {err.message}", flush=True)
                else:
                    print(f"{tag} End of stream", flush=True)
                stop_event.set()
                break

    except KeyboardInterrupt:
        stop_event.set()

    # --- cleanup ---
    stop_event.set()
    for t in task_threads:
        t.join(timeout=3)
    pipeline.set_state(Gst.State.NULL)
    if config.display:
        cv2.destroyWindow(win_name)

    # print task summaries
    for task_obj in tasks:
        s = task_obj.summary()
        if s:
            print(f"{tag} {s}", flush=True)
    print(f"{tag} Stopped", flush=True)
