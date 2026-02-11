# Camera Flow vs In-Store Intelligence Plan

This doc maps our GStreamer pipeline to the in-store plan and how it supports **great accuracy** via metadata and fusion.

## Plan Diagram Mapping

| Plan component | Our implementation |
|----------------|---------------------|
| **Store cameras** | `--stream` (RTSP), `--video`, `--camera` |
| **RTSP Adapter** | `pipeline/gst_builder.py`: `rtspsrc` (or v4l2/filesrc) |
| **Conversion / Scaling** | GStreamer `videoconvert` + caps (BGR, resolution) |
| **TEE** | Optional: add `tee` to feed same stream to multiple branches (people, dwell, OOS, etc.) |
| **People Detection** | `detection/detector.py` (YOLO) → bounding boxes (x, y, w, h) |
| **People Tracking** | Re-ID gallery + top-K match → stable `person_id` / `track_id` |
| **Publish to Redis** | `publish/redis_publisher.py` + metadata schema |

## Metadata for Cross-Telemetry Fusion

The plan says: *"All algorithms publish locations for all other algorithms to consume."*  
We publish **per-person, per-frame** metadata so asset/WiFi/RFID tracking can fuse with video:

| Field | Meaning |
|-------|--------|
| `person_id` / `track_id` | Stable ID across the visit |
| `camera_id` | Which camera (e.g. OBJ02-42_186) |
| `timestamp` | When |
| `bounding_box` | x, y, w, h |
| `reid_feature_vector` | Appearance embedding for re-ID across cameras |
| `confidence_score` | Detection confidence |
| `velocity` | Speed from position change (px/s) |
| `occlusion_level` | 0–1 from overlap with other boxes |
| `camera_transition_flag` | True when person was re-identified from gallery (e.g. re-appeared after leaving) |
| `metadata_source` | System version for fusion |

Use `--redis-url redis://localhost:6379` to publish; other services (Aruba, Zebra, dwell, etc.) can subscribe and fuse.

## Accuracy Improvements

1. **Re-ID + gallery** – Same person keeps same ID after leaving frame; `camera_transition_flag` marks when they re-enter.
2. **Velocity** – Helps separate people in crowds and smooth tracks.
3. **Occlusion level** – Fusion logic can down-weight or interpolate when occlusion is high.
4. **Redis** – Single place for video + WiFi + BLE + RFID; cross-telemetry algorithms can use all sources for better locations and behavior.

## Running with Camera ID and Redis

```bash
python run.py --stream "rtsp://..." --camera-id-str OBJ02-42_186 --redis-url redis://localhost:6379
```
