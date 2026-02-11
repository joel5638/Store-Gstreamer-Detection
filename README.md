# Store Person Re-ID

Real-time **person re-identification** pipeline for retail stores, factories, and warehouses. Detects people on camera feeds, extracts visual features, and maintains a consistent identity (`person_1`, `person_2`, ...) across multiple cameras and over time.

![Re-ID Pipeline](docs/images/reid-pipeline.png)

---

## What It Does

1. **Ingests video** from any number of cameras (webcam, RTSP/IP, ONVIF, GigE Vision, USB, or video files)
2. **Detects people** in each frame using YOLOv8
3. **Crops and resizes** each detected person (128x256 with padding)
4. **Extracts appearance features** (2048-d vector via ResNet50)
5. **Matches against a shared gallery** using cosine similarity + exponential moving average (EMA)
6. **Assigns a stable ID** (`person_1`, `person_2`, ...) that persists across frames and cameras
7. **Builds visiting profiles** per person (enter/exit times, positions, camera trail)
8. **Optionally publishes** metadata to Redis for fusion with WiFi/BLE/RFID telemetry

---

## Architecture

This project is the **video intelligence component** of a larger in-store analytics platform:

![Store Architecture](docs/images/store-architecture.png)

Multiple cameras feed into the Re-ID pipeline, which publishes JSON metadata to Redis. Other services (WiFi tracking, BLE beacons, RFID inventory, dwell detection) consume and fuse this data for a unified view of the store.

### Pipeline Flow

```
Camera 1 ─┐
Camera 2 ─┤                    ┌──────────────┐
Camera 3 ─┼── GStreamer ──────>│ YOLOv8       │
  ...     │   (decode/scale)   │ Person       │
Camera N ─┘                    │ Detection    │
                               └──────┬───────┘
                                      │ bounding boxes
                                      ▼
                               ┌──────────────┐
                               │ Crop + Pad   │
                               │ (128x256)    │
                               └──────┬───────┘
                                      │ person crops
                                      ▼
                               ┌──────────────┐
                               │ ResNet50     │
                               │ Feature      │
                               │ Extraction   │
                               │ (2048-d)     │
                               └──────┬───────┘
                                      │ feature vectors
                                      ▼
                        ┌─────────────────────────────┐
                        │  Shared Re-ID Gallery       │
                        │  ┌─────────────────────┐    │
                        │  │ EMA Features per ID  │    │
                        │  │ Cosine Similarity    │    │
                        │  │ Top-K Matching       │    │
                        │  └─────────────────────┘    │
                        │  Assigns: person_1,         │
                        │  person_2, ... across all   │
                        │  cameras                    │
                        └─────────────┬───────────────┘
                                      │ person_id + metadata
                                      ▼
                        ┌─────────────────────────────┐
                        │ Visiting Profiles            │
                        │ (enter/exit, positions,      │
                        │  camera trail, body images)  │
                        └─────────────┬───────────────┘
                                      │
                                      ▼
                        ┌─────────────────────────────┐
                        │ Redis Publish (optional)     │
                        │ channel: video:tracking      │
                        │ JSON per person per frame    │
                        └─────────────────────────────┘
```

### Per-Frame JSON Metadata

```json
{
  "person_id": "person_1",
  "track_id": "person_1",
  "camera_id": "cam_entrance",
  "timestamp": 1707681234.56,
  "bounding_box": { "x": 100, "y": 200, "w": 150, "h": 300 },
  "reid_feature_vector": [0.2, 0.8, -0.5, ...],
  "confidence_score": 0.92,
  "velocity": 2.5,
  "occlusion_level": 0.15,
  "camera_transition_flag": false,
  "metadata_source": "store-person-reid-v1"
}
```

---

## Project Structure

```
store-person-reid/
├── run.py                          # Entry-point (multi-camera orchestrator)
├── config.py                       # YAML config loader + dataclasses
├── config.yaml                     # Main configuration file
├── requirements.txt
│
├── app/
│   ├── run_gst.py                  # Per-camera GStreamer processing loop
│   └── run_deepstream.py           # NVIDIA DeepStream backend (stub)
│
├── detection/
│   └── detector.py                 # YOLOv8 person detector
│
├── reid/
│   ├── features.py                 # ResNet50 feature extractor (2048-d)
│   ├── gallery.py                  # EMA feature gallery with expiry
│   ├── similarity.py               # Cosine similarity matrix
│   └── topk.py                     # Top-K retrieval
│
├── store_profile/
│   └── visiting_profile.py         # Person visiting profiles
│
├── metadata/
│   └── schema.py                   # Tracking metadata JSON schema
│
├── publish/
│   └── redis_publisher.py          # Redis pub/sub publisher
│
├── pipeline/
│   └── gst_builder.py              # GStreamer pipeline builder (all camera types)
│
└── docs/
    ├── images/
    │   ├── reid-pipeline.png
    │   └── store-architecture.png
    ├── CAMERA_FLOW.md
    └── FLOW_AND_TESTING.md
```

---

## Setup

### Prerequisites

- Python 3.10+
- GStreamer 1.0 with plugins

### Install GStreamer (Ubuntu/Debian)

```bash
sudo apt install -y \
  gstreamer1.0-tools \
  gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad \
  gstreamer1.0-plugins-ugly \
  gstreamer1.0-libav \
  libgirepository1.0-dev
```

### Install Python dependencies

```bash
pip install -r requirements.txt
```

The YOLOv8 model (`yolov8m.pt`) downloads automatically on first run.

---

## Configuration

All settings live in **`config.yaml`**. Edit it to add cameras, tune detection, and configure Re-ID.

### Camera Types

| Type     | Use case                              | Key field         |
|----------|---------------------------------------|-------------------|
| `webcam` | Laptop / USB webcam                   | `device: 0`       |
| `rtsp`   | IP cameras (Hikvision, Dahua, Axis)   | `url: rtsp://...`  |
| `onvif`  | ONVIF-compliant IP cameras            | `url: rtsp://...`  |
| `gige`   | GigE Vision industrial cameras        | `device_id: "..."` |
| `usb`    | USB industrial cameras (V4L2)         | `device: 0`       |
| `video`  | Pre-recorded video files              | `path: /path/...`  |

### Example: Multi-Camera Store Setup

```yaml
cameras:
  - id: cam_entrance
    name: "Store Entrance"
    type: webcam
    device: 0
    width: 640
    height: 480
    fps: 30
    enabled: true

  - id: cam_aisle1
    name: "Aisle 1 - Overhead"
    type: rtsp
    url: "rtsp://admin:pass@192.168.1.100:554/stream1"
    width: 1920
    height: 1080
    fps: 30
    enabled: true

  - id: cam_checkout
    name: "Checkout Counter"
    type: rtsp
    url: "rtsp://admin:pass@192.168.1.101:554/stream"
    width: 1920
    height: 1080
    fps: 25
    enabled: true
```

### Re-ID Hyperparameters

| Parameter               | Default | Description                                                          |
|-------------------------|---------|----------------------------------------------------------------------|
| `similarity_threshold`  | 0.55    | Cosine similarity floor for a positive match (observed: 0.70-0.96)   |
| `gallery_max_age_frames`| 9000    | Frames before an unseen person expires (~5 min at 30 fps)            |
| `gallery_max_features`  | 30      | Recent features stored per person for EMA                            |
| `ema_alpha`             | 0.3     | EMA weight: 0 = ignore new features, 1 = only use newest            |
| `confidence_threshold`  | 0.65    | YOLO detection confidence                                            |
| `min_box_area`          | 3000    | Minimum bounding box area (px) to filter false detections            |

---

## Usage

### Quick Start (single webcam)

```bash
python3 run.py --camera 0
```

### Quick Start (video file)

```bash
python3 run.py --video /path/to/recording.mp4
```

### Quick Start (RTSP stream)

```bash
python3 run.py --stream "rtsp://admin:password@192.168.1.100:554/stream1"
```

### Multi-Camera (from config.yaml)

```bash
# Edit config.yaml to add your cameras, then:
python3 run.py
```

### With Redis (cross-telemetry fusion)

```bash
# Terminal 1: start Redis
docker run -p 6379:6379 redis

# Terminal 2: subscribe to see metadata
redis-cli SUBSCRIBE video:tracking

# Terminal 3: run pipeline
python3 run.py --redis-url redis://localhost:6379
```

### Headless mode (no video windows)

```bash
python3 run.py --no-display
```

### Custom config file

```bash
python3 run.py --config warehouse_setup.yaml
```

---

## How Re-ID Works

1. **Detection**: YOLOv8 finds every person in the frame and returns bounding boxes.

2. **Crop + Pad**: Each bounding box is expanded by 10% horizontally / 5% vertically, then cropped and resized to 128x256 pixels.

3. **Feature Extraction**: A ResNet50 backbone (ImageNet pre-trained, final classifier removed) converts each crop into a 2048-dimensional L2-normalised vector — the person's "appearance signature".

4. **Gallery Matching**: The new feature vector is compared against the gallery (all known persons) using cosine similarity. The gallery stores an **exponential moving average (EMA)** of each person's features, making it robust to minor pose/lighting changes.

5. **ID Assignment**: If the best match exceeds the similarity threshold (default 0.55), the person keeps their existing ID. Otherwise, a new ID (`person_N`) is created.

6. **Cross-Camera**: All cameras share the same gallery and counter. When `person_1` walks from Camera A's view into Camera B's view, the features match the same gallery entry, so they stay `person_1`.

---

## Output

### Console

When you stop the pipeline (press `q` or Ctrl+C), it prints a summary:

```
=== Person Store Visiting Profiles ===
Total unique persons: 3
  person_1          cameras={'cam_entrance', 'cam_aisle1'}  enter=1707681234.5  exit=1707681298.1  positions=412
  person_2          cameras={'cam_entrance'}                enter=1707681240.2  exit=1707681260.8  positions=185
  person_3          cameras={'cam_checkout'}                enter=1707681250.0  exit=1707681290.3  positions=301
```

### Redis (optional)

Each person × frame produces a JSON message on the `video:tracking` channel with bounding box, Re-ID feature vector, velocity, occlusion level, and camera transition flag.

---

## License

MIT
