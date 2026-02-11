# Flow, Functionality, and Single-Camera Testing

## Diagram (Mermaid – e.g. view on GitHub)

```mermaid
flowchart LR
    subgraph input [Input]
        A[RTSP / File / Webcam]
    end
    subgraph gst [GStreamer]
        B[Decode & Convert to BGR]
    end
    subgraph detect [Detection]
        C[YOLO Person Detection]
        D[Crop & Resize]
    end
    subgraph reid [Re-ID]
        E[ResNet50 Features]
        F[Gallery + Similarity + Top-K]
    end
    subgraph output [Output]
        G[Velocity & Occlusion]
        H[Visiting Profile]
        I[Metadata JSON]
        J[Redis optional]
    end
    A --> B --> C --> D --> E --> F --> G --> H --> I --> J
```

## What Happens (High-Level Flow)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         STORE PERSON RE-ID PIPELINE                          │
└─────────────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐
  │ VIDEO INPUT  │   RTSP URL  OR  video file  OR  webcam (camera 0)
  └──────┬───────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  GSTREAMER PIPELINE                                                        │
  │  rtspsrc / filesrc / v4l2src  →  decode  →  videoconvert (BGR)  →  appsink │
  │  (One frame at a time is handed to Python.)                                │
  └──────┬───────────────────────────────────────────────────────────────────┘
         │  frame (BGR image)
         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  PERSON DETECTION (YOLO)                                                   │
  │  Input: full frame   →   Output: list of boxes (x1, y1, x2, y2, conf)      │
  │  Only "person" class; tiny boxes filtered out.                             │
  └──────┬───────────────────────────────────────────────────────────────────┘
         │  detections + frame
         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  CROP + RESIZE                                                              │
  │  For each box: crop person from frame → resize to 128×256 (re-ID input)    │
  └──────┬───────────────────────────────────────────────────────────────────┘
         │  list of cropped images
         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  FEATURE EXTRACTION (ResNet50)                                              │
  │  Each crop → 2048-d vector (L2-normalised). This is the "appearance".     │
  └──────┬───────────────────────────────────────────────────────────────────┘
         │  query features (one vector per detection)
         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  RE-ID: GALLERY + SIMILARITY + TOP-K                                        │
  │  • Gallery = stored (person_id, features) for people seen before.          │
  │  • Similarity = cosine between each query and each gallery feature.        │
  │  • Top-K = best matches per query.                                         │
  │  If best match is good enough → same person_id (re-identified).            │
  │  Else → new person_id (new person).                                        │
  └──────┬───────────────────────────────────────────────────────────────────┘
         │  person_id per detection + camera_transition_flag (re-ID from gallery?)
         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  VELOCITY + OCCLUSION                                                      │
  │  • Velocity = distance moved / time (from last position per person_id).   │
  │  • Occlusion = how much this box overlaps other boxes (0–1).               │
  └──────┬───────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  VISITING PROFILE + METADATA                                               │
  │  • Profile: person_id, enter_time, exit_time, positions[], body_images[]  │
  │  • Metadata: same + reid_vector, track_id, confidence, velocity,         │
  │              occlusion_level, camera_transition_flag → JSON               │
  └──────┬───────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  PUBLISH (optional)                                                        │
  │  If --redis-url set: each metadata message published to Redis channel     │
  │  for other algorithms (WiFi, BLE, RFID) to consume (fusion).             │
  └──────────────────────────────────────────────────────────────────────────┘
```

---

## Step-by-Step Functionality

| Step | What it does |
|------|----------------|
| **Video input** | One source: RTSP stream, video file, or webcam. GStreamer pulls frames and feeds them to the app. |
| **Person detection** | YOLO finds people in the frame and returns bounding boxes. Only "person" class; small boxes are dropped to reduce false positives. |
| **Crop + resize** | Each box is cut from the frame and resized to a fixed size (e.g. 128×256) for the re-ID model. |
| **Feature extraction** | ResNet50 (no final classification layer) turns each crop into a 2048-d vector. This is the "appearance" used for re-ID. |
| **Gallery** | Stores the last N feature vectors per `person_id`. When someone leaves the frame, their features stay in the gallery for a while (e.g. 300 frames). |
| **Similarity** | For each new detection we compare its 2048-d vector to all gallery vectors (cosine similarity). |
| **Top-K** | For each detection we take the K best gallery matches. If the best is above a threshold, we assign that gallery’s `person_id` (re-ID); otherwise we create a new `person_id`. |
| **Velocity** | For each `person_id` we keep the last (time, center x, center y). Velocity = distance / time. |
| **Occlusion** | For each box we compute how much it overlaps other boxes (as fraction of its area), giving a 0–1 occlusion level. |
| **Camera transition flag** | Set to true when the current detection was matched from the gallery (person re-appeared after leaving). |
| **Visiting profile** | One profile per `person_id`: first/last time seen, list of positions, optional body image paths. |
| **Metadata** | One JSON object per person per frame: person_id, track_id, camera_id, timestamp, bbox, reid_feature_vector, confidence, velocity, occlusion_level, camera_transition_flag, metadata_source. |
| **Publish** | If Redis URL is set, each metadata JSON is published to a Redis channel so other services can use it. |

---

## Single-Camera Testing on Your Laptop

You do **not** need multiple cameras. One webcam or one video file is enough to test the full flow.

### Option 1: Webcam

```bash
cd /home/joel/store-person-reid
pip install -r requirements.txt

# Use default camera (0)
python run.py --camera 0
```

- GStreamer reads from the webcam.
- Every frame goes through: detect → crop → features → gallery + top-K → new or same person_id → velocity/occlusion → profile + metadata.
- At the end you get printed **Profiles** (enter/exit times, positions). With `--redis-url` you also get Redis publish.

### Option 2: Video file (e.g. one camera recording)

```bash
python run.py --video /path/to/store_camera_recording.mp4
```

- Same pipeline; input is the file instead of the webcam.
- Good for testing without a live camera.

### Option 3: RTSP (single stream)

If you have one RTSP URL (e.g. your Lowes camera when on the right network):

```bash
python run.py --stream "rtsp://LowesIoT:Lowes2022%21T3%40m5@10.124.253.186:554/OBJ02-42_186" --camera-id-str OBJ02-42_186
```

- Still one “camera” in the pipeline; `camera_id` in metadata is just a label (e.g. OBJ02-42_186).

### Option 4: Simulate “multiple cameras” with one source

- Run the app once with `--camera 0` and note the profiles/metadata.
- Or run twice with different **video files** (e.g. two recordings from two angles) in two runs, each with a different `--camera-id-str` (e.g. `camera0` and `camera1`). You then get two sets of metadata/profiles, as if from two cameras (no cross-camera re-ID in one process, but you can test format and Redis).

---

## What You’ll See When Testing

- **Console**: No live window; the app processes frames until EOS (file) or you stop it (webcam). At the end it prints **Profiles** (person_id, enter_time, exit_time, positions).
- **Redis**: If you set `--redis-url`, each person per frame is published as JSON to the `video:tracking` channel; you can subscribe with another terminal and see the same metadata.

---

## Quick Test Commands (copy-paste)

```bash
# Webcam
python run.py --camera 0

# Video file
python run.py --video /home/joel/some_video.mp4

# With Redis (if Redis is running locally)
python run.py --camera 0 --redis-url redis://localhost:6379
```

No multiple cameras are required; the flow and all functionalities (detection, re-ID, velocity, occlusion, profiles, metadata, optional Redis) work with a single camera or file.
