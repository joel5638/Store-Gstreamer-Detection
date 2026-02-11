# Store Person Re-ID Pipeline (GStreamer / NV DeepStream)

Build a **Person Store Visiting Profile** from store camera streams: person detection → cropped body images → resize → re-identification (gallery + query, feature extraction, similarity, top-K) → profile with `PersonID`, `enterTime`, `exitTime`, `List<Positions>`, `bodyImages`.

Architecture matches the flow:

```
Store Cameras
    → Person Detection (x, y, w, h)
    → Cropped Human Body Images
    → Resize Images
    → Person Re-ID Module
        → Gallery Images + Query Images
        → Feature Extraction (both)
        → Similarity Calculation
        → Retrieve Top K for each query
    → Generate Person Store Visiting Profile
        (PersonID, enterTime, exitTime, List<Positions>, bodyImages, ...)
```

Video is ingested via **GStreamer**. Optionally uses **NVIDIA DeepStream** (nvstreammux, nvinfer, gst-nvtracker) when available for hardware-accelerated decode and inference.

## Requirements

- Python 3.10+
- GStreamer 1.x and Python bindings (`gi` for Gst)
- OpenCV, NumPy
- PyTorch + torchvision (for feature extraction if not using DeepStream re-ID)
- Optional: NVIDIA DeepStream SDK (for `run_deepstream` path)

## Setup

```bash
git clone https://github.com/<your-org>/store-person-reid.git
cd store-person-reid
pip install -r requirements.txt
```

For GStreamer on Ubuntu:
```bash
sudo apt install gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly gstreamer1.0-libav \
  libgstreamer1.0-dev libgstrtspserver-1.0-dev
sudo apt install python3-gi python3-gst-1.0
```

## Usage

**GStreamer-only (no DeepStream):**
```bash
# RTSP camera
python run.py --stream "rtsp://user:pass@host:554/path"

# Webcam
python run.py --camera 0

# Video file
python run.py --video path/to/video.mp4
```

**With NVIDIA DeepStream** (when installed):
```bash
python run.py --backend deepstream --stream "rtsp://..."
```

## Pipeline Modes

| Mode         | Ingestion        | Detection / Re-ID              |
|--------------|------------------|---------------------------------|
| `gst`        | GStreamer appsink| Python (YOLO + ResNet features)|
| `deepstream` | nvstreammux      | nvinfer + nvtracker (re-ID)     |

## Output: Person Store Visiting Profile

Each tracked person gets a profile (e.g. JSON or in-memory):

- `person_id`: stable ID across the visit
- `enter_time`: first seen
- `exit_time`: last seen
- `positions`: list of (timestamp, camera_id, x, y) or zone IDs
- `body_images`: list of cropped image paths or embeddings

## Project Layout

```
store-person-reid/
├── README.md
├── requirements.txt
├── config.py
├── run.py
├── pipeline/          # GStreamer / DeepStream pipeline build
├── detection/         # Person detection (bboxes)
├── reid/              # Gallery, features, similarity, top-K
├── profile/           # Visiting profile (PersonID, times, positions, images)
└── app/               # Run loops (GStreamer vs DeepStream)
```

## License

MIT
