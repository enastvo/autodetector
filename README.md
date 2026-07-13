# autodetector

Real-time object detection service running on an NVIDIA Jetson Nano. Uses YOLOv4-tiny with CUDA acceleration to classify objects from a camera feed, log detections to a SQLite database, and trigger LED effects on a connected Raspberry Pi Zero via TCP.

## Hardware

- NVIDIA Jetson Nano (inference host)
- USB or CSI camera on `/dev/video0`
- Raspberry Pi Zero at `10.0.0.85:65432` (LED controller)

## How it works

1. Frames are captured from the camera in a dedicated thread and buffered into a queue
2. Each frame is resized to 416×416 and run through YOLOv4-tiny on the CUDA backend
3. Detections above 50% confidence are NMS-filtered, drawn on the frame, and saved to `output/`
4. Each detection is logged to `classification_log.db` with class name, confidence, timestamp, and image path
5. A person detection triggers a red sparkle LED command to the Pi Zero; a dog triggers green
6. A background thread deletes saved images older than 24 hours at 2 AM daily
7. The terminal displays live backend (GPU/CPU), FPS, inference time, last 5 detections, and top 5 classes in the past 24 hours

## Model files

| File | Tracked in git | Purpose |
|------|---------------|---------|
| `yolov4-tiny.cfg` | Yes | YOLOv4-tiny architecture config |
| `yolov4-tiny.weights` | Yes (23 MB) | YOLOv4-tiny pre-trained weights (COCO, 80 classes) |
| `coco.names` | Yes | COCO class name list (80 classes) |
| `weights/yolov4.weights` | No (246 MB) | Full YOLOv4 weights — unused, stored for reference |

### Downloading weights separately

If you need to download `yolov4-tiny.weights` independently (e.g. on a fresh clone where git-lfs is not available, or to get the full `yolov4.weights`):

```bash
# YOLOv4-tiny weights (~23 MB) — used by this service
wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights

# YOLOv4 full weights (~246 MB) — not used, reference only
wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights
```

Both are the official pre-trained COCO weights from AlexeyAB's Darknet repository.

## Setup

### Prerequisites

- Python 3.6+ (tested on 3.6.9)
- OpenCV 4.5.x compiled from source with CUDA support — see [`scripts/build_opencv_cuda.sh`](scripts/build_opencv_cuda.sh)
- `numpy` matching your OpenCV build

```bash
pip install -r requirements.txt
```

### GPU acceleration

The pip-distributed OpenCV (`opencv-python`, `opencv-contrib-python`) has **no CUDA support** on Jetson. You must build OpenCV from source to enable GPU inference:

```bash
# Takes ~3-4 hours on Jetson Nano — run in a tmux/screen session
bash scripts/build_opencv_cuda_run.sh
```

After the build, the detector will log `Inference backend: GPU (CUDA)` at startup and `tegrastats` will show `GR3D_FREQ > 0%`.

### Run manually

```bash
cd /home/user/lab/stable
/home/user/new_project/bin/python detector.py

# With custom options (all flags are optional):
/home/user/new_project/bin/python detector.py \
    --conf 0.6 \
    --input-size 416 \
    --source 0 \
    --no-gpio
```

### systemd service

The service is managed by systemd and starts automatically on boot:

```bash
sudo systemctl status detector.service
sudo systemctl restart detector.service
journalctl -u detector.service -f   # live logs
```

Service file: `/etc/systemd/system/detector.service`

## Configuration

All settings can be passed as CLI flags to `detector.py` — no source edits needed:

| Flag | Default | Description |
|------|---------|-------------|
| `--cfg` | `yolov4-tiny.cfg` | YOLO config file |
| `--weights` | `yolov4-tiny.weights` | YOLO weights file |
| `--names` | `coco.names` | Class names file |
| `--source` | `0` | Camera device index |
| `--output-dir` | `./output` | Detection image directory |
| `--db` | `./classification_log.db` | SQLite database path |
| `--conf` | `0.5` | Detection confidence threshold |
| `--nms` | `0.4` | NMS overlap threshold |
| `--input-size` | `416` | Model input resolution (px) |
| `--batch-size` | `2` | Frames to buffer before inference |
| `--pi-host` | `10.0.0.85` | Pi Zero IP address |
| `--pi-port` | `65432` | Pi Zero TCP port |
| `--no-gpio` | — | Disable Pi Zero LED control |

## Output

- `output/` — annotated JPEG images of detection events (auto-purged after 24 h)
- `classification_log.db` — SQLite database of all detections

Both are excluded from version control.
