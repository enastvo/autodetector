# autodetector

Real-time object detection service running on an NVIDIA Jetson Nano. Uses YOLOv4-tiny with CUDA acceleration to classify objects from a camera feed, log detections to a SQLite database, and trigger LED effects on a connected Raspberry Pi Zero via TCP.

## Hardware

- NVIDIA Jetson Nano (inference host)
- USB or CSI camera on `/dev/video0`
- Raspberry Pi Zero at `10.0.0.85:65432` (LED controller)

## How it works

1. Frames are captured from the camera and buffered in pairs (`BATCH_SIZE = 2`)
2. Each frame is resized to 416×416 and run through YOLOv4-tiny on the CUDA backend
3. Detections above 50% confidence are NMS-filtered, drawn on the frame, and saved to `output/`
4. Each detection is logged to `classification_log.db` with class name, confidence, timestamp, and image path
5. A person detection triggers a red sparkle LED command to the Pi Zero; a dog triggers green
6. A background thread deletes saved images older than 24 hours at 2 AM daily
7. The terminal displays a live FPS/inference-time readout, last 5 detections, and top 5 classes in the past 24 hours

## Model files

| File | Purpose |
|------|---------|
| `yolov4-tiny.cfg` | YOLOv4-tiny architecture config |
| `yolov4-tiny.weights` | YOLOv4-tiny pre-trained weights (COCO, 80 classes) |
| `coco.names` | COCO class name list |
| `weights/` | Full YOLOv4 weights (unused — stored for reference) |

Weight files are excluded from version control (`.gitignore`) due to size. Download from the official YOLO release or use the copies on the device.

## Setup

### Prerequisites

- Python 3.6+ (tested on 3.6.9)
- OpenCV 4.x compiled from source with CUDA support (see Jetson setup guides)
- `numpy` matching your OpenCV build

```bash
pip install -r requirements.txt
```

### Run manually

```bash
cd /home/user/lab/stable
/home/user/new_project/bin/python detector.py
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

Edit the constants at the top of `detector.py`:

| Constant | Default | Description |
|----------|---------|-------------|
| `PI_HOST` | `10.0.0.85` | Pi Zero IP address |
| `PI_PORT` | `65432` | Pi Zero listener port |
| `BATCH_SIZE` | `2` | Frames to buffer before inference |
| `CONF_THRESHOLD` | `0.5` | Minimum detection confidence |
| `NMS_THRESHOLD` | `0.4` | NMS overlap threshold |
| `COMMAND_DELAY` | `1` | Min seconds between identical LED commands |
| `RETRY_INTERVAL` | `10` | Seconds before retrying Pi Zero connection |

## Output

- `output/` — annotated JPEG images of detection events (auto-purged after 24 h)
- `classification_log.db` — SQLite database of all detections

Both are excluded from version control.
