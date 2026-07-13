# autodetector

Real-time object detection service running on an NVIDIA Jetson Nano. Uses YOLOv4-tiny with CUDA acceleration to classify objects from a camera feed, log detections to a SQLite database, and trigger LED effects on a connected Raspberry Pi Zero via TCP.

> **Tested on:** JetPack 4.6.x (L4T R32.7.5, kernel 4.9.337-tegra) and Raspbian GNU/Linux 11 Bullseye (kernel 6.1.21+). Behaviour on other OS versions or hardware is untested.

## Hardware

- NVIDIA Jetson Nano (inference host)
- USB or CSI camera on `/dev/video0`
- Raspberry Pi Zero at `10.0.0.85:65432` (LED controller)
- WS2812B LED strip (144 pixels) connected to GPIO 18 on the Pi Zero

## How it works

1. Frames are captured from the camera in a dedicated thread and buffered into a queue
2. Each frame is resized to 416×416 and run through YOLOv4-tiny on the CUDA backend
3. Detections above 50% confidence are NMS-filtered, drawn on the frame, and saved to `output/`
4. Each detection is logged to `classification_log.db` with class name, confidence, timestamp, and image path
5. A person detection triggers a red sparkle LED command to the Pi Zero; a dog triggers green
6. A background thread deletes saved images older than 24 hours at 2 AM daily
7. The terminal displays live backend (GPU/CPU), FPS, inference time, last 5 detections, and top 5 classes in the past 24 hours

## Event flow

```mermaid
flowchart TD
    CAM["/dev/video0\nCamera"] -->|raw frames| CT

    subgraph Jetson Nano
        CT["CaptureThread\n(dedicated thread)"]
        CT -->|"bounded Queue (4 frames)"| CTRL

        CTRL["Controller loop"]
        CTRL -->|"resize → 416×416"| YOLO

        YOLO["YOLOv4-tiny\nCUDA / GPU backend"]
        YOLO -->|raw boxes + scores| NMS

        NMS{"conf > 0.5\nNMS filter"}
        NMS -->|no detections| CTRL
        NMS -->|detections| ANNO

        ANNO["Annotate frame"]
        ANNO --> SAVE["Save JPEG\noutput/"]
        ANNO --> DB["Log to SQLite\nclassification_log.db"]
        ANNO --> CLS{"class?"}

        CLS -->|person| RSPARK["sparkle_red"]
        CLS -->|dog| GSPARK["sparkle_green"]
        CLS -->|other| CTRL

        CLEAN["Cleanup thread\n2 AM daily"]
        CLEAN -->|"delete images > 24 h"| SAVE
    end

    RSPARK -->|"TCP 10.0.0.85:65432"| SRV
    GSPARK -->|"TCP 10.0.0.85:65432"| SRV

    subgraph Pi Zero
        SRV["pi_led_server.py\n(per-connection thread)"]
        SRV --> ANIM["sparkle animation\n(animation thread)"]
        ANIM --> LED["WS2812B strip\n144 LEDs"]

        TCHECK["Timeout checker\nevery 0.5 s"]
        TCHECK -->|"idle > 5 s"| OFF["LEDs off"]
    end
```

## Repository layout

```
autodetector/
├── detector.py                  # Main detection service (Jetson Nano)
├── yolov4-tiny.cfg              # YOLOv4-tiny architecture config
├── yolov4-tiny.weights          # Pre-trained COCO weights (23 MB)
├── coco.names                   # COCO class names (80 classes)
├── requirements.txt
├── scripts/
│   └── build_opencv_cuda.sh     # Build OpenCV 4.5.5 with CUDA on Jetson Nano
└── led-controller/
    └── pi_led_server.py         # LED TCP server (Raspberry Pi Zero)
```

---

## Installation — Jetson Nano

> Tested on **JetPack 4.6.x (L4T R32.7.5)**. CUDA 10.2, cuDNN 8.2.1, and TensorRT are pre-installed by JetPack — do not install them manually.

### 1. Clone the repo

```bash
cd /home/user/lab
git clone git@github.com:enastvo/autodetector.git stable
cd stable
```

### 2. Create a virtualenv and install Python dependencies

```bash
python3 -m venv /home/user/new_project
/home/user/new_project/bin/pip install -r requirements.txt
```

### 3. Build OpenCV with CUDA

The pip-distributed OpenCV has no CUDA support on Jetson. Build from source:

```bash
# Takes ~3-4 hours — run in a screen or tmux session
bash scripts/build_opencv_cuda.sh
```

After the build completes, verify CUDA is available:

```bash
/home/user/new_project/bin/python -c "import cv2; print('CUDA devices:', cv2.cuda.getCudaEnabledDeviceCount())"
```

Expected output: `CUDA devices: 1`

### 4. Download model weights

`yolov4-tiny.weights` is tracked in git and will be present after cloning. If you need to download it separately:

```bash
# YOLOv4-tiny weights (~23 MB) — used by this service
wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights

# YOLOv4 full weights (~246 MB) — not used, reference only
wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights
```

### 5. Run manually

```bash
cd /home/user/lab/stable
/home/user/new_project/bin/python detector.py

# With custom options:
/home/user/new_project/bin/python detector.py \
    --conf 0.6 \
    --input-size 416 \
    --source 0 \
    --no-gpio
```

### 6. Install as a systemd service

Create `/etc/systemd/system/detector.service`:

```ini
[Unit]
Description=Starts custom computer vision program which interacts with other computers
After=network-online.target
Wants=network-online.target
Before=multi-user.target

[Service]
ExecStart=/home/user/new_project/bin/python /home/user/lab/stable/detector.py
WorkingDirectory=/home/user/lab/stable/
Restart=always
User=user
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
```

Then enable and start it:

```bash
sudo systemctl daemon-reload
sudo systemctl enable detector.service
sudo systemctl start detector.service
```

---

## Installation — Raspberry Pi Zero (LED controller)

> Tested on **Raspbian GNU/Linux 11 (Bullseye)**. The LED server controls a WS2812B strip via GPIO 18 using the Adafruit NeoPixel library.

### 1. Install dependencies

```bash
sudo pip3 install adafruit-circuitpython-neopixel
```

### 2. Deploy the server script

Copy `led-controller/pi_led_server.py` from this repo to the Pi Zero:

```bash
sudo cp pi_led_server.py /usr/local/bin/pi_led_server.py
```

### 3. Run manually

```bash
sudo python3 /usr/local/bin/pi_led_server.py

# With custom options:
sudo python3 /usr/local/bin/pi_led_server.py \
    --pixels 144 \
    --brightness 0.5 \
    --port 65432 \
    --timeout 5
```

### 4. Install as a systemd service

Create `/etc/systemd/system/led-control.service`:

```ini
[Unit]
Description=LED Control Server for WS2812B Strip
After=network.target

[Service]
ExecStart=/usr/bin/python3 /usr/local/bin/pi_led_server.py
WorkingDirectory=/usr/local/bin/
StandardOutput=inherit
StandardError=inherit
Restart=always
User=root
Group=root

[Install]
WantedBy=multi-user.target
```

Then enable and start it:

```bash
sudo systemctl daemon-reload
sudo systemctl enable led-control.service
sudo systemctl start led-control.service
```

---

## GPU acceleration (Jetson Nano)

At startup, `detector.py` checks for a CUDA-enabled OpenCV build and logs the active backend:

```
Inference backend: GPU (CUDA) | Input size: 416px
```

If it logs `running on CPU`, rebuild OpenCV using `scripts/build_opencv_cuda.sh`. The pip-distributed OpenCV does not include CUDA support on Jetson.

---

## Configuration — detector.py

All settings are CLI flags — no source edits needed:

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

## Configuration — pi_led_server.py

| Flag | Default | Description |
|------|---------|-------------|
| `--pixels` | `144` | Number of LEDs in strip |
| `--brightness` | `0.5` | LED brightness (0.0–1.0) |
| `--port` | `65432` | TCP port to listen on |
| `--timeout` | `5` | Idle seconds before LEDs turn off |
| `--min-lit` | `0.33` | Min fraction of LEDs lit during sparkle |

---

## Service management

```bash
# Jetson Nano
sudo systemctl status detector.service
sudo systemctl restart detector.service
journalctl -u detector.service -f

# Pi Zero
sudo systemctl status led-control.service
sudo systemctl restart led-control.service
journalctl -u led-control.service -f
```

## Output

- `output/` — annotated JPEG images of detection events (auto-purged after 24 h)
- `classification_log.db` — SQLite database of all detections

Both are excluded from version control.
