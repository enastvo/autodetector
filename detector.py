import cv2
import numpy as np
import time
import sqlite3
import logging
import os
import socket
import signal
import sys
import subprocess
import argparse
from datetime import datetime, timedelta
from threading import Thread, Event
from queue import Queue, Empty

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
log = logging.getLogger(__name__)

COMMAND_DELAY = 1
RETRY_INTERVAL = 10


def parse_args():
    p = argparse.ArgumentParser(description='YOLOv4-tiny real-time object detector')
    p.add_argument('--cfg',        default='yolov4-tiny.cfg',        help='YOLO config file')
    p.add_argument('--weights',    default='yolov4-tiny.weights',     help='YOLO weights file')
    p.add_argument('--names',      default='coco.names',              help='Class names file')
    p.add_argument('--source',     type=int, default=0,               help='Camera device index')
    p.add_argument('--output-dir', default='./output',                help='Detection image directory')
    p.add_argument('--db',         default='./classification_log.db', help='SQLite database path')
    p.add_argument('--conf',       type=float, default=0.5,           help='Detection confidence threshold')
    p.add_argument('--nms',        type=float, default=0.4,           help='NMS overlap threshold')
    p.add_argument('--input-size', type=int, default=416,             help='Model input resolution')
    p.add_argument('--batch-size', type=int, default=2,               help='Inference batch size')
    p.add_argument('--pi-host',    default='10.0.0.85',               help='Pi Zero IP address')
    p.add_argument('--pi-port',    type=int, default=65432,           help='Pi Zero TCP port')
    p.add_argument('--no-gpio',    action='store_true',               help='Disable Pi Zero LED control')
    return p.parse_args()


def _check_cuda():
    count = cv2.cuda.getCudaEnabledDeviceCount()
    if count > 0:
        log.info(f"CUDA available ({count} device(s)) — GPU backend active")
        return True
    log.warning(
        "CUDA not available in this OpenCV build — running on CPU. "
        "See scripts/build_opencv_cuda.sh to enable GPU acceleration."
    )
    return False


def _image_deletion_loop(output_dir):
    while True:
        now = datetime.now()
        next_run = now.replace(hour=2, minute=0, second=0, microsecond=0)
        if next_run <= now:
            next_run += timedelta(days=1)
        time.sleep((next_run - now).total_seconds())

        log.info("Purging detection images older than 24 hours...")
        cutoff = time.time() - 86400
        for filename in os.listdir(output_dir):
            path = os.path.join(output_dir, filename)
            if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                os.remove(path)
                log.debug(f"Deleted {path}")


class CaptureThread:
    """Reads camera frames in a dedicated thread into a bounded queue.

    If inference is slower than capture, the oldest frame is dropped to keep
    detections current rather than accumulating latency.
    """
    QUEUE_CAPACITY = 4

    def __init__(self, source, stop_event):
        self.source = source
        self.stop_event = stop_event
        self.queue = Queue(maxsize=self.QUEUE_CAPACITY)
        self.cap = self._open()

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video source: {self.source}")
        return cap

    def run(self):
        while not self.stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                log.warning("Camera read failed — attempting reconnect...")
                self._reconnect()
                continue
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except Empty:
                    pass
            self.queue.put(frame)
        self.cap.release()

    def _reconnect(self):
        self.cap.release()
        for attempt in range(1, 6):
            delay = 2 ** attempt
            log.warning(f"Reconnect attempt {attempt}/5 in {delay}s...")
            time.sleep(delay)
            self.cap = cv2.VideoCapture(self.source)
            if self.cap.isOpened():
                log.info("Camera reconnected.")
                return
        log.error("Camera reconnection failed after 5 attempts — stopping.")
        self.stop_event.set()


class YOLODetector:
    def __init__(self, cfg, weights, names, input_size, conf_thresh, nms_thresh):
        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh

        log.info(f"Loading model: {weights}")
        self.net = cv2.dnn.readNet(weights, cfg)

        self.cuda = _check_cuda()
        if self.cuda:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        else:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]

        with open(names) as f:
            self.classes = [line.strip() for line in f]

        log.info(f"Loaded {len(self.classes)} classes")

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255.0, (self.input_size, self.input_size), swapRB=True, crop=False
        )
        self.net.setInput(blob)
        return self.net.forward(self.output_layers)

    def parse_detections(self, outs, frame):
        height, width = frame.shape[:2]
        class_ids, confidences, boxes = [], [], []

        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence > self.conf_thresh:
                    cx = int(detection[0] * width)
                    cy = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    boxes.append([cx - w // 2, cy - h // 2, w, h])
                    confidences.append(confidence)
                    class_ids.append(class_id)

        results = []
        if boxes:
            indexes = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_thresh, self.nms_thresh)
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                label = self.classes[class_ids[i]]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                results.append((label, confidences[i]))
        return results


class DatabaseHandler:
    def __init__(self, db_path):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute('''CREATE TABLE IF NOT EXISTS classifications (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            class_name TEXT,
            confidence REAL,
            timestamp  TEXT,
            filepath   TEXT)''')
        self.conn.commit()

    def log_classification(self, class_name, confidence, filepath):
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.conn.execute(
            'INSERT INTO classifications (class_name, confidence, timestamp, filepath) VALUES (?,?,?,?)',
            (class_name, confidence, ts, filepath))
        self.conn.commit()

    def get_top_classifications(self, n=5):
        return self.conn.execute('''
            SELECT class_name, COUNT(*) AS cnt
            FROM classifications
            WHERE timestamp >= datetime('now', '-1 day')
            GROUP BY class_name
            ORDER BY cnt DESC
            LIMIT ?''', (n,)).fetchall()

    def close(self):
        self.conn.close()


class GPIOHandler:
    _LED_COMMANDS = {
        'person': 'sparkle_red',
        'dog':    'sparkle_green',
    }

    def __init__(self, pi_host, pi_port):
        self.pi_host = pi_host
        self.pi_port = pi_port
        self.last_command_time = {}
        self.pi_available = self._ping()
        if not self.pi_available:
            log.warning(f"Pi Zero not reachable at {pi_host}:{pi_port} — LED control disabled")

    def _ping(self):
        try:
            return subprocess.run(
                ['ping', '-c', '1', '-W', '1', self.pi_host],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            ).returncode == 0
        except Exception as e:
            log.warning(f"Pi Zero ping error: {e}")
            return False

    def send_command(self, command):
        if not self.pi_available:
            return
        now = time.time()
        if now - self.last_command_time.get(command, 0) < COMMAND_DELAY:
            return
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(2)
                s.connect((self.pi_host, self.pi_port))
                s.sendall(command.encode())
            self.last_command_time[command] = now
        except OSError as e:
            log.warning(f"Pi Zero command failed ({e}) — retrying in {RETRY_INTERVAL}s")
            self.pi_available = False
            Thread(target=self._retry, daemon=True).start()

    def _retry(self):
        time.sleep(RETRY_INTERVAL)
        self.pi_available = self._ping()
        if self.pi_available:
            log.info("Pi Zero reconnected.")

    def trigger_led(self, class_name):
        cmd = self._LED_COMMANDS.get(class_name)
        if cmd:
            self.send_command(cmd)

    def off(self):
        self.send_command('off')


class Controller:
    def __init__(self, detector, database, gpio, capture, output_dir, batch_size, stop_event):
        self.detector = detector
        self.database = database
        self.gpio = gpio
        self.capture = capture
        self.output_dir = output_dir
        self.batch_size = batch_size
        self.stop_event = stop_event
        self.recent = []
        self.frame_buffer = []
        self.inference_times = []

    def _save_frame(self, frame):
        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        path = os.path.join(self.output_dir, f'detected_{ts}.jpg')
        cv2.imwrite(path, frame)
        return path

    def run(self):
        backend = "GPU (CUDA)" if self.detector.cuda else "CPU"
        log.info(f"Inference backend: {backend} | Input size: {self.detector.input_size}px")

        while not self.stop_event.is_set():
            try:
                frame = self.capture.queue.get(timeout=1.0)
            except Empty:
                continue

            self.frame_buffer.append(
                cv2.resize(frame, (self.detector.input_size, self.detector.input_size))
            )

            if len(self.frame_buffer) < self.batch_size:
                continue

            batch = self.frame_buffer[:]
            self.frame_buffer.clear()

            for buf_frame in batch:
                t0 = time.time()
                outs = self.detector.detect(buf_frame)
                detections = self.detector.parse_detections(outs, buf_frame)
                self.inference_times.append(time.time() - t0)

                if detections:
                    filepath = self._save_frame(buf_frame)
                    for class_name, confidence in detections:
                        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        self.recent.append((class_name, ts))
                        self.database.log_classification(class_name, confidence, filepath)
                        if self.gpio:
                            self.gpio.trigger_led(class_name)
                        log.info(f"{class_name} ({confidence:.0%})")

            self.recent = self.recent[-5:]
            self.inference_times = self.inference_times[-100:]

            avg_ms = (sum(self.inference_times) / len(self.inference_times)) * 1000
            avg_fps = 1000 / avg_ms if avg_ms > 0 else 0
            top = self.database.get_top_classifications()

            print('\033[H\033[J', end='')
            print(f'Backend: {backend}  |  FPS: {avg_fps:.1f}  |  Inference: {avg_ms:.0f} ms')
            print('Last 5 detections:')
            for name, ts in self.recent:
                print(f'  {ts}: {name}')
            print('Top 5 (last 24 h):')
            for name, count in top:
                print(f'  {name}: {count}')

    def shutdown(self):
        log.info("Shutting down...")
        self.database.close()
        if self.gpio:
            self.gpio.off()
        log.info("Shutdown complete.")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    stop_event = Event()

    detector = YOLODetector(
        args.cfg, args.weights, args.names,
        args.input_size, args.conf, args.nms
    )
    database = DatabaseHandler(args.db)
    gpio = None if args.no_gpio else GPIOHandler(args.pi_host, args.pi_port)
    capture = CaptureThread(args.source, stop_event)
    controller = Controller(detector, database, gpio, capture, args.output_dir, args.batch_size, stop_event)

    def _signal_handler(sig, frame):
        log.info(f"Signal received — shutting down...")
        stop_event.set()
        controller.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    Thread(target=_image_deletion_loop, args=(args.output_dir,), daemon=True).start()
    Thread(target=capture.run, daemon=True).start()

    controller.run()


if __name__ == '__main__':
    main()
