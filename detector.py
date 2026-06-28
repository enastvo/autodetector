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
from datetime import datetime, timedelta
from threading import Thread

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
log = logging.getLogger(__name__)

PI_HOST = '10.0.0.85'
PI_PORT = 65432
COMMAND_DELAY = 1
RETRY_INTERVAL = 10
BATCH_SIZE = 2
CONF_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4


def _image_deletion_loop(output_dir):
    while True:
        now = datetime.now()
        next_run = now.replace(hour=2, minute=0, second=0, microsecond=0)
        if next_run <= now:
            next_run += timedelta(days=1)
        time.sleep((next_run - now).total_seconds())

        log.info("Deleting images older than 24 hours...")
        cutoff = time.time() - 86400
        for filename in os.listdir(output_dir):
            path = os.path.join(output_dir, filename)
            if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                os.remove(path)
                log.info(f"Deleted {path}")


class YOLODetector:
    def __init__(self, cfg, weights, names, video_source=0):
        log.info("Loading YOLO model...")
        self.net = cv2.dnn.readNet(weights, cfg)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]

        with open(names) as f:
            self.classes = [line.strip() for line in f]

        self.cap = cv2.VideoCapture(video_source)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video source: {video_source}")

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), swapRB=True, crop=False)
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
                if confidence > CONF_THRESHOLD:
                    cx = int(detection[0] * width)
                    cy = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    boxes.append([cx - w // 2, cy - h // 2, w, h])
                    confidences.append(confidence)
                    class_ids.append(class_id)

        results = []
        if boxes:
            indexes = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD)
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                label = self.classes[class_ids[i]]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                results.append((label, confidences[i]))

        return results

    def release(self):
        self.cap.release()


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

    def __init__(self):
        self.last_command_time = {}
        self.pi_available = self._ping()

    def _ping(self):
        try:
            return subprocess.run(
                ['ping', '-c', '1', '-W', '1', PI_HOST],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            ).returncode == 0
        except Exception as e:
            log.warning(f"Pi Zero ping failed: {e}")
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
                s.connect((PI_HOST, PI_PORT))
                s.sendall(command.encode())
            self.last_command_time[command] = now
        except OSError as e:
            log.warning(f"Pi Zero unreachable ({e}). Retrying in {RETRY_INTERVAL}s")
            self.pi_available = False
            Thread(target=self._retry, daemon=True).start()

    def _retry(self):
        time.sleep(RETRY_INTERVAL)
        self.pi_available = self._ping()
        if self.pi_available:
            log.info("Pi Zero reconnected.")

    def trigger_led(self, class_name):
        command = self._LED_COMMANDS.get(class_name)
        if command:
            self.send_command(command)

    def off(self):
        self.send_command('off')


class Controller:
    def __init__(self, detector, database, gpio, output_dir):
        self.detector = detector
        self.database = database
        self.gpio = gpio
        self.output_dir = output_dir
        self.recent = []
        self.frame_buffer = []
        self.inference_times = []

    def _save_frame(self, frame):
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        path = os.path.join(self.output_dir, f'detected_{ts}.jpg')
        cv2.imwrite(path, frame)
        return path

    def run(self):
        while True:
            ret, frame = self.detector.cap.read()
            if not ret:
                log.error("Failed to read frame — camera disconnected?")
                break

            self.frame_buffer.append(cv2.resize(frame, (416, 416)))

            if len(self.frame_buffer) < BATCH_SIZE:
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
                        self.gpio.trigger_led(class_name)
                        log.info(f"{class_name} ({confidence:.0%})")

            self.recent = self.recent[-5:]
            self.inference_times = self.inference_times[-100:]

            avg_ms = (sum(self.inference_times) / len(self.inference_times)) * 1000
            avg_fps = 1000 / avg_ms if avg_ms > 0 else 0
            top = self.database.get_top_classifications()

            print('\033[H\033[J', end='')
            print(f'FPS: {avg_fps:.2f} | Avg Inference: {avg_ms:.1f} ms')
            print('Last 5 detections:')
            for name, ts in self.recent:
                print(f'  {ts}: {name}')
            print('Top 5 (last 24 h):')
            for name, count in top:
                print(f'  {name}: {count}')

    def shutdown(self):
        self.detector.release()
        self.database.close()
        self.gpio.off()
        log.info("Shutdown complete.")


def main():
    output_dir = './output'
    os.makedirs(output_dir, exist_ok=True)

    detector = YOLODetector('yolov4-tiny.cfg', 'yolov4-tiny.weights', 'coco.names')
    database = DatabaseHandler('./classification_log.db')
    gpio = GPIOHandler()
    controller = Controller(detector, database, gpio, output_dir)

    def _signal_handler(sig, frame):
        controller.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    Thread(target=_image_deletion_loop, args=(output_dir,), daemon=True).start()
    controller.run()


if __name__ == '__main__':
    main()
