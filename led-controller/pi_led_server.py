import argparse
import logging
import random
import signal
import socket
import sys
import threading
import time

import board
import neopixel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="WS2812B LED control server")
    p.add_argument("--pixels", type=int, default=144, help="Number of LEDs in strip")
    p.add_argument("--brightness", type=float, default=0.5, help="LED brightness 0.0-1.0")
    p.add_argument("--port", type=int, default=65432, help="TCP port to listen on")
    p.add_argument("--timeout", type=float, default=5.0,
                   help="Idle seconds before LEDs turn off (default: 5)")
    p.add_argument("--min-lit", type=float, default=0.33,
                   help="Min fraction of LEDs lit during sparkle (default: 0.33)")
    return p.parse_args()


class LEDController:
    def __init__(self, num_pixels, brightness, timeout, min_lit):
        self.pixels = neopixel.NeoPixel(
            board.D18, num_pixels, brightness=brightness, auto_write=False
        )
        self.num_pixels = num_pixels
        self.timeout = timeout
        self.min_lit = min_lit

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._anim_thread = None
        self._last_cmd = time.monotonic()
        self._last_cmd_lock = threading.Lock()

    def dispatch(self, command):
        with self._last_cmd_lock:
            self._last_cmd = time.monotonic()

        with self._lock:
            self._cancel()
            handlers = {
                "sparkle_red":       lambda: self._sparkle((255, 0, 0), 0.45),
                "sparkle_green":     lambda: self._sparkle((0, 255, 0), 0.45),
                "sparkle_red_green": self._sparkle_red_green,
                "off":               self._off,
            }
            fn = handlers.get(command)
            if fn is None:
                log.warning("Unknown command: %s", command)
                return
            if command == "off":
                fn()
                return
            self._anim_thread = threading.Thread(target=fn, daemon=True)
            self._anim_thread.start()

    def _cancel(self):
        self._stop.set()
        if self._anim_thread and self._anim_thread.is_alive():
            self._anim_thread.join(timeout=1.0)
        self._stop.clear()

    def _sparkle(self, color, duration):
        num_lit = max(int(self.num_pixels * self.min_lit), 1)
        end_time = time.monotonic() + duration
        while time.monotonic() < end_time and not self._stop.is_set():
            self.pixels.fill((0, 0, 0))
            for _ in range(num_lit):
                self.pixels[random.randint(0, self.num_pixels - 1)] = color
            self.pixels.show()
            time.sleep(0.05)
        self.pixels.fill((0, 0, 0))
        self.pixels.show()

    def _sparkle_red_green(self):
        for color in [(255, 0, 0), (0, 255, 0)] * 5:
            if self._stop.is_set():
                break
            self._sparkle(color, 0.45)

    def _off(self):
        self.pixels.fill((0, 0, 0))
        self.pixels.show()

    def timeout_checker(self):
        while True:
            time.sleep(0.5)
            with self._last_cmd_lock:
                elapsed = time.monotonic() - self._last_cmd
            if elapsed > self.timeout:
                with self._lock:
                    if self._anim_thread and self._anim_thread.is_alive():
                        log.info("Idle timeout — turning off LEDs")
                        self._cancel()
                        self._off()

    def shutdown(self):
        log.info("Shutting down LED control server")
        with self._lock:
            self._cancel()
            self._off()


def _handle_conn(conn, addr, controller):
    with conn:
        log.info("Connected by %s", addr)
        data = conn.recv(1024).decode("utf-8").strip()
        if data:
            log.info("Command: %s", data)
            controller.dispatch(data)


def main():
    args = parse_args()
    controller = LEDController(
        num_pixels=args.pixels,
        brightness=args.brightness,
        timeout=args.timeout,
        min_lit=args.min_lit,
    )

    def _sig(sig, frame):
        controller.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    threading.Thread(target=controller.timeout_checker, daemon=True).start()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", args.port))
        srv.listen()
        log.info("LED server listening on port %d (%d pixels, idle timeout %.0fs)",
                 args.port, args.num_pixels, args.timeout)
        while True:
            conn, addr = srv.accept()
            threading.Thread(
                target=_handle_conn, args=(conn, addr, controller), daemon=True
            ).start()


if __name__ == "__main__":
    main()
