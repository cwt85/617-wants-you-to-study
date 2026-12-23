"""MJPEG 串流：每張到齊就能用，不等下一張。"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from vision.sources.mjpeg import MjpegSource


def test_frame_is_available_before_the_next_one_arrives():
    image = np.random.default_rng(0).integers(0, 255, (240, 320, 3), np.uint8)
    jpg = cv2.imencode(".jpg", image)[1].tobytes()
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(jpg)
            release.wait(5)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    source = MjpegSource(f"http://127.0.0.1:{server.server_port}/", target_fps=100)
    source.start()
    try:
        started = time.time()
        frame = source.read(timeout=3)
        assert frame is not None and time.time() - started < 2
        assert source.peek_newer(frame.timestamp - 1).timestamp == frame.timestamp
        assert source.peek_newer(frame.timestamp, timeout=0.05) is None
    finally:
        release.set()
        source.stop()
        server.shutdown()
