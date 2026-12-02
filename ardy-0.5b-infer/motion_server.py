"""Serve text-to-SOMA77 inference to a separate playback client."""

import argparse
import hmac
import io
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROTOCOL = "ardy-motion/1"


class MotionHandler(BaseHTTPRequestHandler):
    motion_content_type = "application/octet-stream"

    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def send_data(self, code, data, content_type, metadata=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if metadata is not None:
            self.send_header("X-ARDY-Metadata", json.dumps(metadata, ensure_ascii=True))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, code, payload):
        self.send_data(code, json.dumps(payload).encode("utf-8"), "application/json")

    def authorized(self):
        token = self.server.token
        supplied = self.headers.get("Authorization", "").encode("utf-8")
        if not token or hmac.compare_digest(supplied, b"Bearer " + token):
            return True
        self.send_json(401, {"error": "invalid bearer token"})
        return False

    def do_GET(self):
        if not self.authorized():
            return
        if self.path == "/health":
            self.send_json(200, {"protocol": PROTOCOL, "ready": True})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/generate":
            self.send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                raise ValueError
            text = payload["text"].strip()
            duration = float(payload.get("duration", 4.0))
            seed = int(payload.get("seed", 0))
            steps = int(payload.get("steps", 10))
            if not text or not 1 <= duration <= 10 or not 1 <= steps <= 50 or not 0 <= seed < 2**32:
                raise ValueError
        except (ValueError, TypeError, OSError, OverflowError):
            self.send_json(400, {"error": "provide text, duration (1–10), steps (1–50) and a uint32 seed"})
            return

        if not self.server.generation_lock.acquire(blocking=False):
            self.send_json(409, {"error": "generator is busy"})
            return
        try:
            data, metadata = self.server.generate(text, duration, seed, steps)
        except Exception as exc:
            self.log_error("generation failed: %s: %s", type(exc).__name__, exc)
            self.send_json(500, {"error": "motion generation failed; check the inference server log"})
            return
        finally:
            self.server.generation_lock.release()
        self.send_data(200, data, self.motion_content_type, metadata)


class MotionServer(ThreadingHTTPServer):
    handler = MotionHandler

    def __init__(self, address, generate, token=""):
        super().__init__(address, self.handler)
        self.generate = generate
        self.token = token.encode("utf-8")
        self.generation_lock = threading.Lock()


def motion_generator(model=None, checkpoints_dir=None):
    """Load ARDY and return a callable that generates raw motion and metadata."""
    import sys

    import config

    sys.path.append(str(config.ARDY_REPO))
    from pipeline import ArdyStudentGenerator, generate_clip

    print("[motion] loading ARDY model", flush=True)
    generator = ArdyStudentGenerator(model, checkpoints_dir)

    def generate(text, duration, seed, steps):
        with tempfile.TemporaryDirectory(prefix="ardy-vectors-") as work:
            arrays, encoder, timings = generate_clip(
                text, duration, seed, steps, Path(work) / "vectors.npz", generator
            )
        return arrays, {
            "frames": int(arrays["posed_joints"].shape[-3]),
            "encoder": encoder,
            "timings": timings,
        }

    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7880)
    parser.add_argument("--model")
    parser.add_argument("--checkpoints-dir", type=Path)
    args = parser.parse_args()
    token = os.environ.get("ARDY_MOTION_TOKEN", "")
    if args.host not in ("localhost", "127.0.0.1") and not token:
        parser.error("set ARDY_MOTION_TOKEN before binding outside loopback")

    import numpy as np

    generate_motion = motion_generator(args.model, args.checkpoints_dir)

    def generate(text, duration, seed, steps):
        arrays, metadata = generate_motion(text, duration, seed, steps)
        if any(array.dtype.hasobject for array in arrays.values()):
            raise ValueError("motion arrays cannot contain Python objects")
        data = io.BytesIO()
        np.savez_compressed(data, **arrays)
        return data.getvalue(), metadata

    with MotionServer((args.host, args.port), generate, token) as server:
        host, port = server.server_address[:2]
        print(f"[motion] ready on http://{host}:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
