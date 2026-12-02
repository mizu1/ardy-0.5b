"""Local browser studio for retargeting generated SOMA77 motion to VRM."""

import json
import mimetypes
import os
from pathlib import Path
from urllib.parse import urlsplit

from motion_server import MotionHandler, MotionServer, motion_generator

REPO = Path(__file__).resolve().parent
VIEWER = REPO / "viewer"


def encode_clip(arrays):
    """Pack SOMA world-space rotations (XYZW) and pelvis positions for playback."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    rotations = arrays["global_rot_mats"]
    joints = arrays["posed_joints"]
    if rotations.shape[-3:] != (77, 3, 3) or joints.shape[-2:] != (77, 3):
        raise ValueError("VRM Studio requires SOMA77 motion")
    hips = joints.reshape(-1, 77, 3)[:, 0]
    quaternions = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat()
    return {
        "text": str(arrays["text"].item()),
        "fps": float(arrays["fps"]),
        "frames": len(hips),
        "rotations": quaternions.round(5).ravel().tolist(),
        "hips": hips.astype(np.float64).round(5).ravel().tolist(),
    }


class StudioHandler(MotionHandler):
    motion_content_type = "application/json"

    def local_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def do_GET(self):
        if not self.local_host():
            self.send_json(403, {"error": "open the studio on localhost"})
            return
        path = urlsplit(self.path).path
        if path == "/health":
            super().do_GET()
            return
        if path == "/assets/soma77_parents.json":
            file = REPO / "assets" / "soma77_parents.json"
        else:
            file = (VIEWER / (path.lstrip("/") or "index.html")).resolve()
            if not file.is_relative_to(VIEWER):
                self.send_json(404, {"error": "not found"})
                return
        if not file.is_file():
            self.send_json(404, {"error": "not found"})
            return
        mime = mimetypes.guess_type(file)[0] or "application/octet-stream"
        if file.suffix == ".js":
            mime = "text/javascript"
        self.send_data(200, file.read_bytes(), mime)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self.local_host() or (origin and origin != "http://" + self.headers["Host"]):
            self.send_json(403, {"error": "open the studio on localhost"})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "expected application/json"})
            return
        super().do_POST()


class StudioServer(MotionServer):
    handler = StudioHandler


def main():
    generator = None

    def generate(text, duration, seed, steps):
        nonlocal generator
        if generator is None:
            generator = motion_generator()
        arrays, metadata = generator(text, duration, seed, steps)
        return json.dumps(encode_clip(arrays), separators=(",", ":"), allow_nan=False).encode(), metadata

    port = int(os.environ.get("APP_PORT", "7860"))
    with StudioServer(("127.0.0.1", port), generate) as server:
        print(f"ARDY VRM Studio · http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
