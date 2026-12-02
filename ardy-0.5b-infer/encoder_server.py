"""Persistent student-encoder HTTP service (loads the 0.5B model once).

Run in the LLM2Vec environment:

    python encoder_server.py --port 7871 --student-dir ../ardy-0.5b-model/student-final

POST /embed  {"texts": ["a person walks"]}  ->  {"vectors": [[...4096...]], "ms": 12.3}
GET  /health -> {"ok": true, "device": "cpu", "dim": 896}
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from llm2vec import LLM2Vec
from llm2vec.models import Qwen2BiModel
from transformers import AutoTokenizer

STATE = {
    "lock": threading.Lock(),
    "wrapper": None,
    "head": None,
    "device": "cpu",
    "hidden": 0,
    "onnx": None,
    "backend": "torch",
}


def load(student_dir: str, device: str, backend: str = "torch", onnx_model: str = None):
    if backend == "onnx":
        from onnx_encoder import OnnxStudentEncoder

        encoder = OnnxStudentEncoder(student_dir, onnx_model)
        encoder(["warmup"])
        STATE.update(onnx=encoder, device="cpu", hidden=896, backend="onnx")
        return encoder, None

    model = Qwen2BiModel.from_pretrained(
        student_dir,
        torch_dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        attn_implementation="eager",
    )
    tokenizer = AutoTokenizer.from_pretrained(student_dir)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    wrapper = LLM2Vec(model=model, tokenizer=tokenizer, pooling_mode="mean").to(device).eval()
    for param in wrapper.parameters():
        param.requires_grad = False

    head = torch.nn.Linear(wrapper.config.hidden_size, 4096, bias=False)
    head.load_state_dict(torch.load(f"{student_dir}/head.pt", map_location="cpu"))
    head = head.to(device).eval()

    STATE.update(
        wrapper=wrapper, head=head, device=device, hidden=wrapper.config.hidden_size, backend="torch"
    )
    with torch.no_grad():
        wrapper.encode(["warmup"], batch_size=1, show_progress_bar=False, device=device)
    return wrapper, head


def embed(texts):
    if STATE.get("onnx") is not None:
        with STATE["lock"]:
            vectors, _ = STATE["onnx"](texts)
        return vectors

    wrapper = STATE["wrapper"]
    head = STATE["head"]
    with STATE["lock"], torch.no_grad():
        pooled = wrapper.encode(texts, batch_size=8, show_progress_bar=False, device=STATE["device"])
        tensor = torch.as_tensor(np.asarray(pooled), dtype=torch.float32, device=STATE["device"])
        vectors = head(tensor).float().cpu().numpy()
    return vectors


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") == "/health":
            self._json({"ok": True, "device": STATE["device"], "dim": STATE["hidden"]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path.rstrip("/") != "/embed":
            self._json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            texts = [str(t).strip() for t in payload.get("texts", []) if str(t).strip()]
            if not texts:
                self._json({"error": "no texts"}, 400)
                return
            started = time.time()
            vectors = embed(texts)
            self._json(
                {
                    "vectors": vectors.tolist(),
                    "ms": round((time.time() - started) * 1000, 2),
                }
            )
        except Exception as error:  # noqa: BLE001
            self._json({"error": repr(error)}, 500)

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-dir", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7871)
    parser.add_argument("--device", default=None)
    parser.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    parser.add_argument("--onnx-model", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"loading student encoder on {device} ...", flush=True)
    load(args.student_dir, device, args.backend, args.onnx_model)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"encoder service on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
