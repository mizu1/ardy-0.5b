"""Runtime text encoder for ARDY: receives 4096-d vectors computed by encode_text.py."""

import numpy as np
import torch


class RuntimeTextEncoder:
    def __init__(self, dim=4096, dtype="bfloat16", device="auto"):
        self.dim = dim
        self.dtype = getattr(torch, dtype)
        self.device = "cuda" if (device == "auto" and torch.cuda.is_available()) else device
        self._map = {}

    def set_vectors(self, texts, vectors):
        self._map = {str(t).strip(): np.asarray(v, dtype=np.float32) for t, v in zip(texts, vectors)}
        return self

    def __call__(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        missing = [t for t in texts if t.strip() not in self._map]
        if missing:
            raise KeyError(f"no student embedding for prompt(s): {missing[:2]}")
        vectors = np.stack([self._map[t.strip()] for t in texts])
        z = torch.as_tensor(vectors, dtype=self.dtype, device=self.device)[:, None]
        return z, [1] * len(texts)

    def to(self, device=None, dtype=None):
        if device is not None:
            self.device = device
        if dtype is not None:
            self.dtype = dtype
        return self

    def eval(self):
        return self
