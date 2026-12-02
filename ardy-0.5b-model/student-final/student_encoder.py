"""ARDY-compatible student text encoder (LLM2Vec Qwen2.5-0.5B + 4096-d head).

Requires: transformers==4.44.2, llm2vec==0.2.3, torch>=2.4.
Returns (B, 1, 4096) float16/bfloat16 tensor and lengths=[1]*B, matching ARDY's
LLM2VecEncoder interface.
"""

import torch
import torch.nn as nn
from llm2vec import LLM2Vec


class StudentTextEncoder:
    def __init__(self, ckpt_dir: str, dim: int = 4096, dtype: str = "bfloat16", device: str = "auto"):
        self.dtype = getattr(torch, dtype)
        self.llm = LLM2Vec.from_pretrained(
            base_model_name_or_path=ckpt_dir,
            peft_model_name_or_path=None,
            torch_dtype=self.dtype,
        )
        self.llm.eval()
        for param in self.llm.parameters():
            param.requires_grad = False

        hidden = self.llm.config.hidden_size
        self.head = nn.Linear(hidden, dim, bias=False)
        self.head.load_state_dict(torch.load(f"{ckpt_dir}/head.pt", map_location="cpu"))
        self.head.eval()

        self.device = "cuda" if (device == "auto" and torch.cuda.is_available()) else device
        self.llm = self.llm.to(self.device)
        self.head = self.head.to(self.device)

    @torch.no_grad()
    def __call__(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        vectors = self.llm.encode(
            texts, batch_size=1, show_progress_bar=False, device=self.device
        )
        tensor = torch.as_tensor(vectors, device=self.device, dtype=torch.float32)
        z = self.head(tensor).to(self.dtype)[:, None]
        return z, [1] * len(texts)
