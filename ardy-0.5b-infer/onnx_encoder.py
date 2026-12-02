"""ONNX Runtime student encoder (fp32 exact, optional int8)."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer

MARKER = "!@#$%^&*()"


class OnnxStudentEncoder:
    def __init__(self, student_dir: str, model_path: str = None, max_length: int = 128):
        self.dir = Path(student_dir)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.dir))
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.session = ort.InferenceSession(str(model_path or self.dir / "onnx" / "student_fp32.onnx"), providers=["CPUExecutionProvider"])
        self.marker_len = len(self.tokenizer(MARKER, add_special_tokens=False)["input_ids"])

        head = torch.nn.Linear(896, 4096, bias=False)
        head.load_state_dict(torch.load(str(self.dir / "head.pt"), map_location="cpu"))
        head.eval()
        self.head = head

    def __call__(self, texts):
        batch = self.tokenizer(
            [MARKER + t.strip() for t in texts],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        hidden = None
        seq_len = batch["input_ids"].shape[1]
        counts = [
            min(len(self.tokenizer(t.strip(), add_special_tokens=False)["input_ids"]), seq_len)
            for t in texts
        ]
        embed_mask = torch.zeros_like(batch["attention_mask"])
        for i, count in enumerate(counts):
            embed_mask[i, -count:] = 1

        outputs = self.session.run(
            None,
            {
                "input_ids": batch["input_ids"].numpy().astype(np.int64),
                "attention_mask": embed_mask.numpy().astype(np.int64),
            },
        )[0]
        hidden = torch.from_numpy(outputs)
        pooled = torch.stack([hidden[i, -c:, :].mean(dim=0) for i, c in enumerate(counts)])
        with torch.no_grad():
            return self.head(pooled).float().numpy(), pooled.numpy()
