"""Compare torch vs ONNX (fp32/int8) student embeddings on a few prompts."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from llm2vec.models import Qwen2BiModel
from transformers import AutoTokenizer

STUDENT = Path(r"E:\360Downloads\SeedData\repos\ardy-0.5b-model\student-final")
MARKER = "!@#$%^&*()"
MAX_LEN = 128

texts = [
    "a person walks forward and stops",
    "a person sits down on a chair",
    "a person waves with their right hand",
    "a person picks up an object from the ground",
]

tokenizer = AutoTokenizer.from_pretrained(str(STUDENT))
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"
batch = tokenizer([MARKER + t for t in texts], return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN)
marker_len = len(tokenizer(MARKER, add_special_tokens=False)["input_ids"])
counts = [int(batch["attention_mask"][i].sum()) - marker_len for i in range(len(texts))]


def pool(hidden):
    hidden = torch.from_numpy(hidden) if isinstance(hidden, np.ndarray) else hidden
    return torch.stack([hidden[i, -c:, :].mean(dim=0) for i, c in enumerate(counts)])


model = Qwen2BiModel.from_pretrained(str(STUDENT), torch_dtype=torch.float32, attn_implementation="eager").eval()
with torch.no_grad():
    ref = pool(model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state)

head = torch.nn.Linear(896, 4096, bias=False)
head.load_state_dict(torch.load(str(STUDENT / "head.pt"), map_location="cpu"))
head.eval()

for name in ("student_fp32.onnx", "student_int8.onnx"):
    session = ort.InferenceSession(str(STUDENT / "onnx" / name), providers=["CPUExecutionProvider"])
    out = session.run(
        None,
        {
            "input_ids": batch["input_ids"].numpy().astype(np.int64),
            "attention_mask": batch["attention_mask"].numpy().astype(np.int64),
        },
    )[0]
    hidden_cos = torch.nn.functional.cosine_similarity(ref.flatten(1), pool(out).flatten(1), dim=-1)
    with torch.no_grad():
        a = head(ref)
        b = head(pool(out))
        vec_cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    print(name, "hidden cos", [round(float(x), 5) for x in hidden_cos], "vector cos", [round(float(x), 5) for x in vec_cos])
