"""Export the 0.5B student encoder to ONNX and quantize (int8 dynamic).

Run in the LLM2Vec environment:

    python export_onnx.py --student-dir ../ardy-0.5b-model/student-final --out-dir ../ardy-0.5b-model/student-final/onnx
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from llm2vec.models import Qwen2BiModel
from transformers import AutoTokenizer

MARKER = "!@#$%^&*()"


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def encode_torch(wrapper, tokenizer, texts, max_length):
    batch = tokenizer([MARKER + t for t in texts], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    with torch.no_grad():
        hidden = wrapper(batch["input_ids"], batch["attention_mask"])
    counts = [
        int(batch["attention_mask"][i].sum()) - len(tokenizer(MARKER, add_special_tokens=False)["input_ids"])
        for i in range(len(texts))
    ]
    pooled = torch.stack([hidden[i, -count:, :].mean(dim=0) for i, count in enumerate(counts)])
    return pooled


def encode_onnx(session, tokenizer, texts, max_length):
    batch = tokenizer([MARKER + t for t in texts], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    outputs = session.run(
        None,
        {
            "input_ids": batch["input_ids"].numpy().astype(np.int64),
            "attention_mask": batch["attention_mask"].numpy().astype(np.int64),
        },
    )[0]
    hidden = torch.from_numpy(outputs)
    marker_len = len(tokenizer(MARKER, add_special_tokens=False)["input_ids"])
    counts = [int(batch["attention_mask"][i].sum()) - marker_len for i in range(len(texts))]
    pooled = torch.stack([hidden[i, -count:, :].mean(dim=0) for i, count in enumerate(counts)])
    return pooled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-dir", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--skip-fp32", action="store_true")
    args = parser.parse_args()

    student = Path(args.student_dir)
    out_dir = Path(args.out_dir) if args.out_dir else student / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "student_fp32.onnx"
    int8_path = out_dir / "student_int8.onnx"

    tokenizer = AutoTokenizer.from_pretrained(str(student))
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if not args.skip_fp32 or not fp32_path.exists():
        model = Qwen2BiModel.from_pretrained(
            str(student), torch_dtype=torch.float32, attn_implementation="eager"
        ).eval()
        wrapper = Wrapper(model).eval()
        batch = tokenizer([MARKER + "a person walks forward"], return_tensors="pt")
        torch.onnx.export(
            wrapper,
            (batch["input_ids"], batch["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "last_hidden_state": {0: "batch", 1: "seq"}},
            opset_version=17,
            do_constant_folding=True,
        )
        print(f"exported fp32: {fp32_path} ({fp32_path.stat().st_size/1e6:.0f} MB)")

    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    print(f"quantized int8: {int8_path} ({int8_path.stat().st_size/1e6:.0f} MB)")

    import onnxruntime as ort

    session = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    model = Qwen2BiModel.from_pretrained(str(student), torch_dtype=torch.float32, attn_implementation="eager").eval()
    wrapper = Wrapper(model).eval()

    texts = [
        "a person walks forward and stops",
        "a person sits down on a chair",
        "a person waves with their right hand",
        "a person picks up an object from the ground",
    ]
    head = torch.nn.Linear(896, 4096, bias=False)
    head.load_state_dict(torch.load(str(student / "head.pt"), map_location="cpu"))
    head.eval()

    with torch.no_grad():
        ref = head(encode_torch(wrapper, tokenizer, texts, args.max_length))
        hyp = head(encode_onnx(session, tokenizer, texts, args.max_length))
    cos = torch.nn.functional.cosine_similarity(ref, hyp, dim=-1)
    print("int8 vs fp32 cos:", [round(float(c), 6) for c in cos], "min", round(float(cos.min()), 6))
    print("saved", out_dir)


if __name__ == "__main__":
    main()
