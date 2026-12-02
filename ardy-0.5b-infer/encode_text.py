"""Encode prompts with the distilled 0.5B student encoder.

Run inside the LLM2Vec environment (transformers==4.44.2, llm2vec==0.2.3):

    python encode_text.py --text "a person walks forward" --student-dir ../ardy-0.5b-model/student-final --out vec.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from llm2vec import LLM2Vec
from llm2vec.models import Qwen2BiModel
from transformers import AutoTokenizer


def load_model(student_dir: str, device: str):
    model = Qwen2BiModel.from_pretrained(student_dir, torch_dtype=torch.float32 if device == "cpu" else torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(student_dir)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    wrapper = LLM2Vec(model=model, tokenizer=tokenizer, pooling_mode="mean").to(device).eval()
    return wrapper, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", action="append", default=[])
    parser.add_argument("--texts-file", type=Path, default=None, help="jsonl with a 'text' field")
    parser.add_argument("--student-dir", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    texts = list(args.text)
    if args.texts_file:
        with args.texts_file.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    texts.append(str(json.loads(line)["text"]))
    texts = [t.strip() for t in texts if t.strip()]
    if not texts:
        raise SystemExit("no prompts given")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    wrapper, _ = load_model(args.student_dir, device)

    pooled_head = torch.nn.Linear(wrapper.config.hidden_size, 4096, bias=False)
    pooled_head.load_state_dict(torch.load(str(Path(args.student_dir) / "head.pt"), map_location="cpu"))
    pooled_head.eval()
    with torch.no_grad():
        pooled = wrapper.encode(texts, batch_size=args.batch_size, show_progress_bar=len(texts) > 8, device=device)
        pooled = torch.as_tensor(np.asarray(pooled), dtype=torch.float32)
        vectors = pooled_head(pooled).float().numpy()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, texts=np.array(texts), vectors=vectors)
    print(f"encoded {len(texts)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
