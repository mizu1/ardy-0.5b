#!/usr/bin/env python3
"""Rebuild ARDY's LLM2Vec teacher from base + MNTP + supervised LoRAs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoTokenizer
from llm2vec.models import LlamaBiModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--mntp", required=True)
    parser.add_argument("--sup", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--prompts", default="/root/autodl-tmp/ardy-distill/train.jsonl")
    parser.add_argument("--smoke-out", default="/root/autodl-tmp/ardy-distill/smoke_remote.npz")
    parser.add_argument("--smoke", type=int, default=5)
    args = parser.parse_args()

    print("loading base", args.base, flush=True)
    model = LlamaBiModel.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("merging mntp", flush=True)
    model = PeftModel.from_pretrained(model, args.mntp, is_trainable=False)
    model = model.merge_and_unload()

    print("merging supervised", flush=True)
    model = PeftModel.from_pretrained(model, args.sup, is_trainable=False)
    model = model.merge_and_unload()

    model = model.to("cuda").to(torch.bfloat16).eval()
    model.config.architectures = []
    model.config.auto_map = {}
    model.config._name_or_path = args.out

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("saving", out, flush=True)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(out)

    texts = []
    with open(args.prompts, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            texts.append(json.loads(line)["text"])
            if len(texts) >= args.smoke:
                break

    vectors = []
    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        batch = {k: v.to("cuda") for k, v in batch.items()}
        with torch.no_grad():
            out_h = model(**batch)
        hidden = out_h.last_hidden_state[0]
        mask = batch["attention_mask"][0].unsqueeze(-1)
        vector = (hidden * mask).sum(0) / mask.sum()
        vectors.append(vector.float().cpu().numpy())

    np.savez(args.smoke_out, texts=np.array(texts), vectors=np.stack(vectors))
    print("smoke saved", args.smoke_out, np.stack(vectors).shape, flush=True)


if __name__ == "__main__":
    main()
