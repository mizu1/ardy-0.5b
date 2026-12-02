#!/usr/bin/env python3
"""Stage 1: distill the cached ARDY teacher vectors into a small LLM2Vec student."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

sys.path.insert(0, str(Path(__file__).resolve().parent))
from losses import distillation_loss  # noqa: E402

DEFAULT_PROMPTS = [
    "/root/autodl-tmp/ardy-distill/train.jsonl",
    "/root/autodl-tmp/ardy-distill/val.jsonl",
    "/root/autodl-tmp/ardy-distill/test.jsonl",
]


def read_texts(paths: list[str]) -> list[str]:
    texts = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    texts.append(json.loads(line)["text"])
    return texts


def load_teacher(cache_dir: Path, paths: list[str], stats: dict) -> torch.Tensor:
    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    index_paths = [str(Path(item["path"]).name) for item in index["files"]]
    assert index_paths == [Path(p).name for p in paths], (index_paths, paths)
    stats["files"] = index["files"]
    shards = [np.load(cache_dir / name).astype(np.float32) for name in index["shards"]]
    matrix = torch.from_numpy(np.concatenate(shards))
    stats["teacher_rows"] = matrix.shape[0]
    return matrix


def build_student(args, stats: dict):
    from llm2vec import LLM2Vec
    from llm2vec.models import Qwen2BiModel
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer

    student_dir = Path(args.student)
    model = Qwen2BiModel.from_pretrained(str(student_dir), torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(str(student_dir))
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if (student_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, str(student_dir), is_trainable=False)
        model = model.merge_and_unload()
        stats["student_adapter_merged"] = True

    model = LLM2Vec(model=model, tokenizer=tokenizer, pooling_mode="mean", max_length=512)
    model = model.to("cuda")
    model.model.config.use_cache = False
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type=None,
    )
    model.model = get_peft_model(model.model, lora)
    model.model.print_trainable_parameters()

    hidden = model.config.hidden_size
    head = nn.Linear(hidden, 4096, bias=False).to("cuda")
    nn.init.normal_(head.weight, std=0.02)
    stats.update({"hidden": hidden, "lora_r": args.lora_r})
    return model, head


def encode_batch(model, texts: list[str], device: str = "cuda"):
    prepared = [model.prepare_for_tokenization("!@#$%^&*()" + text.strip()) for text in texts]
    features = model.tokenize(prepared)
    features = {key: value.to(device) for key, value in features.items()}
    return features


def evaluate(model, head, texts, teacher, indices, batch=64) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(indices), batch):
            idx = indices[start:start + batch]
            feats = encode_batch(model, [texts[i] for i in idx])
            target = teacher[idx].to("cuda").float()
            z = head(model.forward(feats).float())
            cos = torch.cosine_similarity(z, target, dim=-1)
            total += float(cos.sum())
            count += cos.numel()
    model.train()
    return total / max(count, 1)


def lr_lambda_factory(warmup_ratio: float, total_steps: int):
    warmup = max(1, int(total_steps * warmup_ratio))

    def fn(step: int) -> float:
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS)
    parser.add_argument("--cache", type=Path, default=Path("/root/autodl-tmp/ardy-distill/cache"))
    parser.add_argument("--student", default="malaysia-ai/llm2vec-qwen2-0.5b-packing-512")
    parser.add_argument("--out", type=Path, default=Path("/root/autodl-tmp/ardy-distill/runs/stage1"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr-head", type=float, default=2e-4)
    parser.add_argument("--lr-lora", type=float, default=5e-5)
    parser.add_argument("--warmup", type=float, default=0.05)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--rkd-warmup-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    texts = read_texts(args.prompts)
    serial_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    stats = {"prompts": len(texts), "args": serial_args}
    teacher = load_teacher(args.cache, args.prompts, stats)
    assert teacher.shape[0] == len(texts), (teacher.shape, len(texts))

    sizes = [item["count"] for item in stats["files"]]
    train_end = sizes[0]
    val_start, val_end = train_end, train_end + sizes[1]

    train_pool = list(range(train_end))
    random.Random(args.seed).shuffle(train_pool)
    if args.limit:
        train_pool = train_pool[: args.limit]
    val_idx = list(range(val_start, val_end))
    stats.update({"train": len(train_pool), "val": len(val_idx)})

    model, head = build_student(args, stats)
    device = "cuda"

    head_params = list(head.parameters())
    lora_params = [p for p in model.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr_head},
            {"params": lora_params, "lr": args.lr_lora},
        ],
        weight_decay=0.01,
    )

    steps_per_epoch = math.ceil(len(train_pool) / args.batch / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps * args.epochs)
    scheduler = LambdaLR(optimizer, lr_lambda_factory(args.warmup, total_steps))

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train.log"
    metrics_path = args.out / "metrics.json"
    start_time = time.time()
    step = 0
    history = []

    def log(payload):
        line = json.dumps(payload, ensure_ascii=False)
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    model.train()
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(train_pool)
        for start in range(0, len(train_pool), args.batch * args.grad_accum):
            if args.max_steps and step >= args.max_steps:
                break
            optimizer.zero_grad(set_to_none=True)
            running = {"loss": 0.0, "cos": 0.0, "norm": 0.0, "rkd": 0.0}
            groups = 0
            for offset in range(0, args.batch * args.grad_accum, args.batch):
                idx = train_pool[start + offset:start + offset + args.batch]
                if not idx:
                    continue
                feats = encode_batch(model, [texts[i] for i in idx])
                target = teacher[idx].to(device).float()
                z = head(model.forward(feats).float())
                warmup = min(1.0, step / max(1, args.rkd_warmup_steps))
                loss, parts = distillation_loss(z, target, warmup=warmup)
                (loss / args.grad_accum).backward()
                for key in running:
                    running[key] += parts[key]
                groups += 1

            torch.nn.utils.clip_grad_norm_(
                head_params + lora_params, 1.0
            )
            optimizer.step()
            scheduler.step()
            step += 1

            if step % args.log_every == 0:
                elapsed = time.time() - start_time
                log(
                    {
                        "step": step,
                        "epoch": epoch,
                        "lr_head": scheduler.get_last_lr()[0],
                        "lr_lora": scheduler.get_last_lr()[1],
                        **{key: value / max(groups, 1) for key, value in running.items()},
                        "prompts_per_s": round(step * args.batch * args.grad_accum / elapsed, 1),
                    }
                )
        if args.max_steps and step >= args.max_steps:
            break

        cos_val = evaluate(model, head, texts, teacher, val_idx)
        history.append({"epoch": epoch, "step": step, "val_cos": cos_val})
        log({"eval": True, "epoch": epoch, "step": step, "val_cos": round(cos_val, 6)})

        ckpt = args.out / f"epoch{epoch}"
        model.model.save_pretrained(ckpt)
        torch.save({"head": head.state_dict(), "args": serial_args}, ckpt / "head.pt")

    final_cos = evaluate(model, head, texts, teacher, val_idx)
    history.append({"final": True, "step": step, "val_cos": final_cos})
    metrics = {
        "stats": stats,
        "history": history,
        "final_val_cos": final_cos,
        "steps": step,
        "elapsed_s": round(time.time() - start_time, 1),
        "out": str(args.out),
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log({"final": True, "step": step, "val_cos": round(final_cos, 6), "elapsed_s": metrics["elapsed_s"]})


if __name__ == "__main__":
    main()
