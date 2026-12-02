#!/usr/bin/env python3
"""Stage 2: EMO-style structural distillation (MinED + IRA/CKA + OTIS) on a subset."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from alignment import align_tokens, select_top_m
from losses import distillation_loss
from structural import attention_cka, otis_loss

DEFAULT_PROMPTS = [
    "/root/autodl-tmp/ardy-distill/train.jsonl",
    "/root/autodl-tmp/ardy-distill/val.jsonl",
    "/root/autodl-tmp/ardy-distill/test.jsonl",
]


def read_texts(paths):
    texts = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    texts.append(json.loads(line)["text"])
    return texts


def load_teacher_cache(cache_dir: Path, paths, stats):
    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    assert [Path(item["path"]).name for item in index["files"]] == [Path(p).name for p in paths]
    shards = [np.load(cache_dir / name).astype(np.float32) for name in index["shards"]]
    matrix = torch.from_numpy(np.concatenate(shards))
    stats["teacher_rows"] = matrix.shape[0]
    stats["sizes"] = [item["count"] for item in index["files"]]
    return matrix


def build_models(args, stats):
    from llm2vec import LLM2Vec
    from llm2vec.models import Qwen2BiModel
    from peft import PeftModel
    from transformers import AutoTokenizer

    teacher = LLM2Vec.from_pretrained(
        base_model_name_or_path=args.teacher,
        peft_model_name_or_path=None,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    teacher = teacher.to("cuda").eval()
    for param in teacher.parameters():
        param.requires_grad = False

    start = Path(args.stage1)
    base = Qwen2BiModel.from_pretrained(
        args.student, torch_dtype=torch.bfloat16, attn_implementation="eager"
    )
    base = PeftModel.from_pretrained(base, str(start), is_trainable=True).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.student)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    student = LLM2Vec(model=base, tokenizer=tokenizer, pooling_mode="mean", max_length=512)

    head = nn.Linear(student.config.hidden_size, 4096, bias=False)
    payload = torch.load(start / "head.pt", map_location="cpu")
    head.load_state_dict(payload["head"])
    head = head.to("cuda")

    stats.update(
        {
            "teacher_layers": teacher.model.config.num_hidden_layers,
            "student_hidden": student.config.hidden_size,
        }
    )
    return teacher, student, head


def teacher_forward(teacher, texts):
    prepared = [teacher.prepare_for_tokenization("!@#$%^&*()" + t.strip()) for t in texts]
    feats = teacher.tokenize(prepared)
    embed_mask = feats.pop("embed_mask", None)
    feats = {key: value.to("cuda") for key, value in feats.items()}
    outputs = teacher.model(**feats, output_attentions=True, output_hidden_states=True)
    feats["embed_mask"] = embed_mask
    return feats, outputs


def student_forward(student, texts):
    prepared = [student.prepare_for_tokenization("!@#$%^&*()" + t.strip()) for t in texts]
    feats = student.tokenize(prepared)
    embed_mask = feats.pop("embed_mask", None)
    feats = {key: value.to("cuda") for key, value in feats.items()}
    outputs = student.model(**feats, output_attentions=True, output_hidden_states=True)
    feats["embed_mask"] = embed_mask
    return feats, outputs


def tokens_of(tokenizer, feats, index):
    ids = feats["input_ids"][index][feats["attention_mask"][index].bool()].tolist()
    return tokenizer.convert_ids_to_tokens(ids)


def structural_losses(args, teacher, student, head, t_feats, t_out, s_feats, s_out):
    teacher_tokens = tokens_of(teacher.tokenizer, t_feats, 0)
    student_tokens = tokens_of(student.tokenizer, s_feats, 0)
    pairs = align_tokens(teacher_tokens, student_tokens)
    if len(pairs) < 6:
        return None, None, 0

    last_attention = t_out.attentions[-1][0].mean(dim=0)
    importance = last_attention.sum(dim=-1).detach().cpu().tolist()
    m = max(6, len(pairs) // 3)
    pairs = select_top_m(pairs, importance, m)

    idx_t = torch.tensor([p[0] for p in pairs], device="cuda")
    idx_s = torch.tensor([p[1] for p in pairs], device="cuda")

    ira = t_feats["input_ids"].new_zeros((), dtype=torch.float32)
    for t_layer, s_layer in zip(args.ira_layers, args.student_ira_layers):
        ira = ira + attention_cka(t_out.attentions[t_layer][0], s_out.attentions[s_layer][0], idx_t, idx_s)
    ira = ira / len(args.ira_layers)

    t_hidden = t_out.hidden_states[-1][0].index_select(0, idx_t).float()
    s_hidden = s_out.hidden_states[-1][0].index_select(0, idx_s).float()
    s_proj = head(s_hidden)
    mass = (attention_importance(t_out.attentions[-1][0], idx_t)).to("cuda")
    ot = otis_loss(t_hidden, s_proj, mass, eps=args.ot_eps)
    return ira, ot, len(pairs)


def attention_importance(attention, idx):
    matrix = attention.mean(dim=0).index_select(0, idx).index_select(1, idx)
    mass = matrix.sum(dim=-1).clamp_min(1e-6)
    return mass / mass.sum()


def evaluate(student, head, texts, teacher_vec, indices, batch=64):
    student.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(indices), batch):
            idx = indices[start:start + batch]
            feats, _ = student_forward(student, [texts[i] for i in idx])
            pooled = student.forward({key: value for key, value in feats.items()})
            target = teacher_vec[idx].to("cuda").float()
            z = head(pooled.float())
            cos = torch.cosine_similarity(z, target, dim=-1)
            total += float(cos.sum())
            count += cos.numel()
    student.train()
    return total / max(count, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS)
    parser.add_argument("--cache", type=Path, default=Path("/root/autodl-tmp/ardy-distill/cache"))
    parser.add_argument("--teacher", default="/root/autodl-tmp/models/teacher-merged")
    parser.add_argument("--student", default="/root/autodl-tmp/models/student-merged")
    parser.add_argument("--stage1", type=Path, default=Path("/root/autodl-tmp/ardy-distill/runs/full/epoch2"))
    parser.add_argument("--out", type=Path, default=Path("/root/autodl-tmp/ardy-distill/runs/stage2"))
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr-head", type=float, default=5e-5)
    parser.add_argument("--lr-lora", type=float, default=1e-5)
    parser.add_argument("--w-norm", type=float, default=0.1)
    parser.add_argument("--w-rkd", type=float, default=0.5)
    parser.add_argument("--w-ira", type=float, default=0.05)
    parser.add_argument("--w-ot", type=float, default=0.1)
    parser.add_argument("--ot-eps", type=float, default=0.05)
    parser.add_argument("--ira-layers", type=int, nargs="+", default=[15, 31])
    parser.add_argument("--student-ira-layers", type=int, nargs="+", default=[11, 23])
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    texts = read_texts(args.prompts)
    stats = {"prompts": len(texts), "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    teacher_vec = load_teacher_cache(args.cache, args.prompts, stats)
    sizes = stats["sizes"]
    train_end = sizes[0]
    val_start, val_end = train_end, train_end + sizes[1]

    pool = list(range(train_end))
    random.Random(args.seed).shuffle(pool)
    if args.limit:
        pool = pool[: args.limit]
    val_idx = list(range(val_start, val_end))

    teacher, student, head = build_models(args, stats)
    before = evaluate(student, head, texts, teacher_vec, val_idx)
    stats["val_cos_before"] = before
    print(json.dumps({"val_cos_before": round(before, 6)}), flush=True)

    head_params = list(head.parameters())
    lora_params = [p for p in student.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": args.lr_head}, {"params": lora_params, "lr": args.lr_lora}],
        weight_decay=0.01,
    )
    steps_per_epoch = math.ceil(len(pool) / args.batch / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, step / max(1, int(total_steps * 0.05)))
        if step < total_steps
        else 0.0,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "train.log"
    started = time.time()
    step = 0
    history = []

    def log(payload):
        line = json.dumps(payload, ensure_ascii=False)
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    student.train()
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(pool)
        for start in range(0, len(pool), args.batch * args.grad_accum):
            if args.max_steps and step >= args.max_steps:
                break
            optimizer.zero_grad(set_to_none=True)
            totals = {"loss": 0.0, "cos": 0.0, "ira": 0.0, "ot": 0.0, "aligned": 0}
            groups = 0
            for offset in range(0, args.batch * args.grad_accum, args.batch):
                idx = pool[start + offset:start + offset + args.batch]
                if not idx:
                    continue
                batch_texts = [texts[i] for i in idx]

                t_feats, t_out = teacher_forward(teacher, batch_texts)
                s_feats, s_out = student_forward(student, batch_texts)

                pooled_student = student.get_pooling(
                    {k: v for k, v in s_feats.items()},
                    s_out.last_hidden_state,
                )
                z = head(pooled_student.float())
                target = teacher_vec[idx].to("cuda").float()

                warmup = min(1.0, step / max(1, args.warmup_steps))
                base_loss, parts = distillation_loss(
                    z, target, warmup=warmup, w_norm=args.w_norm, w_rkd=args.w_rkd
                )

                ira_terms, ot_terms, aligned = [], [], 0
                for position in range(len(idx)):
                    ira_i, ot_i, count = structural_losses(
                        args,
                        teacher,
                        student,
                        head,
                        {k: v[position:position + 1] for k, v in t_feats.items()},
                        type("Out", (), {
                            "attentions": tuple(a[position:position + 1] for a in t_out.attentions),
                            "hidden_states": tuple(h[position:position + 1] for h in t_out.hidden_states),
                        })(),
                        {k: v[position:position + 1] for k, v in s_feats.items()},
                        type("Out", (), {
                            "attentions": tuple(a[position:position + 1] for a in s_out.attentions),
                            "hidden_states": tuple(h[position:position + 1] for h in s_out.hidden_states),
                        })(),
                    )
                    if ira_i is not None:
                        ira_terms.append(ira_i)
                        ot_terms.append(ot_i)
                        aligned += count

                if ira_terms:
                    ira = torch.stack(ira_terms).mean()
                    ot = torch.stack(ot_terms).mean()
                    loss = base_loss + warmup * (args.w_ira * ira + args.w_ot * ot)
                    totals["ira"] += float(ira.detach())
                    totals["ot"] += float(ot.detach())
                    totals["aligned"] += aligned / max(1, len(idx))
                else:
                    loss = base_loss

                (loss / args.grad_accum).backward()
                totals["loss"] += float(loss.detach())
                totals["cos"] += parts["cos"]
                groups += 1

            torch.nn.utils.clip_grad_norm_(head_params + lora_params, 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % args.log_every == 0:
                elapsed = time.time() - started
                log(
                    {
                        "step": step,
                        "epoch": epoch,
                        **{k: v / max(groups, 1) for k, v in totals.items()},
                        "prompts_per_s": round(step * args.batch * args.grad_accum / elapsed, 1),
                    }
                )

        cos_val = evaluate(student, head, texts, teacher_vec, val_idx)
        history.append({"epoch": epoch, "step": step, "val_cos": cos_val})
        log({"eval": True, "epoch": epoch, "step": step, "val_cos": round(cos_val, 6)})

        ckpt = args.out / f"epoch{epoch}"
        student.model.save_pretrained(ckpt)
        torch.save({"head": head.state_dict(), "args": stats["args"]}, ckpt / "head.pt")

    final = evaluate(student, head, texts, teacher_vec, val_idx)
    history.append({"final": True, "step": step, "val_cos": final})
    metrics = {
        "stats": stats,
        "history": history,
        "val_cos_before": before,
        "val_cos_after": final,
        "steps": step,
        "elapsed_s": round(time.time() - started, 1),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log({"final": True, "step": step, "val_cos": round(final, 6), "elapsed_s": metrics["elapsed_s"]})


if __name__ == "__main__":
    main()
