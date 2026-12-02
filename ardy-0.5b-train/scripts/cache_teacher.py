#!/usr/bin/env python3
"""Teacher embedding cache for ARDY text-encoder distillation.

cache : encode prompts with the frozen LLM2Vec teacher (bf16 by default) and
        write sharded float16 vectors plus an index with per-file digests.
check : optional bf16 vs 4-bit consistency gate (only needed on small GPUs).

Examples
--------
    python cache_teacher.py cache --prompts /data/train.jsonl /data/val.jsonl
    python cache_teacher.py cache --prompts train.jsonl --limit 100 --dry-run
    python cache_teacher.py check --num 1000 --layers 16 32
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

DEFAULT_BASE = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
DEFAULT_PEFT = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #

def read_prompts(path: Path, field: str) -> list[str]:
    if not path.exists():
        raise SystemExit(f"prompts file not found: {path}")
    texts: list[str] = []
    with path.open(encoding="utf-8") as handle:
        if path.suffix.lower() == ".jsonl":
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                text = str(json.loads(line).get(field, "")).strip()
                if text:
                    texts.append(text)
        else:
            texts = [line.strip() for line in handle if line.strip()]
    if not texts:
        raise SystemExit(f"no prompts found in {path}")
    return texts


def digest(texts: list[str]) -> str:
    sha = hashlib.sha256()
    for text in texts:
        sha.update(text.encode("utf-8"))
        sha.update(b"\n")
    return sha.hexdigest()


# --------------------------------------------------------------------------- #
# Encoders
# --------------------------------------------------------------------------- #

def build_llm2vec_encoder(args):
    import os

    import numpy as np
    import torch
    from llm2vec import LLM2Vec

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    dtype = getattr(torch, args.dtype)
    kwargs = {"torch_dtype": dtype}
    if args.device_map:
        kwargs["device_map"] = args.device_map

    model = LLM2Vec.from_pretrained(
        base_model_name_or_path=args.base,
        peft_model_name_or_path=args.peft or None,
        **kwargs,
    )
    if not args.device_map:
        model = model.to(args.device)
    model.eval()

    def encode(texts: list[str]):
        with torch.inference_mode():
            vectors = model.encode(
                texts,
                batch_size=args.batch_size,
                show_progress_bar=False,
                device=args.device,
            )
        return np.asarray(vectors, dtype=np.float32)

    return encode


def build_ardy_encoder(args):
    import numpy as np

    if args.ardy_repo:
        sys.path.insert(0, str(Path(args.ardy_repo).resolve()))
    from ardy.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder

    encoder = LLM2VecEncoder(
        base_model_name_or_path=args.base,
        peft_model_name_or_path=args.peft or "",
        dtype=args.dtype,
        llm_dim=args.llm_dim,
        device=args.device,
    )

    def encode(texts: list[str]):
        vectors = []
        for text in texts:
            vector, _ = encoder(text)
            vectors.append(np.asarray(vector[0].float().cpu()).ravel())
        return np.stack(vectors)

    return encode


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #

def run_cache(args) -> int:
    import numpy as np

    paths = [Path(p) for p in args.prompts]
    per_file = []
    texts: list[str] = []
    for path in paths:
        chunk = read_prompts(path, args.text_field)
        per_file.append({"path": str(path), "digest": digest(chunk), "count": len(chunk)})
        texts.extend(chunk)

    if args.limit:
        texts = texts[: args.limit]
        kept = 0
        for item in per_file:
            item["count"] = max(0, min(item["count"], args.limit - kept))
            kept += item["count"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"

    if args.dry_run:
        print(f"dry-run: {len(texts):,} prompts from {len(paths)} files")
        for item in per_file:
            print(f"  {item['path']}  {item['count']:,}  {item['digest'][:12]}")
        print(f"  dim={args.llm_dim} store={args.store_dtype} out={out_dir}")
        return 0

    encode = build_ardy_encoder(args) if args.backend == "ardy" else build_llm2vec_encoder(args)

    shard_size = args.shard_size
    total = len(texts)
    shards = sorted(out_dir.glob("teacher_pooled_*.npy"))
    start_shard = 0
    if args.resume and shards:
        start_shard = int(shards[-1].stem.rsplit("_", 1)[-1]) + 1
        print(f"resume from shard {start_shard}")

    started = time.time()
    done = min(start_shard * shard_size, total)
    names: list[str] = [f"teacher_pooled_{i:05d}.npy" for i in range(start_shard)]

    for shard_index in range(start_shard, (total + shard_size - 1) // shard_size):
        chunk = texts[shard_index * shard_size:(shard_index + 1) * shard_size]
        vectors = []
        last_log = 0
        for offset in range(0, len(chunk), args.batch_size):
            vectors.extend(encode(chunk[offset:offset + args.batch_size]))
            if args.log_every and len(vectors) - last_log >= args.log_every:
                last_log = len(vectors)
                elapsed = time.time() - started
                processed = done + len(vectors) - (start_shard * shard_size if shard_index == start_shard else 0)
                rate = len(vectors) / elapsed if elapsed else 0.0
                print(
                    f"  shard {shard_index:05d} inner {len(vectors):,}/{len(chunk):,} "
                    f"({rate:.1f}/s)",
                    flush=True,
                )
        matrix = np.stack(vectors).astype(args.store_dtype)
        name = f"teacher_pooled_{shard_index:05d}.npy"
        np.save(out_dir / name, matrix)
        names.append(name)
        done += len(chunk)
        elapsed = time.time() - started
        rate = (done - start_shard * shard_size) / elapsed if elapsed else 0.0
        remaining = (total - done) / rate if rate else 0.0
        print(
            f"shard {shard_index:05d}: +{len(chunk):,} -> {done:,}/{total:,} "
            f"({rate:.1f}/s, eta {remaining/60:.1f} min)",
            flush=True,
        )

    index = {
        "files": per_file,
        "count": total,
        "dim": args.llm_dim,
        "store_dtype": args.store_dtype,
        "backend": args.backend,
        "base_model": args.base,
        "peft_model": args.peft,
        "shards": names,
        "shard_size": shard_size,
    }
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done: {total:,} x {args.llm_dim} -> {out_dir}")
    return 0


# --------------------------------------------------------------------------- #
# check (optional, for small-GPU setups)
# --------------------------------------------------------------------------- #

def linear_cka(x, y) -> float:
    import numpy as np

    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    numerator = np.linalg.norm(y.T @ x, "fro") ** 2
    denominator = np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")
    return float(numerator / denominator) if denominator else 0.0


def attention_cka(teacher_attn, student_attn) -> float:
    import numpy as np

    m = max(2, min(teacher_attn.shape[0], student_attn.shape[0]) // 3)
    t = teacher_attn.mean(axis=0)[:m, :m]
    s = student_attn.mean(axis=0)[:m, :m]
    return linear_cka(t, s)


def run_check(args) -> int:
    import numpy as np

    texts = read_prompts(Path(args.prompts[0]), args.text_field)[: args.num]
    if args.dry_run:
        print(f"dry-run: {len(texts)} prompts, layers={args.layers}")
        return 0

    from llm2vec import LLM2Vec
    import torch

    def load(load_in_4bit: bool):
        kwargs = {"torch_dtype": torch.bfloat16}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            kwargs["device_map"] = args.device_map or "auto"
        model = LLM2Vec.from_pretrained(
            base_model_name_or_path=args.base,
            peft_model_name_or_path=args.peft or None,
            **kwargs,
        )
        model.eval()
        return model

    teacher = load(False)
    quantized = load(True)

    def encode(model, text):
        with torch.no_grad():
            vector = model.encode([text], batch_size=1, show_progress_bar=False, device=args.device)
        return np.asarray(vector)[0].astype(np.float32)

    cosines = []
    for text in texts:
        a, b = encode(teacher, text), encode(quantized, text)
        cosines.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))

    values = np.asarray(cosines)
    summary = {
        "prompts": len(texts),
        "cos_mean": float(values.mean()),
        "cos_median": float(np.median(values)),
        "cos_p1": float(np.percentile(values, 1)),
        "cos_min": float(values.min()),
        "thresholds": {"cos_mean": args.min_cos, "cos_p1": args.min_cos_p1},
        "pass": bool(values.mean() >= args.min_cos and np.percentile(values, 1) >= args.min_cos_p1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["pass"] else 1


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def shared(p):
        p.add_argument("--prompts", type=Path, nargs="+", required=True)
        p.add_argument("--text-field", default="text")
        p.add_argument("--base", default=DEFAULT_BASE)
        p.add_argument("--peft", default=DEFAULT_PEFT)
        p.add_argument("--llm-dim", type=int, default=4096)
        p.add_argument("--device", default="cuda")
        p.add_argument("--dtype", default="bfloat16")
        p.add_argument("--device-map", default=None)
        p.add_argument("--backend", choices=["hf", "ardy"], default="hf")
        p.add_argument("--ardy-repo", type=Path, default=None)
        p.add_argument("--dry-run", action="store_true")

    cache = sub.add_parser("cache")
    shared(cache)
    cache.add_argument("--out", type=Path, default=root / "cache")
    cache.add_argument("--shard-size", type=int, default=20000)
    cache.add_argument("--batch-size", type=int, default=1)
    cache.add_argument("--log-every", type=int, default=2000)
    cache.add_argument("--store-dtype", default="float16")
    cache.add_argument("--limit", type=int, default=0)
    cache.add_argument("--resume", action="store_true")

    check = sub.add_parser("check")
    shared(check)
    check.add_argument("--num", type=int, default=1000)
    check.add_argument("--layers", type=int, nargs="+", default=[16, 32])
    check.add_argument("--min-cos", type=float, default=0.995)
    check.add_argument("--min-cos-p1", type=float, default=0.98)
    check.add_argument("--out", type=Path, default=root / "cache" / "quant_check.json")

    args = parser.parse_args(argv)
    if args.command == "cache":
        args.prompts = list(args.prompts)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "cache":
        return run_cache(args)
    return run_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
