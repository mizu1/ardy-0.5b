#!/usr/bin/env python3
"""Build deduplicated prompt splits for ARDY text-encoder distillation.

Sources
-------
1. SeedData metadata (``content_natural_desc_1..4``) and temporal event labels,
   deduplicated with the same normalization used by ``extract_action_texts.py``.
2. Optional HumanML3D captions (``texts/*.txt``, ``caption#start#end`` lines),
   respecting the official ``train.txt`` / ``val.txt`` / ``test.txt`` splits.

Deduplication is global and case/punctuation insensitive. Splits are grouped by
``content_name`` (Bones) or caption id (HumanML3D) so the same motion clip never
leaks across train/val/test.

Usage
-----
    python distill/data/build_prompts.py
    python distill/data/build_prompts.py --humanml3d D:/data/HumanML3D
    python distill/data/build_prompts.py --no-temporal --val-frac 0.03
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import extract_action_texts as E  # noqa: E402

WORD_RE = re.compile(r"[A-Za-z]+", re.UNICODE)


def tokens(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def load_seed_prompts(args, stats: Counter) -> list[dict]:
    frame = E.load_metadata(args.metadata)
    local = E.Stats()
    records, index = E.metadata_candidates(frame, local)

    if args.temporal and not args.no_temporal:
        temporal_path = Path(args.temporal)
        if temporal_path.exists():
            records.extend(E.temporal_candidates(temporal_path, index, local))
        else:
            print(f"warning: temporal labels not found: {temporal_path}")

    unique = E.dedupe(records, local)
    stats["seed_candidates"] = local.candidates
    stats["seed_unique"] = local.unique_actions

    prompts = []
    for rec in unique:
        text = rec["action_text"].strip()
        if not text:
            continue
        name = rec.get("content_name") or rec.get("filename") or text
        base = re.sub(r"_M$", "", name)
        prompts.append(
            {
                "text": text,
                "source": rec["source"],
                "content_name": name,
                "group": f"seed::{base}",
                "package": rec.get("package", ""),
                "category": rec.get("category", ""),
                "type_of_movement": rec.get("content_type_of_movement", ""),
                "desc_field": rec.get("desc_field", ""),
                "split_hint": None,
            }
        )
    return prompts


def load_humanml3d(root: Path, stats: Counter) -> list[dict]:
    texts_dir = root / "texts"
    if not texts_dir.is_dir():
        raise SystemExit(f"HumanML3D texts directory not found: {texts_dir}")

    split_of: dict[str, str] = {}
    for split in ("train", "val", "test"):
        split_file = root / f"{split}.txt"
        if not split_file.exists():
            continue
        for line in split_file.read_text(encoding="utf-8").splitlines():
            key = line.strip().split()[0] if line.strip() else ""
            if key:
                split_of[key] = split

    prompts = []
    for path in sorted(texts_dir.glob("*.txt")):
        group_id = path.stem
        mirror_base = re.sub(r"^M(?=\d)", "", group_id)
        split_hint = split_of.get(group_id, split_of.get(mirror_base))
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            text = line.split("#")[0].strip()
            if not text:
                continue
            prompts.append(
                {
                    "text": text,
                    "source": "humanml3d",
                    "content_name": f"hml3d::{group_id}",
                    "group": f"hml3d::{mirror_base}",
                    "package": "HumanML3D",
                    "category": "HumanML3D",
                    "type_of_movement": "",
                    "desc_field": "caption",
                    "split_hint": split_hint,
                }
            )
    stats["humanml3d_raw"] = len(prompts)
    return prompts


def dedupe(prompts: list[dict], stats: Counter) -> list[dict]:
    seen: set[str] = set()
    kept: list[dict] = []
    for rec in prompts:
        key = E.normalize(rec["text"])
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(rec)
    stats["duplicates_dropped"] = len(prompts) - len(kept)
    return kept


def assign_splits(prompts: list[dict], args) -> dict[str, list[dict]]:
    forced: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    grouped: dict[str, list[dict]] = {}
    for rec in prompts:
        if rec["split_hint"] in forced:
            forced[rec["split_hint"]].append(rec)
        else:
            grouped.setdefault(rec["group"], []).append(rec)

    keys = sorted(grouped)
    random.Random(args.seed).shuffle(keys)
    n_test = max(1, int(len(keys) * args.test_frac)) if keys else 0
    n_val = max(1, int(len(keys) * args.val_frac)) if keys else 0

    for key in keys[:n_test]:
        forced["test"].extend(grouped[key])
    for key in keys[n_test:n_test + n_val]:
        forced["val"].extend(grouped[key])
    for key in keys[n_test + n_val:]:
        forced["train"].extend(grouped[key])
    return forced


def summarize(prompts: list[dict]) -> dict:
    if not prompts:
        return {}
    texts = [p["text"] for p in prompts]
    lens = sorted(len(tokens(t)) for t in texts)
    words = Counter(w for t in texts for w in tokens(t))
    bigrams = Counter()
    for text in texts:
        ws = tokens(text)
        for a, b in zip(ws, ws[1:]):
            bigrams[a + " " + b] += 1
    return {
        "prompts": len(texts),
        "tokens_mean": round(sum(lens) / len(lens), 2),
        "tokens_median": lens[len(lens) // 2],
        "tokens_p90": lens[int(len(lens) * 0.9)],
        "tokens_max": lens[-1],
        "unique_words": len(words),
        "unique_bigrams": len(bigrams),
        "bigrams_seen_once": sum(1 for c in bigrams.values() if c == 1),
        "by_source": dict(Counter(p["source"] for p in prompts)),
        "by_package": dict(Counter(p["package"] or "unknown" for p in prompts)),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for rec in rows:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path,
                        default=ROOT / "metadata" / "seed_metadata_v004.parquet")
    parser.add_argument("--temporal", type=Path,
                        default=ROOT / "metadata" / "seed_metadata_v002_temporal_labels.jsonl")
    parser.add_argument("--humanml3d", type=Path, default=None,
                        help="HumanML3D root containing texts/ and train/val/test.txt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "distill" / "data" / "out")
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--test-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-temporal", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stats: Counter = Counter()

    print(f"[1/3] loading SeedData prompts from {args.metadata}")
    prompts = load_seed_prompts(args, stats)
    stats["seed_prompts"] = len(prompts)

    if args.humanml3d:
        print(f"[2/3] loading HumanML3D captions from {args.humanml3d}")
        prompts.extend(load_humanml3d(args.humanml3d, stats))
    else:
        print("[2/3] HumanML3D not provided (--humanml3d), SeedData only")

    before = len(prompts)
    prompts = dedupe(prompts, stats)
    print(f"[3/3] deduped {before:,} -> {len(prompts):,} prompts")

    splits = assign_splits(prompts, args)
    out_dir = args.out_dir
    for name, rows in splits.items():
        write_jsonl(out_dir / f"{name}.jsonl", rows)

    summary = {
        "metadata": str(args.metadata),
        "temporal": None if args.no_temporal else str(args.temporal),
        "humanml3d": str(args.humanml3d) if args.humanml3d else None,
        "seed_candidates": stats["seed_candidates"],
        "seed_unique": stats["seed_unique"],
        "humanml3d_raw": stats.get("humanml3d_raw", 0),
        "duplicates_dropped": stats["duplicates_dropped"],
        "total_unique": len(prompts),
        "splits": {k: len(v) for k, v in splits.items()},
        "stats": {k: summarize(v) for k, v in splits.items()},
        "all": summarize(prompts),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "build_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for name in ("train", "val", "test"):
        info = summary["stats"].get(name, {})
        print(f"{name:>5}: {info.get('prompts', 0):>7,} prompts  "
              f"({info.get('tokens_mean', 0)} tokens avg, "
              f"{info.get('unique_words', 0):,} words)")
    print(f"total: {len(prompts):,} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
