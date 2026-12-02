# ardy-0.5b-train

Distillation pipeline that turns ARDY's 8B LLM2Vec text encoder into a **Qwen2.5-0.5B** encoder
(4096-d), keeping ARDY's frozen denoiser usable as-is.

## Pipeline

```
BONES-SEED + HumanML3D prompts
        │  data/build_prompts.py        (127,203 deduped prompts, grouped splits)
        ▼
teacher embeddings (LLM2Vec-Llama3-8B, bf16)
        │  scripts/cache_teacher.py     (127k x 4096, ~1 GB, batch=1)
        ▼
Stage 1: output distillation         scripts/train_stage1.py  (cos + log-norm + in-batch RKD)
        │                              val cos 0.9287
        ▼
Stage 2: EMO-style structural KD     scripts/train_stage2.py  (MinED + IRA/CKA + OTIS)
        │                              val cos 0.9326
        ▼
merge LoRA + head                    (see docs/student_release.md)
```

## Scripts

| File | Purpose |
|---|---|
| `data/build_prompts.py` | build deduped train/val/test prompts (BONES-SEED + HumanML3D) |
| `scripts/build_teacher.py` | merge base + MNTP + supervised adapters into the bf16 teacher |
| `scripts/cache_teacher.py` | teacher pooled cache (+ optional 4-bit consistency gate) |
| `scripts/losses.py` | cosine / log-norm / relational KD |
| `scripts/train_stage1.py` | Stage 1 (teacher cache, 3 epochs) |
| `scripts/alignment.py`, `scripts/structural.py` | MinED alignment, CKA, Sinkhorn OT |
| `scripts/train_stage2.py` | Stage 2 structural distillation |
| `scripts/eval_generation_drift.py` | no-GT A/B drift between two encoder conditions |

## Commands

```bash
python data/build_prompts.py --humanml3d /path/to/HumanML3D/HumanML3D

python scripts/cache_teacher.py cache \
  --prompts out/train.jsonl out/val.jsonl out/test.jsonl \
  --base /path/to/teacher-merged --peft "" --out cache

python scripts/train_stage1.py --student /path/to/student-merged --epochs 3 --batch 128 --out runs/full

python scripts/train_stage2.py --limit 10000 --epochs 1 --batch 8 --grad-accum 2 \
  --w-ira 0.01 --w-ot 0.02 --lr-head 3e-5 --lr-lora 5e-6 --out runs/stage2_10k
```

## Results

| Stage | val cos (6,195 prompts) | Notes |
|---|---|---|
| Stage 1 (127k, 3 epochs) | 0.9287 | 2,580 steps, 26 min on a 32 GB GPU |
| Stage 2 (10k, 1 epoch, light weights) | **0.9326** | MinED + IRA(2 layers) + OTIS(1 layer) |
| Stage 2 (5k, heavy weights) | 0.9257 | negative result: structural loss fights the output objective |

Formal Kimodo benchmark (300 cases) and generation drift numbers live in `docs/student_release.md`.

## Environment

- Teacher: ARDY repo + merged bf16 LLM2Vec (transformers 5.8.1 works for ARDY inference; the
  distillation scripts run with `transformers==4.44.2` + `llm2vec==0.2.3` for the Qwen student).
- 32 GB GPU for the full pipeline; Stage 1 also fits in 16–24 GB with a smaller batch.
- Data are not included (BONES-SEED license, HumanML3D replication).

## Docs

- `docs/ardy_text_encoder_distillation.md` — full design, ablations, pitfalls
- `docs/student_release.md` — released artifact + metrics
