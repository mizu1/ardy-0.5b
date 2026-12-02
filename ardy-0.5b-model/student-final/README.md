# ARDY student text encoder (distilled)

Replacement for ARDY's LLM2Vec-Llama3-8B text encoder. Encodes a prompt into the
single 4096-d token that ARDY's frozen denoiser expects.

## Contents

- `model.safetensors` / config / tokenizer — Qwen2.5-0.5B + LLM2Vec adapter + Stage 1 LoRA
  + Stage 2 (IRA/OTIS) adapter, all merged.
- `head.pt` — 896 -> 4096 projection (plain state dict).
- `student_encoder.py` — `StudentTextEncoder`, ARDY-compatible `__call__`.

## Requirements

- `transformers==4.44.2`, `llm2vec==0.2.3`, `torch>=2.4`, `peft`
- GPU memory ~1.2 GB (bf16)

## Usage

```python
from student_encoder import StudentTextEncoder

encoder = StudentTextEncoder("artifacts/student-final")
vectors, lengths = encoder(["a person walks forward and stops"])
# vectors: (1, 1, 4096) bfloat16; lengths: [1]
```

Plug into ARDY by assigning `model.text_encoder = encoder` (ARDY's `_encode_text`
expects `(B, 1, 4096)` plus `lengths=[1]*B`).

## Evaluation

- Teacher-vector agreement (val, 6,195 prompts): **cos 0.9326**
- A/B generation vs teacher conditioning (24 prompts, 5 s, same seed):
  MPJPE **12.65 cm**, root drift **24.2 cm**, foot-contact disagreement **11.7%**,
  jerk ratio **1.02**
- No reference-motion metrics (R-Prec/FID) yet — needs HumanML3D/Bones GT motions.

## Notes

- ARDY's own environment pins `transformers==5.8.1`; the bidirectional Qwen2
  implementation only exists in transformers 4.x. Run the encoder in a 4.44
  environment (or a sidecar service) and feed the 4096-d vectors to ARDY.
- Empty prompt: ARDY zeroes the vector itself.
- Keep `batch_size=1` inside `LLM2Vec.encode` for reproducibility.
