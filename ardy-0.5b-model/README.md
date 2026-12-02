# ardy-0.5b-model

Released weights for the ARDY text-encoder distillation: **Qwen2.5-0.5B + LLM2Vec adapter +
Stage 1 LoRA + Stage 2 (IRA/OTIS) adapter**, merged into a single checkpoint, plus the
896 鈫?4096 projection head.

```
student-final/
鈹溾攢鈹€ model.safetensors      942 MB   (bf16, 290 tensors)
鈹溾攢鈹€ head.pt                 14 MB   (linear 896 -> 4096, plain state dict)
鈹溾攢鈹€ config.json / tokenizer.*       Qwen2.5-0.5B vocabulary
鈹溾攢鈹€ student_encoder.py              reference encoder (llm2vec env)
鈹斺攢鈹€ README.md
gifs/                               rendered examples (skeleton + cel-shaded anime) in `ardy-0.5b-infer`
student-final/onnx/
鈹溾攢鈹€ student_fp32.onnx      2.0 GB   opset 17, bit-identical to torch (cos 1.0)
鈹斺攢鈹€ student_int8.onnx      489 MB   dynamic int8, cos ~0.92 vs torch (experimental)
```

> **Note:** the three large files above (`model.safetensors` and both ONNX exports) are
> not included in this repository because they exceed GitHub's 100 MB file limit.
> Download them from ModelScope: https://www.modelscope.cn/models/GenshinImpartStart/ardy-0.5b
> Config/tokenizer, `head.pt` and the reference encoder are included here. The checkpoint
> can also be rebuilt with `ardy-0.5b-train/` (see `docs/student_release.md`) and ONNX
> regenerated with `ardy-0.5b-infer/export_onnx.py`.

## ONNX

```bash
# fp32 (recommended): exact, no torch dependency at inference
python encoder_server.py --backend onnx \
  --onnx-model student-final/onnx/student_fp32.onnx --port 7872
```

| Backend | Size | cos vs torch | CPU latency (6 prompts) |
|---|---|---|---|
| torch | 943 MB | 1.0 | 668 ms |
| onnx fp32 | 2.0 GB | 1.0000 | 1022 ms |
| onnx int8 | 489 MB | 0.906 mean (p1 0.849) | 698 ms |

int8 on the 300-case Kimodo benchmark (vs the torch student): R-Prec@1 30.3 vs 37.7,
FID 0.202 vs 0.129 鈥?smaller and ~1.3脳 faster per prompt, but a clear quality regression.
Use **fp32 ONNX** when torch is unavailable; use int8 only where size/speed dominate.

Regenerate with `ardy-0.5b-infer/export_onnx.py`.
```

## Hashes

```
6585B75E501D2E437B4DA08FA70CC1CF21ABAB1EAF3C2252BB97F87F138F385D  model.safetensors
29B7BB07088F84C66F456FFE674596A59CA4C5111B906FEBFF6BAF813BC2784F  head.pt
```

## Usage

```python
from student_encoder import StudentTextEncoder   # requires transformers==4.44.2 + llm2vec==0.2.3
encoder = StudentTextEncoder("student-final")
vectors, lengths = encoder(["a person walks forward and stops"])   # (1, 1, 4096), [1]
```

Text 鈫?motion 鈫?GIF and the Gradio UI live in the **ardy-0.5b-infer** repository.
Training code lives in **ardy-0.5b-train**.

## Metrics

| Metric | Teacher (8B) | This model |
|---|---|---|
| val cos (BONES-SEED prompts) | 1.0 | **0.9326** |
| Kimodo R-Precision@3 (300 cases) | 72.7 | 64.7 |
| Kimodo FID (300 cases) | 0.1176 | 0.1290 |
| Foot skate (height) | 0.1596 | 0.1355 |

Full tables in `ardy-0.5b-train/docs/student_release.md`.

## License

Weights derive from Qwen2.5-0.5B (Apache-2.0) and a distillation of LLM2Vec-Llama-3-8B
(Meta Llama 3 Community License). Do not redistribute teacher weights or caches.


