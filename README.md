# ardy-0.5b

Text → motion pipeline for ARDY, built around a distilled **Qwen2.5-0.5B** text encoder
(4096-d) that reuses ARDY's frozen SOMA denoiser.

This repository combines three previously separate projects:

| Directory | Description |
|---|---|
| [`ardy-0.5b-infer/`](ardy-0.5b-infer/) | prompt → student vector → SOMA77 → VRM preview (CLI + browser studio) |
| [`ardy-0.5b-model/`](ardy-0.5b-model/) | released encoder config/tokenizer, reference encoder, example GIFs |
| [`ardy-0.5b-train/`](ardy-0.5b-train/) | distillation pipeline (Stage 1 output KD + Stage 2 structural KD) |

See each subdirectory's README for setup and usage.

## Model weights

The full checkpoint is hosted on ModelScope:
**https://www.modelscope.cn/models/GenshinImpartStart/ardy-0.5b**

GitHub limits single files to 100 MB, so the large checkpoints are not included here:

- `model.safetensors` (942 MB)
- `onnx/student_fp32.onnx` (1.9 GB)
- `onnx/student_int8.onnx` (489 MB)

The remaining files (config, tokenizer, `head.pt`, reference encoder) are kept in
`ardy-0.5b-model/student-final/`. The checkpoint can also be reproduced with
`ardy-0.5b-train/` (see `docs/student_release.md`), and the ONNX exports can be
regenerated with `ardy-0.5b-infer/export_onnx.py`.

## License

Code in this repository is licensed under the MIT License — see [LICENSE](LICENSE).

Third-party components keep their own licenses: Qwen2.5-0.5B weights (Apache-2.0),
the LLM2Vec-Llama-3-8B teacher (Meta Llama 3 Community License), `llm2vec` (MIT),
three-vrm (MIT), and the bundled VRM sample model (VRM Public License 1.0).
Training data are not included (BONES-SEED / HumanML3D). Do not redistribute
teacher weights or caches.
