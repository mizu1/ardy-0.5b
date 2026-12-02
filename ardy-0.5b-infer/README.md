# ardy-0.5b-infer

Text → motion inference + visualization for ARDY with the distilled **Qwen2.5-0.5B** text encoder.

```
prompt ──► student encoder (0.5B, llm2vec env) ──► 4096-d vector
        └─► ARDY SOMA denoiser (frozen) ──► SOMA77 ──► VRM preview in the browser
```

## One-click launch

Double-click **`start.bat`** (or run `powershell -ExecutionPolicy Bypass -File start.ps1`).
It starts the encoder service, waits for it to become ready, and opens **ARDY VRM Studio**
at **http://127.0.0.1:7860**. Press Ctrl+C to stop both services.

```powershell
start.bat
start.bat -Cpu
start.bat -NoBrowser
start.bat -AppPort 7870 -EncoderPort 17880
```

The studio plays a bundled wave on a sample avatar as soon as it loads. Enter an English
action description and select **生成并播放** to generate and preview a new clip.
**上传 VRM** accepts a self-contained VRM 0.x or 1.0 file. The file stays in the browser,
and switching avatars keeps the current clip and playback time. Use the timeline to seek,
drag to orbit, and scroll to zoom.

The browser retargets the SOMA77 joint orientations and pelvis motion to the VRM humanoid rig
at playback time. The browser receives the clip once generation finishes.

Default avatar: [VRM1 Constraint Twist Sample](https://github.com/vrm-c/vrm-specification/tree/master/samples/VRM1_Constraint_Twist_Sample),
© 2022 pixiv Inc., [VRM Public License 1.0](https://vrm.dev/licenses/1.0/). The sample model
and the three.js / [three-vrm 3.4.4](https://github.com/pixiv/three-vrm/tree/v3.4.4) runtime
are served locally.

Paths can be overridden with `ARDY_VENV`, `TF44_DIR`, `LLM2VEC_PY`, `LLM2VEC_PYTHONPATH`,
`STUDENT_DIR`, and `CHECKPOINTS_DIR`. Logs land in `outputs/app.log`, `outputs/app.err`,
`outputs/encoder.log`, and `outputs/encoder.err`.

## Layout

| File | Env | Purpose |
|---|---|---|
| `encode_text.py` | llm2vec env (`transformers==4.44.2`) | prompt → 4096-d student vector (npz) |
| `generate_motion.py` | ARDY env (`transformers==5.8.1`) | vector + prompt → `motion.npz` (SOMA77) |
| `render_gif.py` | any python + matplotlib | `motion.npz` → GIF |
| `pipeline.py` | ARDY env | end-to-end CLI |
| `app.py` | ARDY env | VRM Studio server (port 7860) |
| `viewer/` | WebGL browser | VRM upload, retargeting, and playback |
| `motion_server.py` | ARDY env | SOMA77 NPZ API for external clients (port 7880) |
| `debug_viz/render_anime.py` | any python + matplotlib | cel-shaded SOMA mesh renderer |
| `encoder_server.py` | llm2vec env | persistent HTTP encoder (torch / ONNX) |
| `onnx_encoder.py` / `export_onnx.py` | llm2vec env | ONNX runtime + export/quantize |
| `check_onnx.py` | llm2vec env | ONNX vs torch accuracy check |
| `student_encoder.py` | ARDY env | runtime encoder fed with precomputed vectors |
| `config.py` | — | paths (env var overrides) |

Two environments are required because the bidirectional Qwen2 implementation only exists in
transformers 4.x (student), while ARDY itself pins 5.8.1. The pipeline runs the student in a
subprocess and passes the vector over.

## Setup

```bash
# 1) model repo next to this one
#    ardy-0.5b-model/student-final/{model.safetensors, head.pt, tokenizer...}

# 2) llm2vec environment (python 3.11)
python -m venv envs/llm2vec311
envs/llm2vec311/Scripts/pip install torch==2.4.1 transformers==4.44.2 peft==0.13.2 scikit-learn numpy==1.26.4
# llm2vec 0.2.3 ships an sdist that fails to build on Windows; use it from PYTHONPATH:
#   repos/_vendor/llm2vec-0.2.3/  (extracted from PyPI sdist)

# 3) ARDY environment (see github.com/nv-tlabs/ardy) with checkpoint
#    ARDY-SOMA-RP-30FPS-Horizon60 in $CHECKPOINTS_DIR
```

Environment variables: `STUDENT_DIR`, `ARDY_REPO`, `CHECKPOINTS_DIR`, `ARDY_MODEL`,
`LLM2VEC_PY`, `LLM2VEC_PYTHONPATH`, `BASE_PY`, `WORK_DIR`.

## Usage

```bash
# CLI (ARDY env, repo on PYTHONPATH)
python pipeline.py "a person walks forward and stops" --duration 5 --out samples/walk.gif

# UI
python app.py      # http://127.0.0.1:7860
```

## Persistent encoder service

Loading the 0.5B model per request costs ~3 s. `encoder_server.py` loads it once:

```bash
# torch backend (LLM2Vec env)
python encoder_server.py --student-dir ../ardy-0.5b-model/student-final --port 7871

curl -s http://127.0.0.1:7871/health
curl -s -X POST http://127.0.0.1:7871/embed -H 'Content-Type: application/json' \
     -d '{"texts":["a person walks forward"]}'
```

`pipeline.py` and `app.py` use the service automatically (`ENCODER_URL`, default
`http://127.0.0.1:7871`) and fall back to a one-shot subprocess if it is down.

Measured on CPU: **~180 ms** warm single prompt, 540 ms for 4 prompts; end-to-end pipeline
(encode + 5 s motion + GIF) dropped from ~40 s to **2.7 s**.

### GPU encoder

The student is only 0.5B — on a GPU it costs ~4 ms/prompt and ~1.3 GB VRAM. The GPU path needs
CUDA torch, which the LLM2Vec venv does not have; use two overlays on the ARDY venv instead:

```bash
# once: transformers 4.44 for the student, isolated from ARDY's 5.8.1
pip install --target envs/tf44 --no-deps transformers==4.44.2 peft==0.13.2 \
            tokenizers==0.19.1 huggingface_hub==0.25.2 safetensors regex pyyaml filelock numpy==1.26.4

# run the service with CUDA torch (ARDY venv) + transformers 4.44 overlay
TF44_DIR=<...>/envs/tf44 GPU_PY=<ARDY>/.venv/Scripts/python.exe \
  ./run_encoder_gpu.ps1 -Port 17871 -Device cuda
```

| Encoding backend | single (warm) | 8 prompts | 300 prompts | VRAM |
|---|---|---|---|---|
| torch CPU (fp32) | 357 ms | 1106 ms | 47.3 s | — |
| ONNX int8 CPU | 269 ms | 1066 ms | 41.3 s | — |
| **torch GPU (bf16)** | **50 ms** (88 ms HTTP) | **52 ms** | **1.24 s** (4.2 s HTTP) | **1.26 GB** alloc / 1.45 GB used |

GPU vs CPU embeddings: cos 0.9993–0.9997 (bf16 vs fp32). End-to-end pipeline stays at ~2.7 s
because ARDY generation + GIF rendering dominate; the encoder is no longer measurable.

### Per-stage timings (warm)

`pipeline.run()` returns a `timings` dict that `pipeline.py` prints as JSON. The following
CLI measurements include GIF rendering. Measured with the GPU encoder service, 5 s motion,
10 denoising steps:

| stage | time |
|---|---|
| encode (0.5B, GPU service) | **0.07 s** |
| generate (ARDY SOMA, 10 steps) | **0.76 s** |
| render skeleton GIF (75 frames) | **6.03 s** |
| total | **6.86 s** |
| model load (cold, once) | ~13 s |

The offline anime renderer skins the SOMA mesh and applies cel shading:

```bash
python debug_viz/render_anime.py --motion motion.npz --out anime.gif --fps 15 --max-frames 30
```

## ONNX

`export_onnx.py` exports the transformer to ONNX (opset 17, dynamic batch/seq) and quantizes it:

```bash
python export_onnx.py --student-dir ../ardy-0.5b-model/student-final
# -> student-final/onnx/student_fp32.onnx (2.0 GB)
# -> student-final/onnx/student_int8.onnx (514 MB, dynamic int8)
```

| Backend | Size | Speed (6 prompts, CPU) | cos vs torch (300 prompts) |
|---|---|---|---|
| torch | 943 MB | 668 ms | 1.0 |
| ONNX fp32 | 1.9 GB | ~1022 ms | **1.0000** |
| ONNX int8 | 489 MB | ~698 ms | 0.906 mean / 0.849 p1 |

Encoding 300 Kimodo prompts: torch 47.3 s vs int8 41.3 s (single-prompt warm: 357 vs 269 ms).

End-to-end on the 300-case Kimodo benchmark, int8 costs real quality:

| | R-Prec@1 | R-Prec@3 | FID (gen vs GT) |
|---|---|---|---|
| student torch | 37.7 | 64.7 | 0.129 |
| student int8 | 30.3 | 53.0 | 0.202 |

Serve ONNX with `--backend onnx`:

```bash
python encoder_server.py --backend onnx \
  --onnx-model ../ardy-0.5b-model/student-final/onnx/student_fp32.onnx --port 7872
```

Recommendation: **ONNX fp32** is bit-identical to torch and removes the torch dependency at
inference time (slower on CPU in our measurement). **int8** is 4× smaller at roughly torch-level
CPU speed, but adds ~8% embedding drift, so it stays experimental (not yet validated end-to-end
on motion quality).

## Samples


`gifs/` inside the model repo holds a few rendered examples:
walk, sit down, wave, jump, pick up.

## Performance (RTX 4060 Laptop 8 GB)

| Step | Time |
|---|---|
| encode (CPU, 0.5B) | ~3 s + model load |
| ARDY 5 s / 10 steps | ~0.5–1 s |
| GIF render (75 frames) | ~10 s |

## Model repo

Weights + head live in `ardy-0.5b-model` (Git LFS). Training code lives in `ardy-0.5b-train`.
## Serve motion to a separate playback machine

Run the motion service from the ARDY Python environment on the inference host.
It uses the student encoder and the ARDY checkpoint on that host. The existing
encoder service is reused when available, otherwise the pipeline runs the encoder
subprocess. The motion model stays loaded for subsequent requests.

```powershell
python motion_server.py
```

To listen on a LAN interface, set `ARDY_MOTION_TOKEN` in the service environment
and pass `--host` with the inference machine's LAN address. Configure the same
token on the playback client. Use a trusted private network or HTTPS via a proxy.

- `GET /health` returns `{"protocol":"ardy-motion/1","ready":true}` after model load.
- `POST /generate` accepts JSON fields `text`, `duration` (seconds), `seed` and `steps`.
  It returns SOMA77 NPZ bytes as `application/octet-stream`, with frame count,
  encoder source and timings in the JSON `X-ARDY-Metadata` response header.
- When a token is configured, send it in the `Authorization: Bearer` header.
- The server handles one GPU generation at a time and returns `409` when busy.

On the VRChat machine, run `python -m vdvr.live --motion-url http://INFERENCE_HOST:7880`.
