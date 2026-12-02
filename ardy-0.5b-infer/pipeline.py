"""End-to-end text -> motion -> GIF for the ARDY-0.5B stack.

Run with the ARDY python environment:

    python pipeline.py "a person walks forward and stops" --out samples/walk.gif
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import config  # noqa: E402
from generate_motion import ArdyStudentGenerator  # noqa: E402


def encode_prompts(texts, out_npz: Path, device: str = "cpu"):
    """Use the persistent encoder service when available, else spawn a one-shot encoder."""
    try:
        import urllib.request

        request = urllib.request.Request(
            config.ENCODER_URL.rstrip("/") + "/embed",
            data=json.dumps({"texts": texts}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = json.loads(response.read())
        vectors = np.asarray(payload["vectors"], dtype=np.float32)
        np.savez(out_npz, texts=np.array(texts), vectors=vectors)
        return np.load(out_npz, allow_pickle=True), "service"
    except Exception:
        pass

    cmd = [
        config.LLM2VEC_PY,
        str(REPO / "encode_text.py"),
        "--student-dir",
        str(config.STUDENT_DIR),
        "--out",
        str(out_npz),
        "--device",
        device,
    ]
    for text in texts:
        cmd.extend(["--text", text])
    env = dict(os.environ, PYTHONPATH=config.LLM2VEC_PYTHONPATH, HF_HUB_OFFLINE="1")
    subprocess.run(cmd, check=True, env=env, cwd=REPO)
    return np.load(out_npz, allow_pickle=True), "subprocess"


def render(motion_npz: Path, out_gif: Path, fps: float = 20.0):
    cmd = [
        config.BASE_PY,
        str(REPO / "render_gif.py"),
        "--motion",
        str(motion_npz),
        "--out",
        str(out_gif),
        "--fps",
        str(fps),
    ]
    subprocess.run(cmd, check=True, cwd=REPO)
    return out_gif


def generate_clip(text, duration, seed, diffusion_steps, vector_path, generator):
    """Encode a prompt and generate motion arrays without rendering."""
    started = time.perf_counter()
    payload, encoder_source = encode_prompts([text], vector_path)
    with payload:
        vectors = [payload["vectors"][0]]
    encode_s = time.perf_counter() - started

    started = time.perf_counter()
    generator.set_vectors([text], vectors)
    arrays = generator.generate(text, duration, seed, diffusion_steps)
    generate_s = time.perf_counter() - started
    return arrays, encoder_source, {"encode_s": round(encode_s, 3), "generate_s": round(generate_s, 3)}


def run(
    text: str,
    duration: float = 5.0,
    seed: int = 0,
    diffusion_steps: int = 10,
    out_gif: Path | None = None,
    fps: float = 20.0,
    generator: ArdyStudentGenerator | None = None,
    model: str | None = None,
    checkpoints_dir: Path | None = None,
    tag: str | None = None,
):
    """Encode, generate, render; returns paths plus per-stage timings."""
    text = (text or "").strip() or "a person walks forward"
    work = config.WORK_DIR / "pipeline"
    work.mkdir(parents=True, exist_ok=True)
    digest = tag or str(abs(hash((text, duration, seed, diffusion_steps))) % (10**10))
    vec_path = work / f"vectors_{digest}.npz"
    motion_path = work / f"motion_{digest}.npz"
    gif_path = Path(out_gif) if out_gif else work / f"motion_{digest}.gif"
    if not gif_path.is_absolute():
        gif_path = REPO / gif_path

    started = time.perf_counter()
    t_load = 0.0
    if generator is None:
        generator = ArdyStudentGenerator(model, checkpoints_dir)
        t_load = time.perf_counter() - started

    arrays, encoder_source, generation = generate_clip(text, duration, seed, diffusion_steps, vec_path, generator)
    started = time.perf_counter()
    np.savez(motion_path, **arrays)
    t_generate = generation["generate_s"] + time.perf_counter() - started

    started = time.perf_counter()
    render(motion_path, gif_path, fps)
    t_render = time.perf_counter() - started

    timings = {
        "model_load_s": round(t_load, 3),
        "encode_s": generation["encode_s"],
        "generate_s": round(t_generate, 3),
        "render_s": round(t_render, 3),
        "total_s": round(t_load + generation["encode_s"] + t_generate + t_render, 3),
    }
    return {
        "gif": str(gif_path),
        "motion": str(motion_path),
        "frames": int(np.asarray(arrays["posed_joints"]).shape[-2]),
        "timings": timings,
        "encoder": encoder_source,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--diffusion-steps", type=int, default=10)
    parser.add_argument("--out", type=Path, default=REPO / "samples" / "motion.gif")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--model", default=None)
    parser.add_argument("--checkpoints-dir", type=Path, default=None)
    args = parser.parse_args()

    result = run(
        args.text,
        args.duration,
        args.seed,
        args.diffusion_steps,
        args.out,
        args.fps,
        model=args.model,
        checkpoints_dir=args.checkpoints_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
