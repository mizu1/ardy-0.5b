"""Generate one motion with ARDY (SOMA checkpoint) conditioned on a student vector.

Run inside the ARDY environment:

    python generate_motion.py --vectors vec.npz --text "a person walks" --out motion.npz
"""

import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import config  # noqa: E402

import student_encoder  # noqa: E402


def patch_presets():
    lm = importlib.import_module("ardy.model.load_model")
    lm.TEXT_ENCODER_PRESETS["student"] = {
        "target": "student_encoder.RuntimeTextEncoder",
        "kwargs": {"dim": 4096, "dtype": "bfloat16", "device": "auto"},
    }
    os.environ["TEXT_ENCODER"] = "student"


def default_history_frames(fps: float, horizon: int, patch: int) -> int:
    max_window = (int(10 * fps) // patch) * patch
    return ((max_window - horizon) // patch) * patch


class ArdyStudentGenerator:
    def __init__(self, model_name: str = None, checkpoints_dir: Path = None, device: str = "cuda:0"):
        patch_presets()
        from ardy.model import load_model
        from ardy.model.registry import resolve_model_name

        self.device = device if torch.cuda.is_available() else "cpu"
        self.model_name = model_name or config.MODEL_NAME
        resolved = resolve_model_name(self.model_name, checkpoints_dir=str(checkpoints_dir or config.CHECKPOINTS_DIR))
        self.model = load_model(
            resolved,
            device=self.device,
            checkpoints_dir=str(checkpoints_dir or config.CHECKPOINTS_DIR),
            text_encoder_mode="local",
        )
        self.resolved_name = resolved

    def set_vectors(self, texts, vectors):
        self.model.text_encoder.set_vectors(texts, vectors)

    def generate(self, text: str, duration: float = 5.0, seed: int = 0, diffusion_steps: int = 10, postprocess: bool = True):
        from ardy.motion_rep.tools import length_to_mask
        from ardy.postprocess import post_process_motion
        from ardy.skeleton import SOMASkeleton30
        from ardy.tools import seed_everything, to_numpy

        model = self.model
        fps = model.motion_rep.fps
        num_frames = int(duration * fps)
        patch = model.num_frames_per_token
        history = default_history_frames(fps, model.gen_horizon_len, patch)

        seed_everything(int(seed))
        lengths = torch.tensor([num_frames], device=self.device)
        with torch.no_grad():
            motion = model(
                [text],
                num_frames,
                num_denoising_steps=int(diffusion_steps),
                pad_mask=length_to_mask(lengths),
                first_heading_angle=torch.zeros(1, device=self.device),
                motion_mask=None,
                observed_motion=None,
                cfg_weight=(2.0, 2.0),
                crop_history_length=history,
            )
            output = model.motion_rep.inverse(motion, is_normalized=True)

        if postprocess and "g1" not in self.resolved_name.lower():
            output.update(
                post_process_motion(
                    output["local_rot_mats"],
                    output["root_positions"],
                    output["foot_contacts"],
                    model.skeleton,
                    constraint_lst=None,
                )
            )
        if isinstance(model.skeleton, SOMASkeleton30):
            output = model.skeleton.output_to_SOMASkeleton77(output)

        arrays = {key: np.asarray(value) for key, value in to_numpy(output).items()}
        arrays["fps"] = np.asarray(fps)
        arrays["text"] = np.asarray(text)
        return arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--text", default=None)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--diffusion-steps", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--checkpoints-dir", type=Path, default=None)
    parser.add_argument("--no-postprocess", action="store_true")
    args = parser.parse_args()

    payload = np.load(args.vectors, allow_pickle=True)
    texts = [str(t) for t in payload["texts"]]
    text = args.text or texts[0]
    index = {t: i for i, t in enumerate(texts)}
    vectors = [payload["vectors"][index[text]] if text in index else payload["vectors"][0]]

    generator = ArdyStudentGenerator(args.model, args.checkpoints_dir)
    generator.set_vectors([text], vectors)
    arrays = generator.generate(text, args.duration, args.seed, args.diffusion_steps, not args.no_postprocess)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    print(f"saved {args.out} ({arrays['posed_joints'].shape[1]} frames)")


if __name__ == "__main__":
    main()
