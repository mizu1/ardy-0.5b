"""Render an ARDY motion (.npz with posed_joints) into a GIF with matplotlib (no torch needed)."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets" / "soma77_parents.json"


def load_skeleton():
    data = json.loads(ASSETS.read_text(encoding="utf-8"))
    return data["names"], data["parents"]


def color_for(name: str) -> str:
    if "Left" in name:
        return "#4fc3f7"
    if "Right" in name:
        return "#ffb74d"
    return "#e0e0e0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--max-frames", type=int, default=80)
    parser.add_argument("--elev", type=float, default=12.0)
    parser.add_argument("--azim", type=float, default=-70.0)
    parser.add_argument("--size", type=float, default=4.0)
    parser.add_argument("--dpi", type=int, default=95)
    args = parser.parse_args()

    data = np.load(args.motion, allow_pickle=True)
    joints = np.asarray(data["posed_joints"], dtype=np.float32)
    if joints.ndim == 4:
        joints = joints[0]
    fps = float(data["fps"]) if "fps" in data else 30.0
    names, parents = load_skeleton()

    stride = max(1, int(round(fps / args.fps)))
    frames = range(0, joints.shape[0], stride)
    if len(list(frames)) > args.max_frames:
        step = int(np.ceil(len(list(frames)) / args.max_frames))
        frames = range(0, joints.shape[0], stride * step)

    flat = joints.reshape(-1, 3)
    x, y, z = flat[:, 0], flat[:, 1], flat[:, 2]
    margin = 0.35
    xlim = (x.min() - margin, x.max() + margin)
    zlim = (z.min() - margin, z.max() + margin)
    ylim = (max(0.0, y.min() - 0.15), y.max() + 0.25)

    edges = [(child, parent, color_for(names[child])) for child, parent in enumerate(parents) if parent >= 0]
    images = []

    for frame in frames:
        points = joints[frame]
        fig = plt.figure(figsize=(args.size, args.size), dpi=args.dpi)
        ax = fig.add_subplot(111, projection="3d")
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#0d1117")
        for child, parent, color in edges:
            xs = [points[parent, 0], points[child, 0]]
            ys = [points[parent, 1], points[child, 1]]
            zs = [points[parent, 2], points[child, 2]]
            ax.plot(xs, zs, ys, color=color, linewidth=1.6, solid_capstyle="round")
        ax.scatter(points[:, 0], points[:, 2], points[:, 1], s=4, color="#ffffff", alpha=0.65, depthshade=False)

        ax.set_xlim(*xlim)
        ax.set_ylim(*zlim)
        ax.set_zlim(*ylim)
        ax.set_box_aspect((xlim[1] - xlim[0], zlim[1] - zlim[0], ylim[1] - ylim[0]))
        ax.view_init(elev=args.elev, azim=args.azim)
        ax.set_axis_off()
        fig.canvas.draw()
        buffer = np.asarray(fig.canvas.buffer_rgba())
        images.append(Image.fromarray(buffer[..., :3].copy()))
        plt.close(fig)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    duration = int(1000 / args.fps)
    images[0].save(
        args.out,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )
    print(f"wrote {args.out} ({len(images)} frames, {duration} ms/frame)")


if __name__ == "__main__":
    main()
