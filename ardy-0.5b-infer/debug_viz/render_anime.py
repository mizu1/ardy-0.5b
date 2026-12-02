"""Cel-shaded (anime-style) renderer for ARDY motions using the SOMA skinned mesh.

Pure numpy + matplotlib; no torch / OpenGL required.

    python render_anime.py --motion motion.npz --out anime.gif
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: E402
from PIL import Image  # noqa: E402

DEFAULT_SKIN = Path(r"D:\ProgramProject\ARDY\ardy\assets\skeletons\somaskel77\skin_standard.npz")

PALETTE = np.array(
    [
        [0.15, 0.17, 0.24],
        [0.33, 0.38, 0.52],
        [0.55, 0.62, 0.78],
        [0.92, 0.95, 1.00],
    ]
)
LIGHT = np.array([0.35, 0.55, 0.75])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def load_skin(path: Path):
    data = np.load(path, allow_pickle=True)
    bind = data["bind_rig_transform"].astype(np.float32)
    bind_inv = np.linalg.inv(bind)
    return {
        "vertices": data["bind_vertices"].astype(np.float32),
        "faces": data["faces"].astype(np.int64),
        "bind_inv": bind_inv,
        "idx": data["lbs_indices"].astype(np.int64),
        "weights": data["lbs_weights"].astype(np.float32),
    }


def skin_vertices(skin, joints, rotations):
    count = joints.shape[0]
    transforms = np.zeros((count, 4, 4), dtype=np.float32)
    transforms[:, :3, :3] = rotations
    transforms[:, :3, 3] = joints
    transforms[:, 3, 3] = 1.0
    skinning = transforms @ skin["bind_inv"]

    idx = skin["idx"]
    weights = skin["weights"]
    verts = skin["vertices"]
    mixed = np.einsum("vkij,vk->vij", skinning[idx], weights)
    homogeneous = np.concatenate([verts, np.ones((verts.shape[0], 1), dtype=np.float32)], axis=1)
    return np.einsum("vij,vj->vi", mixed, homogeneous)[:, :3]


def decimate(skin, grid: float):
    """Cheap vertex clustering decimation (grid in metres)."""
    if grid <= 0:
        return skin
    verts = skin["vertices"]
    keys = np.round(verts / grid).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    new_verts = np.zeros((counts.shape[0], 3), dtype=np.float32)
    np.add.at(new_verts, inverse, verts)
    new_verts /= counts[:, None]
    faces = inverse[skin["faces"]]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[keep]
    faces = np.unique(np.sort(faces, axis=1), axis=0)
    return {
        "vertices": new_verts,
        "faces": faces,
        "bind_inv": skin["bind_inv"],
        "idx": skin["idx"][np.unique(inverse, return_index=True)[1]],
        "weights": skin["weights"][np.unique(inverse, return_index=True)[1]],
        "_map": inverse,
    }


def render(motion_path: Path, out_path: Path, skin_path: Path, grid: float, fps: float, max_frames: int, size: float, dpi: int):
    data = np.load(motion_path, allow_pickle=True)
    joints_all = np.asarray(data["posed_joints"], dtype=np.float32)
    if joints_all.ndim == 4:
        joints_all = joints_all[0]
    rots_all = np.asarray(data["global_rot_mats"], dtype=np.float32)
    if rots_all.ndim == 5:
        rots_all = rots_all[0]
    src_fps = float(data["fps"]) if "fps" in data else 30.0

    skin = load_skin(skin_path)
    if grid > 0:
        clustered = decimate(skin, grid)
        remap = clustered["_map"]
        skin = clustered

    stride = max(1, int(round(src_fps / fps)))
    frames = list(range(0, joints_all.shape[0], stride))
    if len(frames) > max_frames:
        step = int(np.ceil(len(frames) / max_frames))
        frames = frames[::step]

    images = []
    for frame in frames:
        joints = joints_all[frame]
        rots = rots_all[frame]
        if "remap" in skin:
            pass
        verts = skin_vertices(skin, joints, rots)
        faces = skin["faces"]
        tri = verts[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        norm = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
        normals = normals / norm
        intensity = np.clip(normals @ LIGHT, 0.0, 1.0)
        band = np.clip((intensity * len(PALETTE)).astype(int), 0, len(PALETTE) - 1)
        colors = PALETTE[band]

        fig = plt.figure(figsize=(size, size), dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        fig.patch.set_facecolor("#f7f8fb")
        ax.set_facecolor("#f7f8fb")
        poly = Poly3DCollection(tri, facecolors=colors, edgecolors="none", linewidths=0)
        ax.add_collection3d(poly)

        # silhouette-ish outline: edges between front/back facing triangles
        facing = normals[:, 2] > 0
        edge_faces = {}
        for fi, (a, b, c) in enumerate(faces):
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                edge_faces.setdefault(key, []).append(fi)
        segs = []
        for (u, v), fs in edge_faces.items():
            if len(fs) == 2 and facing[fs[0]] != facing[fs[1]]:
                segs.append([verts[u], verts[v]])
        if segs:
            ax.add_collection3d(Line3DCollection(segs, colors="#1b1f2a", linewidths=1.0))

        pts = verts
        ax.set_xlim(pts[:, 0].min() - 0.2, pts[:, 0].max() + 0.2)
        ax.set_ylim(pts[:, 2].min() - 0.2, pts[:, 2].max() + 0.2)
        ax.set_zlim(max(0.0, pts[:, 1].min() - 0.2), pts[:, 1].max() + 0.2)
        ax.set_box_aspect((np.ptp(pts[:, 0]) + 0.4, np.ptp(pts[:, 2]) + 0.4, np.ptp(pts[:, 1]) + 0.4))
        ax.view_init(elev=8, azim=-72)
        ax.set_axis_off()
        fig.canvas.draw()
        buffer = np.asarray(fig.canvas.buffer_rgba())
        images.append(Image.fromarray(buffer[..., :3].copy()))
        plt.close(fig)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out_path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f"wrote {out_path} ({len(images)} frames)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skin", type=Path, default=DEFAULT_SKIN)
    parser.add_argument("--grid", type=float, default=0.015, help="vertex clustering size in metres (0 = no decimation)")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--size", type=float, default=3.6)
    parser.add_argument("--dpi", type=int, default=100)
    args = parser.parse_args()
    render(args.motion, args.out, args.skin, args.grid, args.fps, args.max_frames, args.size, args.dpi)


if __name__ == "__main__":
    main()
