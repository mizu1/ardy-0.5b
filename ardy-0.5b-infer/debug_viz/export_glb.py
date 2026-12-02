"""Export an ARDY motion as a skinned glTF (.glb) with an animation clip.

The SOMA skin (77-joint rig, 18k vertices) is baked into a standard glTF skin, so any
viewer (three.js, Blender, model-viewer) can play the motion on a real character mesh.

    python export_glb.py --motion motion.npz --out www/motion.glb
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
DEFAULT_SKIN = Path(r"D:\ProgramProject\ARDY\ardy\assets\skeletons\somaskel77\skin_standard.npz")
DEFAULT_PARENTS = HERE.parent / "assets" / "soma77_parents.json"

FLOAT = 5126
USHORT = 5123
UBYTE = 5121
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963


class Builder:
    def __init__(self):
        self.buffer = bytearray()
        self.buffer_views = []
        self.accessors = []

    def add_view(self, data: bytes, target=None):
        while len(self.buffer) % 4:
            self.buffer.append(0)
        offset = len(self.buffer)
        self.buffer.extend(data)
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target:
            view["target"] = target
        self.buffer_views.append(view)
        return len(self.buffer_views) - 1

    def add_accessor(self, array, component_type, type_name, target=None, minmax=False):
        array = np.ascontiguousarray(array)
        view = self.add_view(array.tobytes(), target)
        acc = {
            "bufferView": view,
            "componentType": component_type,
            "count": int(array.shape[0]),
            "type": type_name,
        }
        if minmax:
            acc["min"] = np.atleast_1d(array.min(axis=0)).astype(float).tolist()
            acc["max"] = np.atleast_1d(array.max(axis=0)).astype(float).tolist()
        self.accessors.append(acc)
        return len(self.accessors) - 1


def vertex_normals(vertices, faces):
    normals = np.zeros_like(vertices, dtype=np.float64)
    tri = vertices[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    length = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    return (normals / length).astype(np.float32)


def local_transforms(joints, rotations, parents):
    count = joints.shape[0]
    world = np.zeros((count, 4, 4), dtype=np.float64)
    world[:, :3, :3] = rotations
    world[:, :3, 3] = joints
    world[:, 3, 3] = 1.0
    local = np.zeros_like(world)
    for i in range(count):
        parent = parents[i]
        local[i] = world[i] if parent < 0 else np.linalg.inv(world[parent]) @ world[i]
    return local


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skin", type=Path, default=DEFAULT_SKIN)
    parser.add_argument("--parents", type=Path, default=DEFAULT_PARENTS)
    args = parser.parse_args()

    data = np.load(args.motion, allow_pickle=True)
    joints_all = np.asarray(data["posed_joints"], dtype=np.float64)
    if joints_all.ndim == 4:
        joints_all = joints_all[0]
    rots_all = np.asarray(data["global_rot_mats"], dtype=np.float64)
    if rots_all.ndim == 5:
        rots_all = rots_all[0]
    fps = float(data["fps"]) if "fps" in data else 30.0
    frames = joints_all.shape[0]

    skin_data = np.load(args.skin, allow_pickle=True)
    bind = skin_data["bind_rig_transform"].astype(np.float64)
    vertices = np.asarray(skin_data["bind_vertices"], dtype=np.float32)
    faces = np.asarray(skin_data["faces"], dtype=np.int64)
    idx = np.asarray(skin_data["lbs_indices"], dtype=np.int64)
    weights = np.asarray(skin_data["lbs_weights"], dtype=np.float64)
    parents = json.loads(Path(args.parents).read_text(encoding="utf-8"))["parents"]
    names = json.loads(Path(args.parents).read_text(encoding="utf-8"))["names"]
    bind_names = [str(n) for n in skin_data["rig_joint_names"]]
    assert bind_names == names, "rig joint order mismatch"

    # keep 4 strongest influences
    order = np.argsort(-weights, axis=1)[:, :4]
    top_idx = np.take_along_axis(idx, order, axis=1).astype(np.uint8)
    top_w = np.take_along_axis(weights, order, axis=1)
    top_w = (top_w / np.clip(top_w.sum(axis=1, keepdims=True), 1e-9, None)).astype(np.float32)

    normals = vertex_normals(vertices, faces)
    inverse_bind = np.linalg.inv(bind).transpose(0, 2, 1).reshape(-1, 16).astype(np.float32)

    times = (np.arange(frames) / fps).astype(np.float32)
    locals_ = np.stack([local_transforms(joints_all[t], rots_all[t], parents) for t in range(frames)])

    builder = Builder()
    pos_acc = builder.add_accessor(vertices, FLOAT, "VEC3", ARRAY_BUFFER, minmax=True)
    nrm_acc = builder.add_accessor(normals, FLOAT, "VEC3", ARRAY_BUFFER)
    joints_acc = builder.add_accessor(top_idx, UBYTE, "VEC4", ARRAY_BUFFER)
    weights_acc = builder.add_accessor(top_w, FLOAT, "VEC4", ARRAY_BUFFER)
    index_acc = builder.add_accessor(faces.reshape(-1).astype(np.uint16), USHORT, "SCALAR", ELEMENT_ARRAY_BUFFER)
    ibm_acc = builder.add_accessor(inverse_bind, FLOAT, "MAT4")
    time_acc = builder.add_accessor(times, FLOAT, "SCALAR", minmax=True)

    translation_acc = []
    rotation_acc = []
    for joint in range(len(names)):
        translations = locals_[:, joint, :3, 3].astype(np.float32)
        translation_acc.append(builder.add_accessor(translations, FLOAT, "VEC3"))
        quats = Rotation.from_matrix(locals_[:, joint, :3, :3]).as_quat().astype(np.float32)
        rotation_acc.append(builder.add_accessor(quats, FLOAT, "VEC4"))

    nodes = [{"name": names[i]} for i in range(len(names))]
    children = [[] for _ in names]
    for i, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(i)
    for i in range(len(names)):
        if children[i]:
            nodes[i]["children"] = children[i]
    mesh_node = {"name": "SOMA", "mesh": 0, "skin": 0}
    nodes.append(mesh_node)
    mesh_node_index = len(nodes) - 1

    samplers = []
    channels = []
    for joint in range(len(names)):
        samplers.append({"input": time_acc, "output": translation_acc[joint], "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": joint, "path": "translation"}})
    for joint in range(len(names)):
        samplers.append({"input": time_acc, "output": rotation_acc[joint], "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": joint, "path": "rotation"}})

    gltf = {
        "asset": {"version": "2.0", "generator": "ardy-0.5b export_glb.py"},
        "scene": 0,
        "scenes": [{"nodes": [0, mesh_node_index]}],
        "nodes": nodes,
        "meshes": [
            {
                "name": "SOMA",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": nrm_acc,
                            "JOINTS_0": joints_acc,
                            "WEIGHTS_0": weights_acc,
                        },
                        "indices": index_acc,
                        "material": 0,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "toon",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.55, 0.66, 0.85, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.75,
                },
                "doubleSided": False,
            }
        ],
        "skins": [{"joints": list(range(len(names))), "inverseBindMatrices": ibm_acc, "skeleton": 0}],
        "animations": [{"name": "motion", "samplers": samplers, "channels": channels}],
        "accessors": builder.accessors,
        "bufferViews": builder.buffer_views,
        "buffers": [{"byteLength": len(builder.buffer)}],
    }

    json_chunk = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((4 - len(json_chunk) % 4) % 4)
    binary = bytes(builder.buffer)
    binary += b"\x00" * ((4 - len(binary) % 4) % 4)

    total = 12 + 8 + len(json_chunk) + 8 + len(binary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as handle:
        handle.write(struct.pack("<4sII", b"glTF", 2, total))
        handle.write(struct.pack("<I4s", len(json_chunk), b"JSON"))
        handle.write(json_chunk)
        handle.write(struct.pack("<I4s", len(binary), b"BIN\x00"))
        handle.write(binary)

    print(
        f"wrote {args.out} ({args.out.stat().st_size/1e6:.2f} MB, {frames} frames @ {fps:.0f} fps, "
        f"{len(names)} joints, {len(faces)} tris)"
    )


if __name__ == "__main__":
    main()
