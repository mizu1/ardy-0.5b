#!/usr/bin/env python3
"""Compare ARDY generations produced with two text encoders (no GT motion needed)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def jerk(motion: np.ndarray) -> float:
    accel = np.diff(motion, n=3, axis=0)
    return float(np.abs(accel).mean())


def load(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, help="teacher output root")
    parser.add_argument("--hyp", required=True, help="student output root")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    ref_root, hyp_root = Path(args.ref), Path(args.hyp)
    rows = []
    for ref_file in sorted(ref_root.glob("*/motion.npz")):
        name = ref_file.parent.name
        hyp_file = hyp_root / name / "motion.npz"
        if not hyp_file.exists():
            continue
        ref, hyp = load(ref_file), load(hyp_file)

        ref_joints = ref["posed_joints"] - ref["root_positions"][:, None]
        hyp_joints = hyp["posed_joints"] - hyp["root_positions"][:, None]
        frames = min(len(ref_joints), len(hyp_joints))
        mpjpe_cm = float(np.linalg.norm(ref_joints[:frames] - hyp_joints[:frames], axis=-1).mean() * 100)

        ref_disp = ref["root_positions"][:frames] - ref["root_positions"][0]
        hyp_disp = hyp["root_positions"][:frames] - hyp["root_positions"][0]
        root_cm = float(np.linalg.norm(ref_disp - hyp_disp, axis=-1).mean() * 100)

        ref_contact = ref["foot_contacts"][:frames].astype(np.float32)
        hyp_contact = hyp["foot_contacts"][:frames].astype(np.float32)
        contact = float(np.abs(ref_contact - hyp_contact).mean())

        rows.append(
            {
                "example": name,
                "mpjpe_cm": mpjpe_cm,
                "root_disp_cm": root_cm,
                "contact_disagree": contact,
                "jerk_ref": jerk(ref_joints[:frames]),
                "jerk_hyp": jerk(hyp_joints[:frames]),
            }
        )

    summary = {
        "examples": len(rows),
        "mpjpe_cm_mean": float(np.mean([r["mpjpe_cm"] for r in rows])) if rows else None,
        "mpjpe_cm_p90": float(np.percentile([r["mpjpe_cm"] for r in rows], 90)) if rows else None,
        "root_disp_cm_mean": float(np.mean([r["root_disp_cm"] for r in rows])) if rows else None,
        "contact_disagree_mean": float(np.mean([r["contact_disagree"] for r in rows])) if rows else None,
        "jerk_ratio_mean": float(
            np.mean([r["jerk_hyp"] / (r["jerk_ref"] + 1e-9) for r in rows])
        ) if rows else None,
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    for row in rows:
        print(
            f"{row['example']}  mpjpe={row['mpjpe_cm']:.2f}cm  root={row['root_disp_cm']:.2f}cm  "
            f"contact={row['contact_disagree']:.3f}  jerk_ratio={row['jerk_hyp']/(row['jerk_ref']+1e-9):.2f}"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
