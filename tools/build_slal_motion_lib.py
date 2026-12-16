"""Build a ground-aligned, loop-tiled 50 Hz SuperMimic MotionLib pickle from SLAL_g1 clips.

Reads ``clusters.csv`` + ``SLAL_g1/*.pkl``, applies the same 50 Hz resampling, seamless-loop
detection, min-speed phase alignment, and gimbal-lock-free lateral heading strip as
``FsmPrior``, aligns each clip to the ``g1_head_flex`` MuJoCo ground plane (+5 mm clearance),
and tiles short loops to at least ``--min-loop-frames`` (default 200 = 4.0 s) so every clip
has ample valid starts for ``SuperMimic``'s ``horizon=32`` BPTT and 0.9 s strided goal window.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import joblib
import mujoco
import numpy as np

from supermimic.robot import G1_JOINT_NAMES, DATA_DIR


class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith("numpy._core"):
            module = "numpy.core" + module[len("numpy._core") :]
        return super().find_class(module, name)


def _quat_normalize_wxyz(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-8)
    return (q / norm).astype(np.float32)


def _quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def _quat_from_yaw_wxyz(yaw: float) -> np.ndarray:
    h = 0.5 * float(yaw)
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float32)


def _yaw_from_lateral_wxyz(q_wxyz: np.ndarray) -> float:
    """Gimbal-lock-free heading angle from pelvis +Y lateral axis (matching pelvis_y mode)."""
    w, x, y, z = [float(v) for v in _quat_normalize_wxyz(q_wxyz)]
    # Column 1 of rotation matrix = world direction of body +Y (pelvis left)
    ly_x = 2.0 * (x * y - w * z)
    ly_y = 1.0 - 2.0 * (x * x + z * z)
    # Forward direction orthogonal to left (+Y) in XY plane: (+ly_y, -ly_x)
    return math.atan2(-ly_x, ly_y)


def _strip_heading_lateral_wxyz(qpos: np.ndarray) -> np.ndarray:
    qpos = np.asarray(qpos, dtype=np.float32)
    yaw0 = _yaw_from_lateral_wxyz(qpos[0, 3:7])
    q_inv = _quat_from_yaw_wxyz(-yaw0)
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    xy = qpos[:, :2] - qpos[0:1, :2]
    out = qpos.copy()
    out[:, 0] = c * xy[:, 0] - s * xy[:, 1]
    out[:, 1] = s * xy[:, 0] + c * xy[:, 1]
    out[:, 3:7] = _quat_normalize_wxyz(_quat_mul_wxyz(np.broadcast_to(q_inv, (len(out), 4)), out[:, 3:7]))
    out[0, :2] = 0.0
    return out.astype(np.float32)


def _slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.abs(dot).clip(0.0, 1.0)
    a = alpha[:, None]
    omega = np.arccos(dot)
    sin_o = np.sin(omega)
    use_lerp = sin_o < 1e-4
    w0 = np.where(use_lerp, 1.0 - a, np.sin((1.0 - a) * omega) / np.where(use_lerp, 1.0, sin_o))
    w1 = np.where(use_lerp, a, np.sin(a * omega) / np.where(use_lerp, 1.0, sin_o))
    return _quat_normalize_wxyz(w0 * q0 + w1 * q1)


def _resample_50hz_wxyz(qpos: np.ndarray, src_fps: float, dst_fps: float = 50.0) -> np.ndarray:
    t_src = len(qpos)
    dur = (t_src - 1) / float(src_fps)
    n = max(2, int(round(dur * dst_fps)) + 1)
    t = np.linspace(0.0, t_src - 1, n, dtype=np.float64)
    i0 = np.clip(np.floor(t).astype(np.int64), 0, t_src - 2)
    a = (t - i0).astype(np.float32)
    pos = qpos[i0, :3] * (1.0 - a[:, None]) + qpos[i0 + 1, :3] * a[:, None]
    quat = _slerp_wxyz(qpos[i0, 3:7], qpos[i0 + 1, 3:7], a)
    dof = qpos[i0, 7:] * (1.0 - a[:, None]) + qpos[i0 + 1, 7:] * a[:, None]
    return np.concatenate((pos, quat, dof), axis=-1).astype(np.float32)


def _load_slal_clip_50hz_wxyz(pkl_path: Path) -> tuple[np.ndarray, bool]:
    with pkl_path.open("rb") as f:
        try:
            raw = pickle.load(f)
        except ModuleNotFoundError as exc:
            if "numpy._core" not in str(exc):
                raise
            f.seek(0)
            raw = _NumpyCompatUnpickler(f).load()
    rp = np.asarray(raw["root_pos"], dtype=np.float32)
    rr_xyzw = np.asarray(raw["root_rot"], dtype=np.float32)
    rr_wxyz = _quat_normalize_wxyz(rr_xyzw[:, [3, 0, 1, 2]])
    dof = np.asarray(raw["dof_pos"], dtype=np.float32)
    fps = float(raw.get("fps", 50.0))

    qpos = np.concatenate((rp, rr_wxyz, dof), axis=-1).astype(np.float32)
    if abs(fps - 50.0) > 0.5:
        qpos = _resample_50hz_wxyz(qpos, src_fps=fps, dst_fps=50.0)

    pos_gap = float(np.linalg.norm(qpos[-1, :3] - qpos[0, :3]))
    dof_gap = float(np.linalg.norm(qpos[-1, 7:] - qpos[0, 7:]))
    is_loop = pos_gap < 0.03 and dof_gap < 0.35 and len(qpos) >= 16

    if is_loop:
        if len(qpos) > 16 and pos_gap < 2e-3 and dof_gap < 0.02:
            qpos = qpos[:-1]
        v_w = np.diff(qpos[:, :3], axis=0, prepend=qpos[-1:, :3]) * 50.0
        spd = np.linalg.norm(v_w, axis=-1)
        start_idx = int(np.argmin(spd))
        qpos = np.roll(qpos, -start_idx, axis=0)

    return _strip_heading_lateral_wxyz(qpos), is_loop


class _GroundClearance:
    """Analytic lowest-Z collision query using g1_head_flex MJCF geoms."""

    def __init__(self, mjcf_path: Path):
        tree = ET.parse(mjcf_path)
        root = tree.getroot()
        comp = root.find("compiler")
        if comp is None:
            comp = ET.SubElement(root, "compiler")
        comp.set("meshdir", str(mjcf_path.parent))
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.qpos_adr = [int(self.model.joint(n).qposadr[0]) for n in G1_JOINT_NAMES]
        self.geoms: list[tuple[int, int, np.ndarray, np.ndarray | None]] = []
        for gid in range(self.model.ngeom):
            if int(self.model.geom_contype[gid]) == 0:
                continue
            gtype = int(self.model.geom_type[gid])
            if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            size = self.model.geom_size[gid].copy()
            verts: np.ndarray | None = None
            if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(self.model.geom_dataid[gid])
                vadr = int(self.model.mesh_vertadr[mid])
                vnum = int(self.model.mesh_vertnum[mid])
                verts = self.model.mesh_vert[vadr : vadr + vnum].copy()
            self.geoms.append((gid, gtype, size, verts))

    def lowest_z(self, qpos_wxyz: np.ndarray) -> float:
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[0:3] = qpos_wxyz[0:3]
        q = qpos_wxyz[3:7].astype(np.float64)
        d.qpos[3:7] = q / max(float(np.linalg.norm(q)), 1e-8)
        d.qpos[self.qpos_adr] = qpos_wxyz[7:36]
        mujoco.mj_forward(self.model, d)
        low = float("inf")
        for gid, gtype, size, verts in self.geoms:
            cz = float(d.geom_xpos[gid, 2])
            rz = d.geom_xmat[gid, 6:9]
            if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                assert verts is not None
                gz = cz + float(np.min(verts @ rz))
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                gz = cz - float(size[0])
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                gz = cz - abs(float(rz[2])) * float(size[1]) - float(size[0])
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                sin_t = float(np.sqrt(max(0.0, 1.0 - float(rz[2]) ** 2)))
                gz = cz - abs(float(rz[2])) * float(size[1]) - float(size[0]) * sin_t
            elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                gz = cz - float(np.sum(np.abs(rz) * size))
            else:
                gz = cz - float(np.max(size))
            if gz < low:
                low = gz
        return low

    def clip_ground_shift(self, qpos_seq: np.ndarray, *, clearance: float = 0.005, stride: int = 4) -> float:
        idxs = sorted(set(list(range(0, len(qpos_seq), max(1, stride))) + [int(np.argmin(qpos_seq[:, 2])), len(qpos_seq) - 1]))
        min_z = min(self.lowest_z(qpos_seq[i]) for i in idxs)
        return float(clearance - min_z)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slal-root", type=Path, default=Path.home() / "BFM-Zero/extra_motions/SLAL_g1")
    ap.add_argument("--clusters-csv", type=Path, default=Path.home() / "BFM-Zero/extra_motions/clustering/clusters.csv")
    ap.add_argument("--mjcf", type=Path, default=Path(DATA_DIR) / "g1_head_flex_description/g1_29dof_head_flex.xml")
    ap.add_argument("--output", type=Path, default=Path(DATA_DIR) / "slal_g1_head_flex_50hz.pkl")
    ap.add_argument("--min-loop-frames", type=int, default=200, help="Tile seamless loops to at least this many 50 Hz frames")
    ap.add_argument("--min-nonloop-frames", type=int, default=64, help="Hold tail pose on short non-loop clips to >= this many frames")
    ap.add_argument("--clearance", type=float, default=0.005)
    args = ap.parse_args()

    clearance = _GroundClearance(args.mjcf)
    rows = list(csv.DictReader(args.clusters_csv.open("r", newline="")))

    motion_dict: dict[str, dict[str, Any]] = {}
    manifest_clips: dict[str, dict[str, Any]] = {}
    total_frames = 0
    loop_count = 0
    padded_nonloop = 0

    for row in rows:
        rel_path = str(row["rel_path"])
        raw_slug = str(row["cluster_slug"])
        style_name = "kneel_upright" if raw_slug == "kneel_upright_large" else raw_slug
        clip_key = rel_path.replace("/", "__").replace(".pkl", "")
        pkl_path = args.slal_root / rel_path
        if not pkl_path.is_file():
            raise FileNotFoundError(f"Missing SLAL clip: {pkl_path}")

        qpos_wxyz, is_loop = _load_slal_clip_50hz_wxyz(pkl_path)
        orig_len = int(len(qpos_wxyz))

        z_shift = clearance.clip_ground_shift(qpos_wxyz, clearance=args.clearance, stride=4)
        qpos_wxyz[:, 2] += z_shift

        if is_loop:
            loop_count += 1
            repeat_n = max(1, int(math.ceil(args.min_loop_frames / orig_len)))
            q_out = np.tile(qpos_wxyz, (repeat_n, 1))
        else:
            repeat_n = 1
            if orig_len < args.min_nonloop_frames:
                padded_nonloop += 1
                pad = np.repeat(qpos_wxyz[-1:], args.min_nonloop_frames - orig_len, axis=0)
                q_out = np.concatenate((qpos_wxyz, pad), axis=0)
            else:
                q_out = qpos_wxyz

        # Convert WXYZ -> XYZW for MotionLib.from_file()
        root_rot_xyzw = q_out[:, [4, 5, 6, 3]].astype(np.float32)
        motion_dict[clip_key] = {
            "root_trans_offset": q_out[:, 0:3].astype(np.float32),
            "root_rot": root_rot_xyzw,
            "dof": q_out[:, 7:36].astype(np.float32),
            "fps": 50.0,
        }
        manifest_clips[clip_key] = {
            "rel_path": rel_path,
            "style_name": style_name,
            "raw_cluster_slug": raw_slug,
            "is_loop": bool(is_loop),
            "cycle_frames": orig_len,
            "tiled_frames": int(len(q_out)),
            "repeat_n": int(repeat_n),
            "z_shift_m": round(float(z_shift), 5),
            "min_root_z_m": round(float(q_out[:, 2].min()), 4),
            "max_root_z_m": round(float(q_out[:, 2].max()), 4),
        }
        total_frames += len(q_out)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(motion_dict, args.output, compress=3)
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest = {
        "slal_root": str(args.slal_root),
        "clusters_csv": str(args.clusters_csv),
        "mjcf": str(args.mjcf),
        "num_clips": len(motion_dict),
        "num_loops": loop_count,
        "num_padded_nonloops": padded_nonloop,
        "total_frames": total_frames,
        "fps": 50.0,
        "min_loop_frames": args.min_loop_frames,
        "min_nonloop_frames": args.min_nonloop_frames,
        "clearance_m": args.clearance,
        "clips": manifest_clips,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[build_slal_motion_lib] Saved {len(motion_dict)} clips ({loop_count} loops, {padded_nonloop} padded non-loops, "
        f"total_frames={total_frames}) -> {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
