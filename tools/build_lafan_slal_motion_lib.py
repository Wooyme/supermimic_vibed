"""Build a combined 50 Hz SuperMimic MotionLib pickle from LAFAN1 G1 + SLAL Physics-Cleaned clips.

Combines:
1. LAFAN1 G1 CSV motions (40 clips, stored at native 30 Hz so ``MotionLib`` resamples them
   identically to ``MotionLib.from_dir("data/lafan1_g1")``).
2. SLAL Physics-Cleaned G1 Head-Flex single-cycle clips (50 Hz), applying smooth SE(2)-chained
   periodic tiling for closable loops so every periodic clip reaches at least ``--min-loop-frames``
   (default 300 = 6.0 s) with C1-continuous position, orientation, and joint seams.

Also emits a companion SLAL-only tiled pickle (for fast SLAL-only evaluation) and a JSON manifest
recording per-clip lineage, seam quality metrics, and LAFAN1/SLAL frame/bin balance.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import pickle
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from supermimic.robot import DATA_DIR


DEFAULT_LAFAN_DIR = Path(DATA_DIR) / "lafan1_g1"
DEFAULT_SLAL_DIR = (
    Path.home()
    / "robot/FsmPrior/assets/datasets/g1_head_flex/slal/phys_cleaned_k80_lim30_v1/data"
)
DEFAULT_OUTPUT = Path(DATA_DIR) / "lafan1_slal_phys_cleaned_g1_head_flex_50hz.pkl"
DEFAULT_SLAL_ONLY_OUTPUT = Path(DATA_DIR) / "slal_phys_cleaned_g1_head_flex_tiled_50hz.pkl"


def _quat_normalize_wxyz(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-8)
    return (q / norm).astype(np.float64)


def _quat_align_hemisphere(q: np.ndarray) -> np.ndarray:
    out = np.asarray(q, dtype=np.float64).copy()
    for t in range(1, len(out)):
        if float(np.dot(out[t - 1], out[t])) < 0.0:
            out[t] = -out[t]
    return out


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    out = np.asarray(q, dtype=np.float64).copy()
    out[..., 1:] = -out[..., 1:]
    return out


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


def _quat_from_yaw_wxyz(yaw: np.ndarray | float) -> np.ndarray:
    half = 0.5 * np.asarray(yaw, dtype=np.float64)
    zeros = np.zeros_like(half)
    return np.stack((np.cos(half), zeros, zeros, np.sin(half)), axis=-1)


def _quat_from_rotvec_wxyz(rotvec: np.ndarray) -> np.ndarray:
    rv = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * angle
    # sin(half) / angle -> 0.5 as angle -> 0
    scale = np.where(angle > 1e-6, np.sin(half) / np.where(angle > 1e-6, angle, 1.0), 0.5 - (angle * angle) / 48.0)
    return _quat_normalize_wxyz(np.concatenate((np.cos(half), rv * scale), axis=-1))


def _quat_to_rotvec_wxyz(q: np.ndarray) -> np.ndarray:
    qn = _quat_normalize_wxyz(q)
    # Shortest arc hemisphere
    sign = np.where(qn[..., :1] < 0.0, -1.0, 1.0)
    qn = qn * sign
    v = qn[..., 1:]
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    w = np.clip(qn[..., :1], -1.0, 1.0)
    angle = 2.0 * np.arctan2(v_norm, w)
    scale = np.where(v_norm > 1e-8, angle / np.where(v_norm > 1e-8, v_norm, 1.0), 2.0)
    return v * scale


def _yaw_from_lateral_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    """Gimbal-lock-free heading angle from pelvis +Y lateral axis (matching pelvis_y mode)."""
    qn = _quat_normalize_wxyz(q_wxyz)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    ly_x = 2.0 * (x * y - w * z)
    ly_y = 1.0 - 2.0 * (x * x + z * z)
    return np.arctan2(-ly_x, ly_y)


def tile_periodic_se2_wxyz(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    dof_pos: np.ndarray,
    *,
    min_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Seamlessly tile a single-cycle 50 Hz clip using SE(2) chaining + centered pose closure.

    - Root XY and yaw accumulate across cycles at the physical cycle displacement (zero seam jump).
    - Tiny residual seam discrepancies in root Z, tilt orientation, and 29 DoF joint positions
      are closed via a zero-mean linear ramp across the cycle so frame ``L`` matches frame ``0``
      with C1 continuity and zero average-pose shift.
    """
    p = np.asarray(root_pos, dtype=np.float64)
    q = _quat_align_hemisphere(_quat_normalize_wxyz(root_quat_wxyz))
    dof = np.asarray(dof_pos, dtype=np.float64)
    L = len(p)
    assert L >= 2

    # Decompose root orientation into continuous pelvis_y yaw + heading-free tilt
    yaw = np.unwrap(_yaw_from_lateral_wxyz(q))
    q_tilt = _quat_align_hemisphere(_quat_normalize_wxyz(_quat_mul_wxyz(_quat_from_yaw_wxyz(-yaw), q)))

    # 1-step boundary extrapolation using average of start/end velocities
    v_xy = 0.5 * ((p[1, :2] - p[0, :2]) + (p[-1, :2] - p[-2, :2]))
    v_z = 0.5 * ((p[1, 2] - p[0, 2]) + (p[-1, 2] - p[-2, 2]))
    v_dof = 0.5 * ((dof[1] - dof[0]) + (dof[-1] - dof[-2]))
    dyaw_step = 0.5 * ((yaw[1] - yaw[0]) + (yaw[-1] - yaw[-2]))

    rv_start = _quat_to_rotvec_wxyz(_quat_mul_wxyz(q_tilt[1], _quat_conj_wxyz(q_tilt[0])))
    rv_end = _quat_to_rotvec_wxyz(_quat_mul_wxyz(q_tilt[-1], _quat_conj_wxyz(q_tilt[-2])))
    q_tilt_next = _quat_normalize_wxyz(_quat_mul_wxyz(_quat_from_rotvec_wxyz(0.5 * (rv_start + rv_end)), q_tilt[-1]))

    p_next_xy = p[-1, :2] + v_xy
    z_next = p[-1, 2] + v_z
    dof_next = dof[-1] + v_dof
    yaw_next = yaw[-1] + dyaw_step

    # Non-SE(2) closure residuals between extrapolated frame L and frame 0
    err_z = z_next - p[0, 2]
    err_dof = dof_next - dof[0]
    err_tilt_rv = _quat_to_rotvec_wxyz(_quat_mul_wxyz(q_tilt_next, _quat_conj_wxyz(q_tilt[0])))

    # Zero-mean ramp across the cycle: u(0) = -0.5, u(L) = +0.5 -> closes frame L onto frame 0
    u = (np.arange(L, dtype=np.float64) / float(L)) - 0.5
    z_c = p[:, 2] - u * err_z
    dof_c = dof - u[:, None] * err_dof[None, :]
    q_corr = _quat_from_rotvec_wxyz(-u[:, None] * err_tilt_rv[None, :])
    q_tilt_c = _quat_align_hemisphere(_quat_normalize_wxyz(_quat_mul_wxyz(q_corr, q_tilt)))
    q_c = _quat_align_hemisphere(_quat_normalize_wxyz(_quat_mul_wxyz(_quat_from_yaw_wxyz(yaw), q_tilt_c)))

    # SE(2) per-cycle displacement in frame-0 world coordinates
    cycle_dxy = p_next_xy - p[0, :2]
    cycle_dyaw = float(yaw_next - yaw[0])
    p0_xy = p[0, :2]
    rel_xy = p[:, :2] - p0_xy[None, :]

    repeat_n = max(1, int(math.ceil(int(min_frames) / float(L))))
    ps_out: list[np.ndarray] = []
    qs_out: list[np.ndarray] = []
    dofs_out: list[np.ndarray] = []

    acc_xy = p0_xy.copy()
    acc_yaw = 0.0
    for _ in range(repeat_n):
        c, s = math.cos(acc_yaw), math.sin(acc_yaw)
        xy_k = np.empty_like(rel_xy)
        xy_k[:, 0] = c * rel_xy[:, 0] - s * rel_xy[:, 1] + acc_xy[0]
        xy_k[:, 1] = s * rel_xy[:, 0] + c * rel_xy[:, 1] + acc_xy[1]
        p_k = np.concatenate((xy_k, z_c[:, None]), axis=-1)
        q_k = _quat_mul_wxyz(_quat_from_yaw_wxyz(acc_yaw), q_c)
        ps_out.append(p_k)
        qs_out.append(q_k)
        dofs_out.append(dof_c)

        # Advance cumulative SE(2) origin for the next cycle
        dx_rot = c * cycle_dxy[0] - s * cycle_dxy[1]
        dy_rot = s * cycle_dxy[0] + c * cycle_dxy[1]
        acc_xy = acc_xy + np.array([dx_rot, dy_rot], dtype=np.float64)
        acc_yaw += cycle_dyaw

    p_tiled = np.concatenate(ps_out, axis=0).astype(np.float32)
    q_tiled = _quat_align_hemisphere(_quat_normalize_wxyz(np.concatenate(qs_out, axis=0))).astype(np.float32)
    dof_tiled = np.concatenate(dofs_out, axis=0).astype(np.float32)

    seam_metrics: dict[str, Any] = {
        "repeat_n": repeat_n,
        "cycle_dxy_m": round(float(np.linalg.norm(cycle_dxy)), 5),
        "cycle_dyaw_deg": round(float(math.degrees(cycle_dyaw)), 3),
        "closed_err_z_m": round(float(abs(err_z)), 5),
        "closed_err_dof_rad": round(float(np.linalg.norm(err_dof)), 5),
        "closed_err_tilt_deg": round(float(math.degrees(np.linalg.norm(err_tilt_rv))), 3),
    }
    if repeat_n > 1:
        seam_pos_step = float(np.linalg.norm(p_tiled[L] - p_tiled[L - 1]))
        seam_dof_step = float(np.linalg.norm(dof_tiled[L] - dof_tiled[L - 1]))
        seam_metrics["seam_pos_step_m"] = round(seam_pos_step, 5)
        seam_metrics["seam_dof_step_rad"] = round(seam_dof_step, 5)
    return p_tiled, q_tiled, dof_tiled, seam_metrics


def pad_nonloop_hold(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    dof_pos: np.ndarray,
    *,
    min_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Hold the terminal pose of short non-loop clips to reach ``min_frames``."""
    p = np.asarray(root_pos, dtype=np.float32)
    q = _quat_align_hemisphere(_quat_normalize_wxyz(root_quat_wxyz)).astype(np.float32)
    dof = np.asarray(dof_pos, dtype=np.float32)
    if len(p) >= min_frames:
        return p, q, dof, False
    n_pad = int(min_frames) - len(p)
    p_out = np.concatenate((p, np.repeat(p[-1:], n_pad, axis=0)), axis=0)
    q_out = np.concatenate((q, np.repeat(q[-1:], n_pad, axis=0)), axis=0)
    dof_out = np.concatenate((dof, np.repeat(dof[-1:], n_pad, axis=0)), axis=0)
    return p_out, q_out, dof_out, True


def _slal_clip_key(style_name: str, rel_path: str) -> str:
    """Create a collision-free clip name whose leading alphabetic token is ``slal<style>``.

    ``tools/eval_latent_probe.py`` extracts action family via ``re.match(r'^([a-z]+)', name)``,
    so prefixing with ``slal<style_alpha>__`` gives clean per-style family stratification alongside
    the 8 LAFAN1 families (``dance``, ``fallandgetup``, ``fight``, ..., ``walk``).
    """
    style_alpha = "".join(ch for ch in style_name.lower() if ch.isalpha())
    stem = rel_path.replace("/", "__").replace(".pkl", "")
    return f"slal{style_alpha}__{stem}"


def _lafan_50hz_len(n30: int, fps: float = 30.0) -> int:
    dur = (n30 - 1) / float(fps)
    return int(np.floor(dur / 0.02)) + 1


def build_combined_motion_lib(
    *,
    lafan_dir: Path,
    slal_data_dir: Path,
    output: Path,
    slal_only_output: Path | None = None,
    min_loop_frames: int = 300,
    min_nonloop_frames: int = 96,
    max_close_z_m: float = 0.03,
    max_close_dof_rad: float = 0.45,
    max_close_tilt_deg: float = 8.0,
) -> dict[str, Any]:
    """Build combined LAFAN1 + SLAL Physics-Cleaned MotionLib pickle and manifest."""
    combined_dict: dict[str, dict[str, Any]] = {}
    slal_only_dict: dict[str, dict[str, Any]] = {}
    manifest_clips: dict[str, dict[str, Any]] = {}

    # 1. Load LAFAN1 G1 CSV clips (keep native 30 Hz so MotionLib resamples identically to from_dir)
    lafan_files = sorted(glob.glob(str(lafan_dir / "*.csv")))
    if not lafan_files:
        raise FileNotFoundError(f"No LAFAN1 CSV files found in {lafan_dir}")

    lafan_frames_50hz = 0
    lafan_bins = 0
    for fpath in lafan_files:
        name = Path(fpath).stem
        raw = np.loadtxt(fpath, delimiter=",", dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != 36 or not np.isfinite(raw).all():
            raise ValueError(f"Invalid LAFAN1 CSV: {fpath}")
        n50 = _lafan_50hz_len(len(raw), fps=30.0)
        combined_dict[name] = {
            "root_trans_offset": raw[:, 0:3].astype(np.float32),
            "root_rot": raw[:, 3:7].astype(np.float32),  # XYZW
            "dof": raw[:, 7:36].astype(np.float32),
            "fps": 30.0,
        }
        manifest_clips[name] = {
            "source": "lafan1",
            "src_path": str(fpath),
            "src_fps": 30.0,
            "src_frames": int(len(raw)),
            "frames_50hz": int(n50),
            "tiled": False,
        }
        lafan_frames_50hz += n50
        lafan_bins += int(math.ceil(n50 / 50.0))

    # 2. Load SLAL Physics-Cleaned clips (50 Hz) and apply periodic SE(2) tiling
    clusters_csv = slal_data_dir / "clustering" / "clusters.csv"
    slal_clips_root = slal_data_dir / "SLAL_g1"
    if not clusters_csv.is_file():
        raise FileNotFoundError(f"Missing SLAL clusters.csv: {clusters_csv}")
    rows = list(csv.DictReader(clusters_csv.open("r", newline="")))
    if not rows:
        raise ValueError(f"Empty clusters.csv: {clusters_csv}")

    slal_frames_50hz = 0
    slal_bins = 0
    counts = {
        "slal_total": 0,
        "slal_tiled_se2": 0,
        "slal_untiled_unclosed_loop": 0,
        "slal_nonloop_padded": 0,
        "slal_nonloop_unpadded": 0,
    }
    style_summary: dict[str, dict[str, int]] = {}
    max_seam_pos_step = 0.0
    max_seam_dof_step = 0.0

    for row in rows:
        rel_path = str(row["rel_path"])
        raw_slug = str(row["cluster_slug"])
        style_name = "kneel_upright" if raw_slug == "kneel_upright_large" else raw_slug
        pkl_path = slal_clips_root / rel_path
        if not pkl_path.is_file():
            raise FileNotFoundError(f"Missing SLAL cleaned clip: {pkl_path}")

        with pkl_path.open("rb") as f:
            payload = pickle.load(f)
        rp = np.asarray(payload["root_pos"], dtype=np.float32)
        rr_xyzw = np.asarray(payload["root_rot"], dtype=np.float32)
        dof = np.asarray(payload["dof_pos"], dtype=np.float32)
        fps = float(payload.get("fps", 50.0))
        if abs(fps - 50.0) > 0.5:
            raise ValueError(f"Expected 50 Hz SLAL cleaned clip, got fps={fps} for {pkl_path}")
        if rp.shape[1] != 3 or rr_xyzw.shape[1] != 4 or dof.shape[1] != 29 or not (
            np.isfinite(rp).all() and np.isfinite(rr_xyzw).all() and np.isfinite(dof).all()
        ):
            raise ValueError(f"Invalid SLAL cleaned clip arrays: {pkl_path}")

        rr_wxyz = _quat_align_hemisphere(_quat_normalize_wxyz(rr_xyzw[:, [3, 0, 1, 2]])).astype(np.float32)
        orig_len = int(len(rp))
        orig_is_loop = bool(payload.get("cleaner_orig_is_loop", False))
        cleaner_is_loop = bool(payload.get("cleaner_is_loop", False))

        # Check SE(2)-invariant pose closure (z, tilt, dof)
        z_gap = abs(float(rp[-1, 2] - rp[0, 2]))
        dof_gap = float(np.linalg.norm(dof[-1] - dof[0]))
        yaw0 = float(_yaw_from_lateral_wxyz(rr_wxyz[0]))
        yaw1 = float(_yaw_from_lateral_wxyz(rr_wxyz[-1]))
        qt0 = _quat_mul_wxyz(_quat_from_yaw_wxyz(-yaw0), rr_wxyz[0])
        qt1 = _quat_mul_wxyz(_quat_from_yaw_wxyz(-yaw1), rr_wxyz[-1])
        tilt_gap_deg = float(math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(qt0, qt1)))))))

        se2_closable = (
            orig_is_loop
            and orig_len >= 16
            and z_gap < max_close_z_m
            and dof_gap < max_close_dof_rad
            and tilt_gap_deg < max_close_tilt_deg
        )

        seam_info: dict[str, Any] = {}
        if se2_closable:
            p_out, q_out_wxyz, dof_out, seam_info = tile_periodic_se2_wxyz(
                rp, rr_wxyz, dof, min_frames=min_loop_frames
            )
            mode = "tiled_se2"
            counts["slal_tiled_se2"] += 1
            if "seam_pos_step_m" in seam_info:
                max_seam_pos_step = max(max_seam_pos_step, float(seam_info["seam_pos_step_m"]))
                max_seam_dof_step = max(max_seam_dof_step, float(seam_info["seam_dof_step_rad"]))
        elif orig_is_loop:
            # Unclosed original loop: already long in almost all cases (112/116 >= 200 frames).
            # Keep untiled to avoid any artificial jump, only pad if ever shorter than min_nonloop_frames.
            p_out, q_out_wxyz, dof_out, was_padded = pad_nonloop_hold(
                rp, rr_wxyz, dof, min_frames=min_nonloop_frames
            )
            mode = "untiled_unclosed_loop_padded" if was_padded else "untiled_unclosed_loop"
            counts["slal_untiled_unclosed_loop"] += 1
        else:
            p_out, q_out_wxyz, dof_out, was_padded = pad_nonloop_hold(
                rp, rr_wxyz, dof, min_frames=min_nonloop_frames
            )
            mode = "nonloop_padded" if was_padded else "nonloop_unpadded"
            if was_padded:
                counts["slal_nonloop_padded"] += 1
            else:
                counts["slal_nonloop_unpadded"] += 1

        q_out_xyzw = q_out_wxyz[:, [1, 2, 3, 0]].astype(np.float32)
        clip_key = _slal_clip_key(style_name, rel_path)
        if clip_key in combined_dict:
            raise ValueError(f"Duplicate clip key: {clip_key}")

        entry = {
            "root_trans_offset": p_out.astype(np.float32),
            "root_rot": q_out_xyzw,
            "dof": dof_out.astype(np.float32),
            "fps": 50.0,
        }
        combined_dict[clip_key] = entry
        slal_only_dict[clip_key] = entry

        out_len = int(len(p_out))
        slal_frames_50hz += out_len
        slal_bins += int(math.ceil(out_len / 50.0))
        counts["slal_total"] += 1

        st_stat = style_summary.setdefault(style_name, {"clips": 0, "tiled": 0, "frames": 0})
        st_stat["clips"] += 1
        st_stat["tiled"] += int(mode == "tiled_se2")
        st_stat["frames"] += out_len

        manifest_clips[clip_key] = {
            "source": "slal_phys_cleaned",
            "rel_path": rel_path,
            "style_name": style_name,
            "raw_cluster_slug": raw_slug,
            "orig_is_loop": orig_is_loop,
            "cleaner_is_loop": cleaner_is_loop,
            "mode": mode,
            "cycle_frames": orig_len,
            "frames_50hz": out_len,
            "raw_z_gap_m": round(z_gap, 5),
            "raw_dof_gap_rad": round(dof_gap, 5),
            "raw_tilt_gap_deg": round(tilt_gap_deg, 3),
            "min_root_z_m": round(float(p_out[:, 2].min()), 4),
            "max_root_z_m": round(float(p_out[:, 2].max()), 4),
            **seam_info,
        }

    total_frames = lafan_frames_50hz + slal_frames_50hz
    total_bins = lafan_bins + slal_bins

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(combined_dict, output, compress=3)
    if slal_only_output is not None:
        slal_only_output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(slal_only_dict, slal_only_output, compress=3)

    manifest = {
        "lafan_dir": str(lafan_dir),
        "slal_data_dir": str(slal_data_dir),
        "output": str(output),
        "slal_only_output": str(slal_only_output) if slal_only_output else None,
        "params": {
            "min_loop_frames": min_loop_frames,
            "min_nonloop_frames": min_nonloop_frames,
            "max_close_z_m": max_close_z_m,
            "max_close_dof_rad": max_close_dof_rad,
            "max_close_tilt_deg": max_close_tilt_deg,
        },
        "summary": {
            "total_clips": len(combined_dict),
            "lafan_clips": len(lafan_files),
            "slal_clips": counts["slal_total"],
            "lafan_frames_50hz": lafan_frames_50hz,
            "slal_frames_50hz": slal_frames_50hz,
            "total_frames_50hz": total_frames,
            "lafan_frame_frac": round(lafan_frames_50hz / max(total_frames, 1), 4),
            "slal_frame_frac": round(slal_frames_50hz / max(total_frames, 1), 4),
            "lafan_bins_1s": lafan_bins,
            "slal_bins_1s": slal_bins,
            "total_bins_1s": total_bins,
            "lafan_bin_frac": round(lafan_bins / max(total_bins, 1), 4),
            "slal_bin_frac": round(slal_bins / max(total_bins, 1), 4),
            "max_seam_pos_step_m": round(max_seam_pos_step, 5),
            "max_seam_dof_step_rad": round(max_seam_dof_step, 5),
            **counts,
        },
        "slal_styles": style_summary,
        "clips": manifest_clips,
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[build_lafan_slal_motion_lib] Saved {len(combined_dict)} clips "
        f"(LAFAN1: {len(lafan_files)} clips / {lafan_frames_50hz}f / {manifest['summary']['lafan_bin_frac']*100:.1f}% bins | "
        f"SLAL: {counts['slal_total']} clips [{counts['slal_tiled_se2']} SE2-tiled] / {slal_frames_50hz}f / {manifest['summary']['slal_bin_frac']*100:.1f}% bins) "
        f"-> {output} ({output.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )
    if slal_only_output is not None:
        print(
            f"[build_lafan_slal_motion_lib] Saved SLAL-only ({len(slal_only_dict)} clips) "
            f"-> {slal_only_output} ({slal_only_output.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lafan-dir", type=Path, default=DEFAULT_LAFAN_DIR)
    ap.add_argument("--slal-data-dir", type=Path, default=DEFAULT_SLAL_DIR)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--slal-only-output", type=Path, default=DEFAULT_SLAL_ONLY_OUTPUT)
    ap.add_argument("--min-loop-frames", type=int, default=300, help="Tile SE(2)-closable loops to >= this many 50 Hz frames")
    ap.add_argument("--min-nonloop-frames", type=int, default=96, help="Hold tail pose on short non-loop clips to >= this many frames")
    ap.add_argument("--max-close-z-m", type=float, default=0.03)
    ap.add_argument("--max-close-dof-rad", type=float, default=0.45)
    ap.add_argument("--max-close-tilt-deg", type=float, default=8.0)
    args = ap.parse_args()

    build_combined_motion_lib(
        lafan_dir=args.lafan_dir,
        slal_data_dir=args.slal_data_dir,
        output=args.output,
        slal_only_output=args.slal_only_output,
        min_loop_frames=args.min_loop_frames,
        min_nonloop_frames=args.min_nonloop_frames,
        max_close_z_m=args.max_close_z_m,
        max_close_dof_rad=args.max_close_dof_rad,
        max_close_tilt_deg=args.max_close_tilt_deg,
    )


if __name__ == "__main__":
    main()
