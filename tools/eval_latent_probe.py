"""FSM-Prior Readiness Evaluation & Latent Margin Penetration Probe for SuperMimic.

Evaluates any SuperMimic checkpoint — both legacy coupled ``tanh``/``rel_ori`` checkpoints
(e.g. ``checkpoints/lafan1_g1_it10000.pt``) and decoupled spherical-latent checkpoints —
on four comprehensive suites in a SINGLE simulator launch (or zero sim launch for
``--suite geometry``):

- **Suite A (``online``)**: Standard deterministic closed-loop evaluation on all motion clips
  using the checkpoint's native goal computation, reporting BOTH heading-invariant and global
  normalized return, failed clip count/names, and heading-aligned body tracking errors.
- **Suite B (``offline``)**: Pure offline ``z_ref`` replay at 50 Hz (``hold=1``) and 12.5 Hz
  (``hold=4``). Precomputes ``z_ref[f] = pi.encode(g_ref[f])`` using ONLY reference poses
  (ZERO real-time robot ``(p, R)`` feedback) and rolls out frozen ``pi.decode(obs_hist, z)``.
- **Suite C (``margin``)**: Closed-loop latent margin penetration probe over stratified
  representative clip windows (Common Random Numbers across the margin grid). Supports both
  ``sphere`` (exact geodesic cosine distance ``d``) and ``tanh`` (exact cosine distance ``d``
  + norm-preserving relative L2 ``sqrt(2d)`` for apples-to-apples comparison) under:
    1. Isotropic tangent perturbations at exact cosine distance ``d``.
    2. Directed adversarial geodesic perturbations toward the nearest distinct action family.
- **Suite D (``geometry``)**: Pure-tensor latent space geometry audit on all reference frames
  (no simulator required): effective rank, singular value spectrum, explained variance,
  pairwise inter-clip / inter-family / intra-clip cosine distance distributions, nearest-
  neighbor inter-clip separation, uniformity loss, and temporal smoothness (``dt=1``, ``dt=4``).

Usage examples:
    # Fast CPU/GPU geometry-only audit (no Isaac Lab needed)
    python tools/eval_latent_probe.py --ckpt checkpoints/lafan1_g1_it10000.pt \\
        --motion_dir data/lafan1_g1 --out results/probe_legacy --suite geometry

    # Full A+B+C+D evaluation in one simulator launch
    python tools/eval_latent_probe.py --ckpt logs/A1/last.pt \\
        --motion_dir data/lafan1_g1 --out results/probe_A1 --suite all
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DEFAULT_MARGINS = (0.0, 0.02, 0.04, 0.08, 0.12, 0.16, 0.20, 0.25)
SAFE_SURVIVAL_THRESHOLD = 0.95
SAFE_RETURN_THRESHOLD = 0.70

SUITE_ALIASES = {
    "all": ("online", "offline", "margin", "geometry", "interp"),
    "core": ("online", "offline", "margin", "geometry"),
    "a": ("online",),
    "online": ("online",),
    "b": ("offline",),
    "offline": ("offline",),
    "c": ("margin",),
    "margin": ("margin",),
    "d": ("geometry",),
    "geometry": ("geometry",),
    "e": ("interp",),
    "interp": ("interp",),
}


def parse_suites(spec: str) -> list[str]:
    """Parse ``--suite`` specification into ordered canonical suite names."""
    ordered: list[str] = []
    for raw in spec.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok not in SUITE_ALIASES:
            valid = ", ".join(sorted(SUITE_ALIASES))
            raise ValueError(f"Unknown suite token {raw!r}; expected one of: {valid}")
        for name in SUITE_ALIASES[tok]:
            if name not in ordered:
                ordered.append(name)
    if not ordered:
        raise ValueError("At least one suite must be selected.")
    return ordered


def parse_margins(spec: str) -> tuple[float, ...]:
    """Parse comma-separated cosine-distance margins, ensuring 0.0 is first and sorted."""
    vals = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        v = float(tok)
        if not (0.0 <= v <= 2.0):
            raise ValueError(f"Cosine margin must lie in [0, 2], got {v}")
        vals.append(v)
    if not vals:
        return DEFAULT_MARGINS
    if 0.0 not in vals:
        vals.append(0.0)
    return tuple(sorted(set(vals)))


def parse_action_family(clip_name: str) -> str:
    """Extract canonical action family from a LAFAN1 / custom clip name.

    Examples:
        ``walk1_subject1`` -> ``walk``
        ``fallAndGetUp2_subject2_clip3`` -> ``fallandgetup``
        ``fightAndSports1_subject4`` -> ``fightandsports``
        ``sprint1_subject2`` -> ``sprint``
    """
    base = clip_name.split("_subject")[0].strip().lower()
    m = re.match(r"^([a-z]+)", base)
    if m:
        return m.group(1)
    return base.split("_")[0] or "other"


# ---------------------------------------------------------------------------
# Compatibility adapters for SuperMimic modules (pre- & post-decoupled API)
# ---------------------------------------------------------------------------


def _filter_kwargs(fn, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _yaw_mat(R: torch.Tensor, heading_mode: str = "pelvis_x") -> torch.Tensor:
    from supermimic.rotations import yaw_mat

    sig = inspect.signature(yaw_mat)
    if "mode" in sig.parameters:
        return yaw_mat(R, mode=heading_mode)
    if heading_mode == "pelvis_y":
        # Fallback identical to pelvis_y specification when running against legacy rotations.py
        yx, yy = R[..., 0, 1], R[..., 1, 1]
        ny = torch.hypot(yx, yy)
        fx, fy = R[..., 0, 0], R[..., 1, 0]
        nx = torch.sqrt(fx * fx + fy * fy + 1e-9)
        use_y = ny >= 0.2
        ny_safe = torch.sqrt(yx * yx + yy * yy + 1e-9)
        c = torch.where(use_y, yy / ny_safe, fx / nx)
        s = torch.where(use_y, -yx / ny_safe, fy / nx)
        o, one = torch.zeros_like(c), torch.ones_like(c)
        return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(R.shape[:-2] + (3, 3))
    return yaw_mat(R)


def _infer_z_dim_from_state_dict(pi_sd: dict[str, torch.Tensor]) -> int:
    enc_biases = []
    for k, v in pi_sd.items():
        if k.startswith("enc.") and k.endswith(".bias") and v.ndim == 1:
            parts = k.split(".")
            if len(parts) == 3 and parts[1].isdigit():
                enc_biases.append((int(parts[1]), int(v.shape[0])))
    if enc_biases:
        enc_biases.sort(key=lambda x: x[0])
        return enc_biases[-1][1]
    return 32


def load_checkpoint_meta(ckpt_path: str, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load checkpoint tensor dict and normalize metadata with legacy-safe defaults."""
    ck = torch.load(ckpt_path, map_location=device)
    a_ = dict(ck.get("args", {}))
    inferred_z = _infer_z_dim_from_state_dict(ck["pi"])
    z_dim = int(a_.get("z_dim", inferred_z))
    if z_dim != inferred_z:
        raise ValueError(f"Checkpoint args z_dim={z_dim} disagrees with enc weights z_dim={inferred_z}")
    meta = {
        "path": os.path.abspath(ckpt_path),
        "iteration": int(ck.get("iteration", -1)),
        "wall_time_s": float(ck.get("wall_time", 0.0)),
        "sim_steps": int(ck.get("sim_steps", 0)),
        "saved_at": str(ck.get("saved_at", "")),
        "robot": str(a_.get("robot", "g1")),
        "hist": int(a_.get("hist", 10)),
        "z_dim": z_dim,
        "latent_mode": str(a_.get("latent_mode", "tanh")),
        "heading_mode": str(a_.get("heading_mode", "pelvis_x")),
        "decoupled_goal": bool(a_.get("decoupled_goal", False)),
        "heading_invariant_reward": bool(a_.get("heading_invariant_reward", a_.get("decoupled_goal", False))),
        "z_noise_cos": float(a_.get("z_noise_cos", 0.0)),
        "z_noise_warmup_iters": int(a_.get("z_noise_warmup_iters", 0)),
        "z_unif_weight": float(a_.get("z_unif_weight", 0.0)),
        "z_hold_choices": str(a_.get("z_hold_choices", "1")),
        "amp": str(a_.get("amp", "none")),
        "motion_file": a_.get("motion_file"),
        "motion_dir": a_.get("motion_dir"),
        "args": a_,
    }
    return ck, meta


def build_policy(ck: dict[str, Any], meta: dict[str, Any], device: str):
    """Instantiate Policy matching checkpoint metadata and load weights in eval mode."""
    import supermimic.networks as networks
    from supermimic.mdp import OBS_DIM
    from supermimic.motion import ACTOR_GOAL_DIM
    from supermimic.networks import Policy

    # Only enable CUDA bf16 autocast when executing on a CUDA device.
    is_cuda = torch.device(device).type == "cuda"
    networks.AMP_DTYPE = torch.bfloat16 if (meta["amp"] == "bf16" and is_cuda) else None

    kwargs = _filter_kwargs(
        Policy.__init__,
        {
            "hist": meta["hist"],
            "z_dim": meta["z_dim"],
            "latent_mode": meta["latent_mode"],
        },
    )
    pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, **kwargs).to(device)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    return pi


def policy_encode(pi, goal: torch.Tensor, latent_mode: str = "tanh") -> torch.Tensor:
    """Encode goal into latent z using ``pi.encode`` (with legacy fallback)."""
    if hasattr(pi, "encode"):
        return pi.encode(goal)
    from supermimic.networks import run_mlp

    raw = run_mlp(pi.enc, pi.goal_norm(goal))
    if latent_mode == "sphere":
        return F.normalize(raw, dim=-1, eps=1e-6)
    return torch.tanh(raw)


def policy_decode(pi, obs_hist: torch.Tensor, z: torch.Tensor, latent_mode: str = "tanh") -> torch.Tensor:
    """Decode action from ``(obs_hist, z)`` using ``pi.decode`` (with legacy fallback)."""
    if hasattr(pi, "decode"):
        return pi.decode(obs_hist, z)
    from supermimic.networks import run_mlp

    z_in = F.normalize(z, dim=-1, eps=1e-6) * math.sqrt(z.shape[-1]) if latent_mode == "sphere" else z
    o = pi.obs_norm(obs_hist).flatten(-2)
    return run_mlp(pi.dec, torch.cat((z_in, o), -1))


class _NullKinematics:
    """Minimal FK stub used ONLY for ``--suite geometry`` when MJCF assets are absent."""

    def __init__(self, device: str, robot: str = "g1"):
        self.device = device
        self.robot_name = robot

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        n = p.shape[0]
        bp = torch.zeros(n, 14, 3, device=p.device, dtype=p.dtype)
        bR = torch.eye(3, device=p.device, dtype=p.dtype).view(1, 1, 3, 3).expand(n, 14, 3, 3).clone()
        bv = torch.zeros(n, 14, 3, device=p.device, dtype=p.dtype)
        bw = torch.zeros(n, 14, 3, device=p.device, dtype=p.dtype)
        return bp, bR, bv, bw


def build_motion_lib(
    *,
    motion_dir: str | None,
    motion_file: str | None,
    kin,
    device: str,
    heading_mode: str,
    decoupled_goal: bool,
):
    """Load MotionLib with ``heading_mode`` and ``decoupled_goal`` configured."""
    from supermimic.motion import MotionLib

    extra = {"heading_mode": heading_mode, "decoupled_goal": decoupled_goal}
    if motion_file:
        kw = _filter_kwargs(MotionLib.from_file, extra)
        motion = MotionLib.from_file(motion_file, kin, device, **kw)
        source = os.path.abspath(motion_file)
    else:
        if not motion_dir:
            raise ValueError("Either --motion_dir or --motion_file must be provided.")
        kw = _filter_kwargs(MotionLib.from_dir, extra)
        motion = MotionLib.from_dir(motion_dir, kin, device, **kw)
        source = os.path.abspath(motion_dir)
    # Ensure attributes are set even if from_dir/from_file didn't forward them directly.
    if hasattr(motion, "heading_mode"):
        motion.heading_mode = heading_mode
    if hasattr(motion, "decoupled_goal"):
        motion.decoupled_goal = decoupled_goal
    return motion, source


def build_mdp(kin, motion, default_q: torch.Tensor, *, heading_mode: str, heading_invariant_reward: bool):
    """Instantiate MDP configured for either global or heading-invariant reward."""
    from supermimic.mdp import MDP

    kw = _filter_kwargs(
        MDP.__init__,
        {
            "heading_mode": heading_mode,
            "heading_invariant_reward": heading_invariant_reward,
        },
    )
    return MDP(kin, motion, default_q, **kw)


def fallback_heading_invariant_reward(
    mdp,
    S,
    f: torch.Tensor,
    a: torch.Tensor,
    a_prev: torch.Tensor,
    heading_mode: str,
) -> torch.Tensor:
    """Heading-invariant reward matching core-impl specification (used only if MDP lacks the flag)."""
    from supermimic.motion import CONTROL_DT
    from supermimic.rotations import rot_angle_sq

    c, m = mdp.cfg, mdp.motion
    p, R, v, w, q, qd = S
    q, qd = q[..., :29], qd[..., :29]
    bp, bR, bv, bw = mdp.kin.forward(p, R, v, w, q, qd)
    rp, rR = m.root_p[f], m.root_R[f]
    dR = _yaw_mat(R, heading_mode) @ _yaw_mat(rR, heading_mode).transpose(-1, -2)
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    ref_bp = anchor.unsqueeze(-2) + (dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    ref_bR = dR.unsqueeze(-3) @ m.body_R[f]
    ref_bv = (dR.unsqueeze(-3) @ m.body_v[f].unsqueeze(-1)).squeeze(-1)
    ref_bw = (dR.unsqueeze(-3) @ m.body_w[f].unsqueeze(-1)).squeeze(-1)
    e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
    e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
    e_lv = ((ref_bv - bv) ** 2).sum(-1).mean(-1)
    e_av = ((ref_bw - bw) ** 2).sum(-1).mean(-1)
    e_rz = (rp[..., 2] - p[..., 2]) ** 2
    e_ro = rot_angle_sq(dR @ rR, R)
    r_track = (
        torch.exp(-e_pos / c.body_pos_std**2)
        + torch.exp(-e_ori / c.body_ori_std**2)
        + torch.exp(-e_lv / c.body_linvel_std**2)
        + torch.exp(-e_av / c.body_angvel_std**2)
        + 0.5 * torch.exp(-e_rz / c.root_pos_std**2)
        + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
    )
    r_rate = ((a - a_prev) ** 2).sum(-1)
    r_lim = (torch.relu(q - mdp.soft_hi) + torch.relu(mdp.soft_lo - q)).sum(-1)
    return (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT


# ---------------------------------------------------------------------------
# Pure-tensor math: offline z_ref, latent perturbations, step errors, geometry
# ---------------------------------------------------------------------------


@torch.no_grad()
def precompute_z_ref(
    pi,
    motion,
    *,
    latent_mode: str = "tanh",
    decoupled_goal: bool = False,
    batch_size: int = 4096,
) -> torch.Tensor:
    """Precompute ``z_ref[f] = pi.encode(g_ref[f])`` offline using ONLY reference poses.

    ZERO real-time robot ``(p, R)`` state is ever passed. For decoupled checkpoints, calls
    ``motion.ref_goal(f)`` when available; for legacy coupled checkpoints, evaluates
    ``motion.goal(f, motion.root_p[f], motion.root_R[f])[0]`` (reference-only orientation).
    """
    n_frames = int(motion.num_frames)
    use_ref_goal = hasattr(motion, "ref_goal")
    chunks: list[torch.Tensor] = []
    for s in range(0, n_frames, batch_size):
        e = min(s + batch_size, n_frames)
        f = torch.arange(s, e, device=motion.device, dtype=torch.long)
        if use_ref_goal:
            g_ref = motion.ref_goal(f)
        else:
            g_ref = motion.goal(f, motion.root_p[f], motion.root_R[f])[0]
        chunks.append(policy_encode(pi, g_ref, latent_mode=latent_mode).float())
    return torch.cat(chunks, dim=0)


def perturb_isotropic(
    z_base: torch.Tensor,
    rand_dir: torch.Tensor,
    margin_d: float,
    *,
    fallback_radius: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply an isotropic tangent perturbation at exact cosine distance ``margin_d``.

    Works identically for ``sphere`` (``||z|| = 1``) and ``tanh`` (norm-preserving rotation on
    the sphere of radius ``||z_base||_2``, yielding exact cosine distance ``d`` and exact
    relative L2 distance ``||dz|| / ||z|| = sqrt(2d)``).

    Returns:
        ``(z_pert [B, D], effective_cos_dist [B], effective_rel_l2 [B])``
    """
    if not (0.0 <= margin_d <= 2.0):
        raise ValueError(f"margin_d must lie in [0, 2], got {margin_d}")
    B, D = z_base.shape
    if margin_d <= 0.0:
        zeros = torch.zeros(B, device=z_base.device, dtype=torch.float32)
        return z_base.clone(), zeros, zeros

    zb = z_base.double()
    r = torch.linalg.norm(zb, dim=-1, keepdim=True)
    zero_norm = r.squeeze(-1) < 1e-10
    r_safe = torch.where(zero_norm.unsqueeze(-1), torch.full_like(r, float(fallback_radius)), r)
    u = torch.where(zero_norm.unsqueeze(-1), torch.zeros_like(zb), zb / r_safe.clamp(min=1e-12))
    if zero_norm.any():
        u[zero_norm, 0] = 1.0

    g = rand_dir.double()
    v = g - (g * u).sum(dim=-1, keepdim=True) * u
    v_norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    bad = v_norm.squeeze(-1) < 1e-10
    if bad.any():
        eye = torch.eye(D, device=zb.device, dtype=torch.float64)
        axis_idx = u[bad].abs().argmin(dim=-1)
        fb = eye[axis_idx]
        fb = fb - (fb * u[bad]).sum(dim=-1, keepdim=True) * u[bad]
        v[bad] = fb
        v_norm = torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1e-12)
    v = v / v_norm

    cos_t = max(-1.0, min(1.0, 1.0 - float(margin_d)))
    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
    u_tilde = cos_t * u + sin_t * v
    u_tilde = u_tilde / torch.linalg.norm(u_tilde, dim=-1, keepdim=True).clamp(min=1e-12)
    z_tilde = u_tilde * r_safe

    eff_cos = (1.0 - (u_tilde * u).sum(dim=-1)).clamp(0.0, 2.0)
    eff_rel_l2 = torch.linalg.norm(z_tilde - zb, dim=-1) / r_safe.squeeze(-1).clamp(min=1e-12)
    return z_tilde.to(z_base.dtype), eff_cos.float(), eff_rel_l2.float()


def perturb_directed(
    z_base: torch.Tensor,
    z_target: torch.Tensor,
    fallback_dir: torch.Tensor,
    margin_d: float,
    *,
    fallback_radius: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Step each ``z_base`` along the great circle toward ``z_target`` by cosine distance ``margin_d``.

    Clamps the geodesic angle at the target itself (``theta_eff = min(arccos(1 - d), angle(u, w))``),
    matching BFM-Zero's ``margin_probe.py`` semantics, while preserving radial norm ``||z_base||_2``
    for apples-to-apples ``sphere`` vs ``tanh`` comparison.

    Returns:
        ``(z_pert [B, D], effective_cos_dist [B], effective_rel_l2 [B], clamped_mask [B])``
    """
    if not (0.0 <= margin_d <= 2.0):
        raise ValueError(f"margin_d must lie in [0, 2], got {margin_d}")
    B, D = z_base.shape
    if margin_d <= 0.0:
        zeros = torch.zeros(B, device=z_base.device, dtype=torch.float32)
        return z_base.clone(), zeros, zeros, torch.zeros(B, device=z_base.device, dtype=torch.bool)

    zb = z_base.double()
    r = torch.linalg.norm(zb, dim=-1, keepdim=True)
    zero_norm = r.squeeze(-1) < 1e-10
    r_safe = torch.where(zero_norm.unsqueeze(-1), torch.full_like(r, float(fallback_radius)), r)
    u = torch.where(zero_norm.unsqueeze(-1), torch.zeros_like(zb), zb / r_safe.clamp(min=1e-12))
    if zero_norm.any():
        u[zero_norm, 0] = 1.0

    wt = z_target.double()
    w_norm = torch.linalg.norm(wt, dim=-1, keepdim=True)
    w = wt / w_norm.clamp(min=1e-12)

    dot = (u * w).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    tangent = w - dot * u
    t_norm = torch.linalg.norm(tangent, dim=-1, keepdim=True)
    deg = t_norm.squeeze(-1) < 1e-8
    if deg.any():
        fb = fallback_dir[deg].double()
        fb = fb - (fb * u[deg]).sum(dim=-1, keepdim=True) * u[deg]
        fb_norm = torch.linalg.norm(fb, dim=-1, keepdim=True)
        still_bad = fb_norm.squeeze(-1) < 1e-10
        if still_bad.any():
            eye = torch.eye(D, device=zb.device, dtype=torch.float64)
            u_sb = u[deg][still_bad]
            axis_idx = u_sb.abs().argmin(dim=-1)
            e_vec = eye[axis_idx]
            e_vec = e_vec - (e_vec * u_sb).sum(dim=-1, keepdim=True) * u_sb
            fb[still_bad] = e_vec
        tangent[deg] = fb
        t_norm = torch.linalg.norm(tangent, dim=-1, keepdim=True).clamp(min=1e-12)
    v = tangent / t_norm

    theta_req = math.acos(max(-1.0, min(1.0, 1.0 - float(margin_d))))
    theta_max = torch.acos(dot.squeeze(-1))
    theta_req_t = torch.full_like(theta_max, theta_req)
    theta_eff = torch.minimum(theta_req_t, theta_max)
    clamped = theta_max < (theta_req - 1e-5)

    u_tilde = torch.cos(theta_eff).unsqueeze(-1) * u + torch.sin(theta_eff).unsqueeze(-1) * v
    u_tilde = u_tilde / torch.linalg.norm(u_tilde, dim=-1, keepdim=True).clamp(min=1e-12)
    z_tilde = u_tilde * r_safe

    eff_cos = (1.0 - (u_tilde * u).sum(dim=-1)).clamp(0.0, 2.0)
    eff_rel_l2 = torch.linalg.norm(z_tilde - zb, dim=-1) / r_safe.squeeze(-1).clamp(min=1e-12)
    return z_tilde.to(z_base.dtype), eff_cos.float(), eff_rel_l2.float(), clamped


def compute_safe_margin(
    rows: list[dict[str, Any]],
    *,
    survival_thresh: float = SAFE_SURVIVAL_THRESHOLD,
    return_thresh: float = SAFE_RETURN_THRESHOLD,
) -> float | None:
    """Return the largest ``margin_d`` achieving ``survival >= survival_thresh`` and ``norm_return_hi >= return_thresh``.

    Returns ``None`` if even ``d = 0.0`` fails the thresholds.
    """
    passing = [
        float(r["margin_d"])
        for r in rows
        if float(r["survival_rate"]) >= survival_thresh
        and float(r["norm_return_hi"]) >= return_thresh
        and (float(r["margin_d"]) == 0.0 or float(r.get("effective_cos_dist", r["margin_d"])) >= 0.5 * float(r["margin_d"]))
    ]
    return max(passing) if passing else None


@torch.no_grad()
def _exact_rot_angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    """Exact geodesic angle (rad) between rotation matrices without the 1e-6 clamp floor."""
    from supermimic.rotations import so3_log

    return torch.linalg.norm(so3_log(Ra.transpose(-1, -2) @ Rb), dim=-1)


@torch.no_grad()
def compute_step_errors(kin, motion, S, f: torch.Tensor, heading_mode: str) -> dict[str, torch.Tensor]:
    """Compute heading-aligned physical tracking errors for state ``S`` vs reference frame ``f``."""
    p, R, v, w, q, qd = S
    bp, bR, bv, bw = kin.forward(p, R, v, w, q, qd)
    rp, rR = motion.root_p[f], motion.root_R[f]
    dR = _yaw_mat(R, heading_mode) @ _yaw_mat(rR, heading_mode).transpose(-1, -2)
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    ref_bp = anchor.unsqueeze(-2) + (dR.unsqueeze(-3) @ (motion.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    ref_bR = dR.unsqueeze(-3) @ motion.body_R[f]
    ref_bv = (dR.unsqueeze(-3) @ motion.body_v[f].unsqueeze(-1)).squeeze(-1)
    ref_bw = (dR.unsqueeze(-3) @ motion.body_w[f].unsqueeze(-1)).squeeze(-1)

    body_pos_err = torch.linalg.norm(ref_bp - bp, dim=-1).mean(dim=-1)
    body_ori_err = _exact_rot_angle(ref_bR, bR).mean(dim=-1)
    body_lv_err = torch.linalg.norm(ref_bv - bv, dim=-1).mean(dim=-1)
    body_av_err = torch.linalg.norm(ref_bw - bw, dim=-1).mean(dim=-1)
    height_err = (rp[..., 2] - p[..., 2]).abs()
    tilt_cos_err = (rR[..., 2, 2] - R[..., 2, 2]).abs()
    tilt_err_deg = _exact_rot_angle(dR @ rR, R) * (180.0 / math.pi)
    return {
        "body_pos_err_m": body_pos_err,
        "body_ori_err_rad": body_ori_err,
        "body_linvel_err_mps": body_lv_err,
        "body_angvel_err_radps": body_av_err,
        "height_err_m": height_err,
        "tilt_cos_err": tilt_cos_err,
        "tilt_err_deg": tilt_err_deg,
    }


def _quantile_summary(arr: np.ndarray, percentiles: tuple[int, ...] = (10, 50, 90)) -> dict[str, float]:
    if arr.size == 0:
        out = {"mean": float("nan"), "std": float("nan")}
        for p in percentiles:
            out[f"p{p:02d}"] = float("nan")
        return out
    out = {"mean": float(np.mean(arr)), "std": float(np.std(arr))}
    qs = np.percentile(arr, percentiles)
    for p, q in zip(percentiles, qs):
        out[f"p{p:02d}"] = float(q)
    return out


def _effective_rank_from_svdvals(s: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Compute Roy & Vetterli / squared-singular-value effective rank ``exp(H(s^2 / sum(s^2)))``."""
    s2 = s.double().square()
    total = s2.sum().clamp(min=1e-18)
    evr = s2 / total
    p = evr.clamp(min=1e-18)
    entropy = -(evr * torch.log(p)).sum()
    return float(torch.exp(entropy).item()), evr, torch.cumsum(evr, dim=0)


@torch.no_grad()
def compute_geometry_audit(
    z_ref: torch.Tensor,
    clip_id: torch.Tensor,
    clip_names: list[str],
    *,
    latent_mode: str,
    seed: int = 42,
    max_pairs: int = 4096,
) -> dict[str, Any]:
    """Suite D: Pure-tensor latent geometry audit across all reference frames (no sim needed)."""
    t0 = time.time()
    Z = z_ref.detach().cpu().double()
    n_frames, z_dim = Z.shape
    norms = torch.linalg.norm(Z, dim=-1)
    U = Z / norms.unsqueeze(-1).clamp(min=1e-12)

    # Effective rank & singular value spectrum (primary: uncentered Z_ref as specified, plus unit & centered)
    s_raw = torch.linalg.svdvals(Z)
    eff_rank, evr, cum_evr = _effective_rank_from_svdvals(s_raw)
    s_unit = torch.linalg.svdvals(U)
    eff_rank_unit, _, _ = _effective_rank_from_svdvals(s_unit)
    s_centered = torch.linalg.svdvals(Z - Z.mean(dim=0, keepdim=True))
    eff_rank_centered, _, _ = _effective_rank_from_svdvals(s_centered)

    top_k_evr = {
        str(k): float(cum_evr[k - 1].item())
        for k in (1, 2, 4, 8, 16, 32, 64, 128)
        if k <= z_dim
    }
    mean_resultant_len = float(torch.linalg.norm(U.mean(dim=0)).item())

    # Stratified subsample for pairwise cosine distance & uniformity loss (avoids O(F^2) blowup)
    cid_np = clip_id.detach().cpu().numpy().astype(np.int64)
    n_clips = len(clip_names)
    clip_families = [parse_action_family(n) for n in clip_names]
    unique_fams = sorted(set(clip_families))
    fam_to_id = {f: i for i, f in enumerate(unique_fams)}
    clip_fam_id = np.array([fam_to_id[f] for f in clip_families], dtype=np.int64)

    rng = np.random.default_rng(seed)
    if n_frames <= max_pairs:
        sub_idx = np.arange(n_frames, dtype=np.int64)
    else:
        # Sample proportionally across clips with at least 1 frame per clip when possible
        chosen: list[np.ndarray] = []
        per_clip_base = max(1, max_pairs // max(1, n_clips))
        for c in range(n_clips):
            c_frames = np.flatnonzero(cid_np == c)
            if len(c_frames) == 0:
                continue
            k = min(len(c_frames), per_clip_base)
            chosen.append(rng.choice(c_frames, size=k, replace=False))
        sub_idx = np.concatenate(chosen) if chosen else np.arange(0, max_pairs, dtype=np.int64)
        if len(sub_idx) < max_pairs:
            rem = np.setdiff1d(np.arange(n_frames, dtype=np.int64), sub_idx, assume_unique=False)
            extra = min(len(rem), max_pairs - len(sub_idx))
            if extra > 0:
                sub_idx = np.concatenate([sub_idx, rng.choice(rem, size=extra, replace=False)])
        elif len(sub_idx) > max_pairs:
            sub_idx = rng.choice(sub_idx, size=max_pairs, replace=False)
        sub_idx.sort()

    U_sub = U[torch.from_numpy(sub_idx)]
    cid_sub = cid_np[sub_idx]
    fid_sub = clip_fam_id[cid_sub]
    m_sub = len(sub_idx)

    # Pairwise cosine distance matrix on unit-normalized vectors
    cos_sim = (U_sub @ U_sub.T).clamp(-1.0, 1.0)
    cos_dist = (1.0 - cos_sim).clamp(0.0, 2.0)

    # Wang & Isola (2020) uniformity loss L_unif(t=2.0) on up to 2048 samples
    unif_n = min(m_sub, 2048)
    unif_idx = np.linspace(0, m_sub - 1, unif_n, dtype=np.int64)
    U_unif = U_sub[torch.from_numpy(unif_idx)]
    sq_pdist = torch.pdist(U_unif, p=2).square()
    unif_loss_t2 = float(torch.log(torch.exp(-2.0 * sq_pdist).mean().clamp(min=1e-30)).item()) if sq_pdist.numel() > 0 else float("nan")

    # Upper-triangle masks
    tri_i, tri_j = np.triu_indices(m_sub, k=1)
    d_np = cos_dist.numpy()
    all_d = d_np[tri_i, tri_j]
    same_clip = cid_sub[tri_i] == cid_sub[tri_j]
    same_fam = fid_sub[tri_i] == fid_sub[tri_j]

    inter_clip_d = all_d[~same_clip]
    intra_clip_d = all_d[same_clip]
    inter_fam_d = all_d[~same_fam]

    # Nearest-neighbor inter-clip and inter-family cosine distances per sampled frame
    d_inter_clip_mat = d_np.copy()
    d_inter_clip_mat[cid_sub[:, None] == cid_sub[None, :]] = np.inf
    nn_inter_clip = np.min(d_inter_clip_mat, axis=1)
    nn_inter_clip = nn_inter_clip[np.isfinite(nn_inter_clip)]

    d_inter_fam_mat = d_np.copy()
    d_inter_fam_mat[fid_sub[:, None] == fid_sub[None, :]] = np.inf
    nn_inter_fam = np.min(d_inter_fam_mat, axis=1)
    nn_inter_fam = nn_inter_fam[np.isfinite(nn_inter_fam)]

    # Exact temporal smoothness over ALL frames (masking out clip boundaries!)
    cid_t = torch.from_numpy(cid_np)
    valid_1 = cid_t[:-1] == cid_t[1:]
    dt1 = (1.0 - (U[:-1][valid_1] * U[1:][valid_1]).sum(dim=-1)).clamp(0.0, 2.0).numpy()
    valid_4 = cid_t[:-4] == cid_t[4:] if n_frames > 4 else torch.zeros(0, dtype=torch.bool)
    dt4 = (1.0 - (U[:-4][valid_4] * U[4:][valid_4]).sum(dim=-1)).clamp(0.0, 2.0).numpy() if n_frames > 4 else np.array([], dtype=np.float64)

    def _temp_stats(arr: np.ndarray) -> dict[str, float | int]:
        if arr.size == 0:
            return {"count": 0, "mean": float("nan"), "p50": float("nan"), "p90": float("nan"), "p99": float("nan"), "max": float("nan")}
        p50, p90, p99 = np.percentile(arr, (50, 90, 99))
        return {
            "count": int(arr.size),
            "mean": float(np.mean(arr)),
            "p50": float(p50),
            "p90": float(p90),
            "p99": float(p99),
            "max": float(np.max(arr)),
        }

    dt1_stats = _temp_stats(dt1)
    dt4_stats = _temp_stats(dt4)
    inter_clip_stats = _quantile_summary(inter_clip_d, (10, 50, 90))
    intra_clip_stats = _quantile_summary(intra_clip_d, (10, 50, 90))

    sep_vs_dt4 = (
        float(inter_clip_stats["mean"] / max(float(dt4_stats["mean"]), 1e-12))
        if (np.isfinite(inter_clip_stats["mean"]) and np.isfinite(dt4_stats["mean"]))
        else float("nan")
    )
    inter_vs_intra = (
        float(inter_clip_stats["mean"] / max(float(intra_clip_stats["mean"]), 1e-12))
        if (np.isfinite(inter_clip_stats["mean"]) and np.isfinite(intra_clip_stats["mean"]))
        else float("nan")
    )

    abs_z = Z.abs()
    return {
        "num_frames": int(n_frames),
        "z_dim": int(z_dim),
        "latent_mode": latent_mode,
        "norm": {
            "mean": float(norms.mean().item()),
            "std": float(norms.std(unbiased=False).item()),
            "min": float(norms.min().item()),
            "max": float(norms.max().item()),
        },
        "tanh_saturation": {
            "mean_abs": float(abs_z.mean().item()),
            "frac_gt_0p95": float((abs_z > 0.95).double().mean().item()),
        },
        "effective_rank": eff_rank,
        "effective_rank_ratio": float(eff_rank / max(1, z_dim)),
        "effective_rank_unit": eff_rank_unit,
        "effective_rank_centered": eff_rank_centered,
        "mean_resultant_length": mean_resultant_len,
        "uniformity_loss_t2": unif_loss_t2,
        "singular_values": [float(v) for v in s_raw.tolist()],
        "explained_variance_ratio": [float(v) for v in evr.tolist()],
        "cumulative_explained_variance": [float(v) for v in cum_evr.tolist()],
        "top_k_explained_variance": top_k_evr,
        "pairwise_cosine_dist": {
            "num_sampled_frames": int(m_sub),
            "all": _quantile_summary(all_d, (5, 10, 25, 50, 75, 90, 95)),
            "inter_clip": inter_clip_stats,
            "inter_family": _quantile_summary(inter_fam_d, (10, 50, 90)),
            "intra_clip": intra_clip_stats,
            "inter_clip_nn": _quantile_summary(nn_inter_clip, (10, 50, 90)),
            "inter_family_nn": _quantile_summary(nn_inter_fam, (10, 50, 90)),
        },
        "temporal_smoothness": {
            "dt1_20ms": dt1_stats,
            "dt4_80ms": dt4_stats,
        },
        "separation_vs_dt4_ratio": sep_vs_dt4,
        "inter_vs_intra_ratio": inter_vs_intra,
        "elapsed_s": round(time.time() - t0, 3),
    }


def sample_probe_windows(
    clip_names: list[str],
    clip_start: np.ndarray,
    clip_len: np.ndarray,
    *,
    num_windows: int,
    probe_steps: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample stratified representative start windows across action families & clips."""
    rng = np.random.default_rng(seed)
    n_clips = len(clip_names)
    if n_clips == 0:
        raise ValueError("Motion library has no clips.")

    by_family: dict[str, list[int]] = defaultdict(list)
    for c, name in enumerate(clip_names):
        by_family[parse_action_family(name)].append(c)
    families = sorted(by_family.keys())
    for fam in families:
        rng.shuffle(by_family[fam])

    # Round-robin across action families so walk/run/dance/jump/getup/fight are evenly covered.
    fam_cursors = {fam: 0 for fam in families}
    selected_clips: list[int] = []
    while len(selected_clips) < num_windows:
        for fam in families:
            if len(selected_clips) >= num_windows:
                break
            pool = by_family[fam]
            idx = fam_cursors[fam] % len(pool)
            selected_clips.append(pool[idx])
            fam_cursors[fam] += 1

    windows: list[dict[str, Any]] = []
    for win_idx, c in enumerate(selected_clips):
        c_start = int(clip_start[c])
        c_len = int(clip_len[c])
        max_len = max(1, c_len - 1)
        win_len = min(int(probe_steps), max_len)
        # Keep interior start so the full probe_steps window fits cleanly inside the clip.
        max_offset = max(0, max_len - win_len)
        offset = int(rng.integers(0, max_offset + 1)) if max_offset > 0 else 0
        windows.append(
            {
                "window_id": win_idx,
                "clip_idx": int(c),
                "clip_name": clip_names[c],
                "action_family": parse_action_family(clip_names[c]),
                "start_frame": int(c_start + offset),
                "window_steps": int(win_len),
                "clip_end": int(c_start + c_len - 1),
            }
        )
    return windows


@torch.no_grad()
def select_adversarial_targets(
    z_ref: torch.Tensor,
    clip_id: torch.Tensor,
    clip_names: list[str],
    windows: list[dict[str, Any]],
    *,
    bank_stride: int = 10,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Select the nearest distinct-action-family (fallback: distinct-clip) latent for each window.

    Mirrors BFM-Zero's ``margin_probe.py`` strongest-adversarial-pull neighbor selection.
    """
    n_frames = z_ref.shape[0]
    stride = max(1, int(bank_stride))
    bank_idx = torch.arange(0, n_frames, stride, device=z_ref.device, dtype=torch.long)
    if bank_idx.numel() < len(clip_names):
        bank_idx = torch.arange(0, n_frames, device=z_ref.device, dtype=torch.long)
    bank_z = z_ref[bank_idx]
    bank_u = F.normalize(bank_z.double(), dim=-1, eps=1e-12)
    bank_cid = clip_id[bank_idx].detach().cpu().numpy()
    clip_fams = [parse_action_family(n) for n in clip_names]
    bank_fams = [clip_fams[int(c)] for c in bank_cid]

    start_frames = torch.tensor([w["start_frame"] for w in windows], device=z_ref.device, dtype=torch.long)
    anchor_u = F.normalize(z_ref[start_frames].double(), dim=-1, eps=1e-12)
    sims = (anchor_u @ bank_u.T).detach().cpu().numpy()  # (M, K)

    target_frame_indices: list[int] = []
    target_meta: list[dict[str, Any]] = []
    bank_idx_np = bank_idx.detach().cpu().numpy()
    for i, w in enumerate(windows):
        fam = w["action_family"]
        c_idx = w["clip_idx"]
        mask = np.array([bf != fam for bf in bank_fams], dtype=bool)
        if not mask.any():
            mask = bank_cid != c_idx
        if not mask.any():
            mask = np.ones(len(bank_cid), dtype=bool)
        row_sims = np.where(mask, sims[i], -np.inf)
        best_j = int(np.argmax(row_sims))
        tgt_frame = int(bank_idx_np[best_j])
        tgt_clip = int(bank_cid[best_j])
        target_frame_indices.append(tgt_frame)
        target_meta.append(
            {
                "target_frame": tgt_frame,
                "target_clip_idx": tgt_clip,
                "target_clip_name": clip_names[tgt_clip],
                "target_action_family": clip_fams[tgt_clip],
                "initial_cos_dist": float(max(0.0, min(2.0, 1.0 - float(sims[i, best_j])))),
            }
        )

    tgt_tensor = z_ref[torch.tensor(target_frame_indices, device=z_ref.device, dtype=torch.long)]
    return tgt_tensor, target_meta


# ---------------------------------------------------------------------------
# Simulator rollout engines (Suites A, B, C) sharing a SINGLE TrackingSim
# ---------------------------------------------------------------------------


class _NoOpRewardMDP:
    """Thin proxy around MDP for ``TrackingSim(..., eval_mode=True)``.

    Skips the redundant eager ``kin.forward`` inside ``env.step()`` since ``eval_mode=True``
    only relies on ``termination()`` and ``eval_latent_probe.py`` computes both heading-invariant
    and global rewards plus tracking errors directly from simulator body poses in one fused pass.
    """

    def __init__(self, mdp):
        self._mdp = mdp

    def __getattr__(self, name: str):
        return getattr(self._mdp, name)

    def reward(self, S, f, a, a_prev, terms: bool = False):
        zeros = torch.zeros(f.shape, device=f.device, dtype=torch.float32)
        return (zeros, {}) if terms else zeros


@torch.no_grad()
def _sim_tracked_bodies(env, tracked_ids: torch.Tensor, n_act: int):
    """Extract tracked-body world poses and velocities directly from MuJoCo-Warp simulator data."""
    from supermimic.rotations import quat_to_mat

    d = env.robot.data
    pose = d.body_link_pose_w.torch[:n_act].index_select(1, tracked_ids)
    vel = d.body_link_vel_w.torch[:n_act].index_select(1, tracked_ids)
    bp = pose[..., :3] - env.scene.env_origins[:n_act, None, :]
    q_xyzw = pose[..., 3:7]
    bR = quat_to_mat(torch.cat((q_xyzw[..., 3:4], q_xyzw[..., :3]), -1))
    bv = vel[..., :3]
    bw = vel[..., 3:6]
    return bp, bR, bv, bw


@torch.no_grad()
def compute_fused_rewards_and_errors(
    mdp,
    motion,
    S,
    tracked_bodies: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    f: torch.Tensor,
    a: torch.Tensor,
    a_prev: torch.Tensor,
    heading_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute heading-invariant reward, global reward, and all 7 step errors in one fused pass.

    Matches ``MDP.reward`` bit-for-bit in both heading-invariant and global modes (including
    exact legacy ``dR = yaw_mat(R @ rR^T)`` for global reward when ``heading_mode == 'pelvis_x'``)
    without calling eager ``kin.forward``.
    """
    from supermimic.motion import CONTROL_DT
    from supermimic.rotations import rot_angle_sq

    c = mdp.cfg
    p, R, _v, _w, q, _qd = S
    q = q[..., :29]
    bp, bR, bv, bw = tracked_bodies
    rp, rR = motion.root_p[f], motion.root_R[f]
    ref_bp_raw = motion.body_p[f]
    ref_bR_raw = motion.body_R[f]
    ref_bv_raw = motion.body_v[f]
    ref_bw_raw = motion.body_w[f]

    # Heading-invariant yaw delta: exact pure yaw between robot and reference heading frames.
    dR_hi = _yaw_mat(R, heading_mode) @ _yaw_mat(rR, heading_mode).transpose(-1, -2)
    dR_hi_b = dR_hi.unsqueeze(-3)
    dz = torch.cat((torch.zeros_like(p[..., :2]), rp[..., 2:3] - p[..., 2:3]), -1)
    rel_body_p = (ref_bp_raw - rp.unsqueeze(-2)).unsqueeze(-1)
    rel_ref_bp_hi = (dR_hi_b @ rel_body_p).squeeze(-1)
    diff_bp_hi = dz.unsqueeze(-2) + rel_ref_bp_hi - (bp - p.unsqueeze(-2))
    ref_bR_hi = dR_hi_b @ ref_bR_raw
    ref_bv_hi = (dR_hi_b @ ref_bv_raw.unsqueeze(-1)).squeeze(-1)
    ref_bw_hi = (dR_hi_b @ ref_bw_raw.unsqueeze(-1)).squeeze(-1)

    e_pos_hi = (diff_bp_hi ** 2).sum(-1).mean(-1)
    e_ori_hi = rot_angle_sq(ref_bR_hi, bR).mean(-1)
    e_lv_hi = ((ref_bv_hi - bv) ** 2).sum(-1).mean(-1)
    e_av_hi = ((ref_bw_hi - bw) ** 2).sum(-1).mean(-1)
    e_rz = (rp[..., 2] - p[..., 2]) ** 2
    dR_rR = dR_hi @ rR
    e_ro_hi = rot_angle_sq(dR_rR, R)

    r_track_hi = (
        torch.exp(-e_pos_hi / c.body_pos_std**2)
        + torch.exp(-e_ori_hi / c.body_ori_std**2)
        + torch.exp(-e_lv_hi / c.body_linvel_std**2)
        + torch.exp(-e_av_hi / c.body_angvel_std**2)
        + 0.5 * torch.exp(-e_rz / c.root_pos_std**2)
        + 0.5 * torch.exp(-e_ro_hi / c.root_ori_std**2)
    )

    # Global reward matches MDP(heading_mode=heading_mode, heading_invariant_reward=False)
    if heading_mode == "pelvis_x":
        dR_gl = _yaw_mat(R @ rR.transpose(-1, -2), "pelvis_x")
        dR_gl_b = dR_gl.unsqueeze(-3)
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp_gl = anchor.unsqueeze(-2) + (dR_gl_b @ rel_body_p).squeeze(-1)
        ref_bR_gl = dR_gl_b @ ref_bR_raw
        e_pos_gl = ((ref_bp_gl - bp) ** 2).sum(-1).mean(-1)
        e_ori_gl = rot_angle_sq(ref_bR_gl, bR).mean(-1)
    else:
        e_pos_gl = e_pos_hi
        e_ori_gl = e_ori_hi
    e_lv_gl = ((ref_bv_raw - bv) ** 2).sum(-1).mean(-1)
    e_av_gl = ((ref_bw_raw - bw) ** 2).sum(-1).mean(-1)
    e_rp_gl = ((rp - p) ** 2).sum(-1)
    e_ro_gl = rot_angle_sq(rR, R)

    r_track_gl = (
        torch.exp(-e_pos_gl / c.body_pos_std**2)
        + torch.exp(-e_ori_gl / c.body_ori_std**2)
        + torch.exp(-e_lv_gl / c.body_linvel_std**2)
        + torch.exp(-e_av_gl / c.body_angvel_std**2)
        + 0.5 * torch.exp(-e_rp_gl / c.root_pos_std**2)
        + 0.5 * torch.exp(-e_ro_gl / c.root_ori_std**2)
    )

    r_rate = ((a - a_prev) ** 2).sum(-1)
    r_lim = (torch.relu(q - mdp.soft_hi) + torch.relu(mdp.soft_lo - q)).sum(-1)
    pen = c.w_action_rate * r_rate + c.w_joint_limit * r_lim
    r_hi = (r_track_hi + pen) * CONTROL_DT
    r_gl = (r_track_gl + pen) * CONTROL_DT

    errs = {
        "body_pos_err_m": torch.linalg.norm(diff_bp_hi, dim=-1).mean(dim=-1),
        "body_ori_err_rad": _exact_rot_angle(ref_bR_hi, bR).mean(dim=-1),
        "body_linvel_err_mps": torch.linalg.norm(ref_bv_hi - bv, dim=-1).mean(dim=-1),
        "body_angvel_err_radps": torch.linalg.norm(ref_bw_hi - bw, dim=-1).mean(dim=-1),
        "height_err_m": (rp[..., 2] - p[..., 2]).abs(),
        "tilt_cos_err": (rR[..., 2, 2] - R[..., 2, 2]).abs(),
        "tilt_err_deg": _exact_rot_angle(dR_rR, R) * (180.0 / math.pi),
    }
    return r_hi, r_gl, errs


def _eval_rewards(mdp_hi, mdp_global, has_hi_flag: bool, S1, f1, a, a_prev, heading_mode: str):
    """Evaluate BOTH heading-invariant and global per-step rewards (standalone helper for unit tests)."""
    r_global = mdp_global.reward(S1, f1, a, a_prev)
    if has_hi_flag:
        r_hi = mdp_hi.reward(S1, f1, a, a_prev)
    else:
        r_hi = fallback_heading_invariant_reward(mdp_global, S1, f1, a, a_prev, heading_mode)
    return r_hi, r_global


@torch.no_grad()
def _run_full_clip_suite(
    env,
    pi,
    motion,
    mdp_obs,
    tracked_ids: torch.Tensor,
    *,
    hist_len: int,
    heading_mode: str,
    latent_mode: str,
    mode: str,
    z_ref: torch.Tensor | None = None,
    hold: int = 1,
    native_hi_reward: bool = False,
) -> dict[str, Any]:
    """Run all clips in ``motion`` through ``env`` (chunking if ``C > env.N``).

    ``mode == "online"`` uses ``pi(hist, motion.goal(env.f, S[0], S[1])[0])``.
    ``mode == "offline"`` uses ONLY precomputed ``z_ref[f_hold]`` via ``pi.decode(hist, z)``
    with ZERO real-time robot ``(p, R)`` feedback.
    """
    from supermimic.mdp import MAX_STEP_REWARD

    t0 = time.time()
    dev = env.device
    N = env.N
    C = len(motion.names)
    all_ids = torch.arange(N, device=dev, dtype=torch.long)

    ret_hi = torch.zeros(C, device=dev)
    ret_global = torch.zeros(C, device=dev)
    steps_taken = torch.zeros(C, device=dev)
    failed = torch.zeros(C, dtype=torch.bool, device=dev)

    err_keys = (
        "body_pos_err_m",
        "body_ori_err_rad",
        "body_linvel_err_mps",
        "body_angvel_err_radps",
        "height_err_m",
        "tilt_cos_err",
        "tilt_err_deg",
    )
    err_sums = {k: torch.zeros(C, device=dev) for k in err_keys}

    for chunk_start in range(0, C, N):
        chunk_end = min(chunk_start + N, C)
        n_act = chunk_end - chunk_start
        clip_indices = torch.arange(chunk_start, chunk_end, device=dev, dtype=torch.long)

        # Pad unused envs to clip 0's start frame so every env stays in-bounds.
        start_frames = torch.full((N,), int(motion.clip_start[0].item()), device=dev, dtype=torch.long)
        start_frames[:n_act] = motion.clip_start[clip_indices]
        env_clip_end = torch.full((N,), int(motion.clip_end[0].item()), device=dev, dtype=torch.long)
        env_clip_end[:n_act] = motion.clip_end[clip_indices]

        env.done_eval[:] = False
        env.failed_eval[:] = False
        env.reset(all_ids, start_frames)
        env.refresh()

        hist = None
        z_curr = None
        step_idx = 0
        while not bool(env.done_eval[:n_act].all()):
            S = env.state()
            o = mdp_obs.obs(S, env.a_prev, env.xi)
            hist = o.unsqueeze(1).repeat(1, hist_len, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)

            if mode == "online":
                g = motion.goal(env.f, S[0], S[1])[0]
                a = pi(hist, g)
            elif mode == "offline":
                assert z_ref is not None
                if z_curr is None or (step_idx % hold == 0):
                    z_curr = z_ref[env.f]
                a = policy_decode(pi, hist, z_curr, latent_mode=latent_mode)
            else:
                raise ValueError(f"Unknown rollout mode {mode!r}")

            alive_before = ~env.done_eval[:n_act].clone()
            out = env.step(a)
            S1 = env.state()
            f1 = out["f"] + 1

            # Slice active environments & reuse simulator body poses for single-pass fused reward + error accounting.
            S1_act = tuple(x[:n_act] for x in S1)
            f1_act = f1[:n_act]
            a_act = out["a"][:n_act]
            ap_act = out["a_prev"][:n_act]
            tracked_bodies = _sim_tracked_bodies(env, tracked_ids, n_act)
            r_hi, r_gl, errs = compute_fused_rewards_and_errors(
                mdp_obs, motion, S1_act, tracked_bodies, f1_act, a_act, ap_act, heading_mode
            )

            sl = slice(chunk_start, chunk_end)
            ret_hi[sl] += torch.where(alive_before, r_hi, 0.0)
            ret_global[sl] += torch.where(alive_before, r_gl, 0.0)
            steps_taken[sl] += alive_before.float()
            for k in err_keys:
                err_sums[k][sl] += torch.where(alive_before, errs[k], 0.0)

            env.f = torch.minimum(env.f, env_clip_end - 1)
            step_idx += 1

        failed[chunk_start:chunk_end] = env.failed_eval[:n_act]

    denom_clip = (motion.clip_len - 1).float().clamp(min=1.0) * MAX_STEP_REWARD
    norm_hi = ret_hi / denom_clip
    norm_gl = ret_global / denom_clip
    total_denom = (motion.clip_len - 1).sum().float().clamp(min=1.0) * MAX_STEP_REWARD
    steps_safe = steps_taken.clamp(min=1.0)
    total_steps = steps_taken.sum().clamp(min=1.0)

    clip_err_means = {k: err_sums[k] / steps_safe for k in err_keys}
    framew_err_means = {k: float((err_sums[k].sum() / total_steps).item()) for k in err_keys}
    failed_idx = failed.nonzero(as_tuple=False).flatten().tolist()

    per_clip = {}
    for i in range(C):
        per_clip[motion.names[i]] = {
            "norm_return_hi": round(float(norm_hi[i].item()), 5),
            "norm_return_global": round(float(norm_gl[i].item()), 5),
            "failed": bool(failed[i].item()),
            "steps": int(steps_taken[i].item()),
            "clip_len": int(motion.clip_len[i].item() - 1),
            "body_pos_err_m": round(float(clip_err_means["body_pos_err_m"][i].item()), 5),
            "body_ori_err_rad": round(float(clip_err_means["body_ori_err_rad"][i].item()), 5),
            "height_err_m": round(float(clip_err_means["height_err_m"][i].item()), 5),
            "tilt_err_deg": round(float(clip_err_means["tilt_err_deg"][i].item()), 3),
        }

    mean_ori_rad = float(clip_err_means["body_ori_err_rad"].mean().item())
    res: dict[str, Any] = {
        "norm_return": float((norm_hi if native_hi_reward else norm_gl).mean().item()),
        "norm_return_hi": float(norm_hi.mean().item()),
        "norm_return_hi_framew": float((ret_hi.sum() / total_denom).item()),
        "norm_return_global": float(norm_gl.mean().item()),
        "norm_return_global_framew": float((ret_global.sum() / total_denom).item()),
        "n_failed": int(failed.sum().item()),
        "num_clips": int(C),
        "survival_rate": float(1.0 - failed.float().mean().item()),
        "failed": [motion.names[i] for i in failed_idx],
        "mean_body_pos_err_m": float(clip_err_means["body_pos_err_m"].mean().item()),
        "mean_body_ori_err_rad": mean_ori_rad,
        "mean_body_ori_err_deg": float(mean_ori_rad * 180.0 / math.pi),
        "mean_body_linvel_err_mps": float(clip_err_means["body_linvel_err_mps"].mean().item()),
        "mean_body_angvel_err_radps": float(clip_err_means["body_angvel_err_radps"].mean().item()),
        "mean_height_err_m": float(clip_err_means["height_err_m"].mean().item()),
        "mean_tilt_err_deg": float(clip_err_means["tilt_err_deg"].mean().item()),
        "mean_tilt_cos_err": float(clip_err_means["tilt_cos_err"].mean().item()),
        "framew_errors": framew_err_means,
        "elapsed_s": round(time.time() - t0, 3),
        "per_clip": per_clip,
    }
    if mode == "offline":
        res["hold"] = int(hold)
        res["freq_hz"] = round(50.0 / float(hold), 3)
    return res


@torch.no_grad()
def _run_margin_cell(
    env,
    pi,
    motion,
    mdp_obs,
    tracked_ids: torch.Tensor,
    z_ref: torch.Tensor,
    windows: list[dict[str, Any]],
    *,
    hist_len: int,
    heading_mode: str,
    latent_mode: str,
    perturb_mode: str,
    margin_d: float,
    rand_dirs: torch.Tensor,
    target_z: torch.Tensor,
    probe_hold: int,
    fallback_radius: float,
) -> dict[str, Any]:
    """Run one ``(perturb_mode, margin_d)`` cell across all probe windows in parallel batches."""
    from supermimic.mdp import MAX_STEP_REWARD

    dev = env.device
    N = env.N
    M = len(windows)
    all_ids = torch.arange(N, device=dev, dtype=torch.long)

    start_all = torch.tensor([w["start_frame"] for w in windows], device=dev, dtype=torch.long)
    wlen_all = torch.tensor([w["window_steps"] for w in windows], device=dev, dtype=torch.long)
    cend_all = torch.tensor([w["clip_end"] for w in windows], device=dev, dtype=torch.long)

    ret_hi = torch.zeros(M, device=dev)
    ret_gl = torch.zeros(M, device=dev)
    steps_alive = torch.zeros(M, device=dev)
    failed = torch.zeros(M, dtype=torch.bool, device=dev)
    height_sum = torch.zeros(M, device=dev)
    height_max = torch.zeros(M, device=dev)
    tilt_deg_sum = torch.zeros(M, device=dev)
    tilt_cos_sum = torch.zeros(M, device=dev)
    bpos_sum = torch.zeros(M, device=dev)
    bori_sum = torch.zeros(M, device=dev)

    eff_cos_sum = torch.zeros(M, device=dev)
    eff_l2_sum = torch.zeros(M, device=dev)
    clamped_sum = torch.zeros(M, device=dev)
    refresh_count = torch.zeros(M, device=dev)

    for chunk_start in range(0, M, N):
        chunk_end = min(chunk_start + N, M)
        n_act = chunk_end - chunk_start
        sl = slice(chunk_start, chunk_end)

        starts = torch.full((N,), int(motion.clip_start[0].item()), device=dev, dtype=torch.long)
        starts[:n_act] = start_all[sl]
        cends = torch.full((N,), int(motion.clip_end[0].item()), device=dev, dtype=torch.long)
        cends[:n_act] = cend_all[sl]
        wlens = torch.ones(N, device=dev, dtype=torch.long)
        wlens[:n_act] = wlen_all[sl]
        max_steps = int(wlen_all[sl].max().item())

        rdir_chunk = torch.zeros((N, z_ref.shape[-1]), device=dev, dtype=rand_dirs.dtype)
        rdir_chunk[:n_act] = rand_dirs[sl]
        tgt_chunk = torch.zeros((N, z_ref.shape[-1]), device=dev, dtype=target_z.dtype)
        tgt_chunk[:n_act] = target_z[sl]

        env.done_eval[:] = False
        env.failed_eval[:] = False
        env.reset(all_ids, starts)
        env.refresh()

        done_win = torch.zeros(n_act, dtype=torch.bool, device=dev)
        failed_win = torch.zeros(n_act, dtype=torch.bool, device=dev)
        hist = None
        z_curr = None

        for step_idx in range(max_steps):
            if bool(done_win.all()):
                break
            S = env.state()
            o = mdp_obs.obs(S, env.a_prev, env.xi)
            hist = o.unsqueeze(1).repeat(1, hist_len, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)

            if z_curr is None or (step_idx % probe_hold == 0):
                z_base = z_ref[env.f]
                if margin_d <= 0.0 or perturb_mode == "baseline":
                    z_curr = z_base
                    eff_c = torch.zeros(N, device=dev)
                    eff_l2 = torch.zeros(N, device=dev)
                    clamped = torch.zeros(N, dtype=torch.bool, device=dev)
                elif perturb_mode == "isotropic":
                    z_curr, eff_c, eff_l2 = perturb_isotropic(
                        z_base, rdir_chunk, margin_d, fallback_radius=fallback_radius
                    )
                    clamped = torch.zeros(N, dtype=torch.bool, device=dev)
                elif perturb_mode == "directed":
                    z_curr, eff_c, eff_l2, clamped = perturb_directed(
                        z_base, tgt_chunk, rdir_chunk, margin_d, fallback_radius=fallback_radius
                    )
                else:
                    raise ValueError(f"Unknown perturb_mode {perturb_mode!r}")

                alive_now = ~done_win
                eff_cos_sum[sl] += torch.where(alive_now, eff_c[:n_act], 0.0)
                eff_l2_sum[sl] += torch.where(alive_now, eff_l2[:n_act], 0.0)
                clamped_sum[sl] += torch.where(alive_now, clamped[:n_act].float(), 0.0)
                refresh_count[sl] += alive_now.float()

            a = policy_decode(pi, hist, z_curr, latent_mode=latent_mode)
            alive_before = ~done_win.clone()
            out = env.step(a)
            S1 = env.state()
            f1 = out["f"] + 1

            S1_act = tuple(x[:n_act] for x in S1)
            f1_act = f1[:n_act]
            a_act = out["a"][:n_act]
            ap_act = out["a_prev"][:n_act]
            tracked_bodies = _sim_tracked_bodies(env, tracked_ids, n_act)
            r_hi, r_gl, errs = compute_fused_rewards_and_errors(
                mdp_obs, motion, S1_act, tracked_bodies, f1_act, a_act, ap_act, heading_mode
            )

            ret_hi[sl] += torch.where(alive_before, r_hi, 0.0)
            ret_gl[sl] += torch.where(alive_before, r_gl, 0.0)
            steps_alive[sl] += alive_before.float()
            height_sum[sl] += torch.where(alive_before, errs["height_err_m"], 0.0)
            height_max[sl] = torch.maximum(height_max[sl], torch.where(alive_before, errs["height_err_m"], 0.0))
            tilt_deg_sum[sl] += torch.where(alive_before, errs["tilt_err_deg"], 0.0)
            tilt_cos_sum[sl] += torch.where(alive_before, errs["tilt_cos_err"], 0.0)
            bpos_sum[sl] += torch.where(alive_before, errs["body_pos_err_m"], 0.0)
            bori_sum[sl] += torch.where(alive_before, errs["body_ori_err_rad"], 0.0)

            term_step = out["term"][:n_act]
            timeout_step = (step_idx + 1) >= wlens[:n_act]
            failed_win |= term_step & ~done_win
            done_win |= term_step | timeout_step
            env.f = torch.minimum(env.f, cends - 1)

        failed[sl] = failed_win

    denom = wlen_all.float().clamp(min=1.0) * MAX_STEP_REWARD
    norm_hi = ret_hi / denom
    norm_gl = ret_gl / denom
    steps_safe = steps_alive.clamp(min=1.0)
    ref_safe = refresh_count.clamp(min=1.0)

    return {
        "margin_d": float(margin_d),
        "effective_cos_dist": float((eff_cos_sum / ref_safe).mean().item()),
        "effective_rel_l2": float((eff_l2_sum / ref_safe).mean().item()),
        "clamped_frac": float((clamped_sum / ref_safe).mean().item()),
        "num_windows": int(M),
        "n_failed": int(failed.sum().item()),
        "survival_rate": float(1.0 - failed.float().mean().item()),
        "norm_return_hi": float(norm_hi.mean().item()),
        "norm_return_global": float(norm_gl.mean().item()),
        "mean_height_err_m": float((height_sum / steps_safe).mean().item()),
        "max_height_err_m": float(height_max.mean().item()),
        "mean_tilt_err_deg": float((tilt_deg_sum / steps_safe).mean().item()),
        "mean_tilt_cos_err": float((tilt_cos_sum / steps_safe).mean().item()),
        "mean_body_pos_err_m": float((bpos_sum / steps_safe).mean().item()),
        "mean_body_ori_err_rad": float((bori_sum / steps_safe).mean().item()),
        "mean_alive_steps": float(steps_alive.mean().item()),
    }


@torch.no_grad()
def run_margin_probe_suite(
    env,
    pi,
    motion,
    mdp_obs,
    tracked_ids: torch.Tensor,
    z_ref: torch.Tensor,
    *,
    hist_len: int,
    heading_mode: str,
    latent_mode: str,
    margins: tuple[float, ...],
    num_windows: int,
    probe_steps: int,
    probe_hold: int,
    seed: int,
) -> dict[str, Any]:
    """Suite C: Isotropic tangent + directed adversarial latent margin penetration probe."""
    t0 = time.time()
    dev = env.device
    windows = sample_probe_windows(
        motion.names,
        motion.clip_start.detach().cpu().numpy(),
        motion.clip_len.detach().cpu().numpy(),
        num_windows=num_windows,
        probe_steps=probe_steps,
        seed=seed,
    )
    target_z, target_meta = select_adversarial_targets(z_ref, motion.clip_id, motion.names, windows)

    # Common Random Numbers: fixed random directions across the entire margin sweep.
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1337)
    rand_dirs = torch.randn((len(windows), z_ref.shape[-1]), generator=gen, dtype=torch.float32).to(dev)
    fallback_radius = float(torch.linalg.norm(z_ref.float(), dim=-1).median().item())
    if not math.isfinite(fallback_radius) or fallback_radius < 1e-6:
        fallback_radius = 1.0

    # Evaluate d=0.0 baseline once and share between isotropic & directed modes (CRN).
    baseline_row = _run_margin_cell(
        env,
        pi,
        motion,
        mdp_obs,
        tracked_ids,
        z_ref,
        windows,
        hist_len=hist_len,
        heading_mode=heading_mode,
        latent_mode=latent_mode,
        perturb_mode="baseline",
        margin_d=0.0,
        rand_dirs=rand_dirs,
        target_z=target_z,
        probe_hold=probe_hold,
        fallback_radius=fallback_radius,
    )

    pos_margins = [d for d in margins if d > 0.0]
    iso_rows = [dict(baseline_row)]
    dir_rows = [dict(baseline_row)]

    for d in pos_margins:
        iso_rows.append(
            _run_margin_cell(
                env,
                pi,
                motion,
                mdp_obs,
                tracked_ids,
                z_ref,
                windows,
                hist_len=hist_len,
                heading_mode=heading_mode,
                latent_mode=latent_mode,
                perturb_mode="isotropic",
                margin_d=d,
                rand_dirs=rand_dirs,
                target_z=target_z,
                probe_hold=probe_hold,
                fallback_radius=fallback_radius,
            )
        )
        dir_rows.append(
            _run_margin_cell(
                env,
                pi,
                motion,
                mdp_obs,
                tracked_ids,
                z_ref,
                windows,
                hist_len=hist_len,
                heading_mode=heading_mode,
                latent_mode=latent_mode,
                perturb_mode="directed",
                margin_d=d,
                rand_dirs=rand_dirs,
                target_z=target_z,
                probe_hold=probe_hold,
                fallback_radius=fallback_radius,
            )
        )

    safe_iso = compute_safe_margin(iso_rows)
    safe_dir = compute_safe_margin(dir_rows)
    safe_min = min(safe_iso, safe_dir) if (safe_iso is not None and safe_dir is not None) else None

    fam_counts = Counter(w["action_family"] for w in windows)
    init_target_d = [t["initial_cos_dist"] for t in target_meta]

    return {
        "config": {
            "margins": [float(d) for d in margins],
            "num_windows": int(len(windows)),
            "probe_steps": int(probe_steps),
            "probe_hold": int(probe_hold),
            "seed": int(seed),
            "safe_survival_threshold": SAFE_SURVIVAL_THRESHOLD,
            "safe_return_threshold": SAFE_RETURN_THRESHOLD,
            "latent_mode": latent_mode,
        },
        "safe_margin_iso": safe_iso,
        "safe_margin_dir": safe_dir,
        "safe_margin_min": safe_min,
        "windows_summary": {
            "num_windows": int(len(windows)),
            "unique_clips": int(len({w["clip_idx"] for w in windows})),
            "action_family_counts": dict(sorted(fam_counts.items())),
            "adversarial_target_init_cos_dist": _quantile_summary(np.asarray(init_target_d, dtype=np.float64), (10, 50, 90)),
        },
        "modes": {
            "isotropic": iso_rows,
            "directed": dir_rows,
        },
        "elapsed_s": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Suite E: Closed-loop Interpolation, Cross-Motion Transition & Sphere Prior
# ---------------------------------------------------------------------------


def _select_interp_pairs(
    clip_names: list[str],
    clip_start: np.ndarray,
    clip_len: np.ndarray,
    *,
    num_pairs: int,
    min_steps: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample stratified (A, B) clip pairs (75% cross-family, 25% within-family)."""
    rng = np.random.default_rng(seed + 7919)
    n_clips = len(clip_names)
    if n_clips == 0:
        raise ValueError("Motion library has no clips.")
    fams = [parse_action_family(n) for n in clip_names]
    eligible = [c for c in range(n_clips) if int(clip_len[c]) > max(2, min_steps)]
    if not eligible:
        eligible = list(range(n_clips))

    def _pick_start(c: int) -> int:
        c_start = int(clip_start[c])
        c_len = int(clip_len[c])
        max_off = max(0, c_len - 1 - min_steps)
        return c_start + (int(rng.integers(0, max_off + 1)) if max_off > 0 else 0)

    pairs: list[dict[str, Any]] = []
    for i in range(num_pairs):
        ca = int(eligible[i % len(eligible)])
        want_cross = (i % 4) != 3
        if want_cross:
            cands = [c for c in eligible if fams[c] != fams[ca]]
        else:
            cands = [c for c in eligible if fams[c] == fams[ca] and c != ca]
        if not cands:
            cands = [c for c in eligible if c != ca] or [ca]
        cb = int(cands[int(rng.integers(0, len(cands)))])
        pairs.append(
            {
                "pair_id": i,
                "clip_a": ca,
                "clip_b": cb,
                "name_a": clip_names[ca],
                "name_b": clip_names[cb],
                "family_a": fams[ca],
                "family_b": fams[cb],
                "cross_family": fams[ca] != fams[cb],
                "start_a": _pick_start(ca),
                "start_b": _pick_start(cb),
            }
        )
    return pairs


def _spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation between two 1D arrays without scipy dependency."""
    if len(x) < 2:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float((rx @ ry) / denom) if denom > 1e-12 else 0.0


@torch.no_grad()
def _run_interp_batch(
    env,
    pi,
    motion,
    mdp,
    tracked_ids: torch.Tensor,
    start_frames: torch.Tensor,
    z_seq: torch.Tensor,
    *,
    hist_len: int,
    heading_mode: str,
    min_height: float,
    amp_disc=None,
    eval_f_a: torch.Tensor | None = None,
    eval_f_b: torch.Tensor | None = None,
    post_b_start: int | None = None,
    record_limit: int = 0,
) -> dict[str, Any]:
    """Execute ``M`` closed-loop rollouts of length ``T`` driven by precomputed ``z_seq (T, M, D)``."""
    from supermimic.mdp import FOOT_BODY_NAMES, MAX_STEP_REWARD, NUM_J, amp_transition_features
    from supermimic.motion import CONTROL_DT
    from supermimic.robot import TRACKED_BODIES, robot_total_mass_kg
    from supermimic.rotations import mat_to_quat

    T, M, _ = z_seq.shape
    dev = z_seq.device
    cap = env.N
    robot_name = getattr(mdp.kin, "robot_name", "g1")
    bw_n = float(robot_total_mass_kg(robot_name)) * 9.81
    tracked_foot_mask = torch.tensor([n in FOOT_BODY_NAMES for n in TRACKED_BODIES], dtype=torch.bool, device=dev)
    tracked_nonfoot_mask = ~tracked_foot_mask
    cf_body_names = env.contact_body_names() if hasattr(env, "contact_body_names") else []
    has_cf = bool(cf_body_names) and (hasattr(env, "contact_forces_w") and env.contact_forces_w() is not None)
    if has_cf:
        cf_foot_mask = torch.tensor(
            [any(fn in bname for fn in FOOT_BODY_NAMES) for bname in cf_body_names],
            dtype=torch.bool,
            device=dev,
        )
        cf_nonfoot_mask = ~cf_foot_mask
    else:
        cf_foot_mask = None
        cf_nonfoot_mask = None

    surv_all = np.zeros(M, dtype=bool)
    alive_steps_all = np.zeros(M, dtype=np.float64)
    act_rate_all = np.zeros(M, dtype=np.float64)
    jlim_all = np.zeros(M, dtype=np.float64)
    amp_score_all = np.full(M, np.nan, dtype=np.float64)
    mean_pz_all = np.zeros(M, dtype=np.float64)
    tail_pz_all = np.zeros(M, dtype=np.float64)
    tail_r22_all = np.zeros(M, dtype=np.float64)
    q_steady_all = np.zeros((M, NUM_J), dtype=np.float64)
    d_to_a_all = np.full(M, np.nan, dtype=np.float64)
    d_to_b_all = np.full(M, np.nan, dtype=np.float64)
    post_b_ret_all = np.full(M, np.nan, dtype=np.float64)
    post_b_surv_all = np.full(M, np.nan, dtype=np.float64)

    # Impact & contact-force diagnostics (per-rollout peaks + alive-step series for p95)
    peak_root_az_g_all = np.zeros(M, dtype=np.float64)
    peak_root_vz_all = np.zeros(M, dtype=np.float64)
    peak_foot_slam_v_all = np.zeros(M, dtype=np.float64)
    peak_nonfoot_slam_v_all = np.zeros(M, dtype=np.float64)
    peak_foot_imp_a_all = np.zeros(M, dtype=np.float64)
    peak_nonfoot_imp_a_all = np.zeros(M, dtype=np.float64)
    peak_qdd_all = np.zeros(M, dtype=np.float64)
    peak_total_grf_bw_all = np.full(M, np.nan, dtype=np.float64)
    peak_foot_f_bw_all = np.full(M, np.nan, dtype=np.float64)
    peak_nonfoot_f_bw_all = np.full(M, np.nan, dtype=np.float64)
    peak_nonfoot_f_n_all = np.full(M, np.nan, dtype=np.float64)
    step_torque_ratio_list: list[np.ndarray] = []
    step_total_grf_bw_list: list[np.ndarray] = []
    step_nonfoot_f_bw_list: list[np.ndarray] = []

    rec_root_p, rec_root_quat, rec_q, rec_f, rec_alive = [], [], [], [], []

    for c0 in range(0, M, cap):
        c1 = min(c0 + cap, M)
        n_act = c1 - c0
        ids = torch.arange(env.N, device=dev)
        f_init = torch.empty(env.N, dtype=torch.long, device=dev)
        f_init[:n_act] = start_frames[c0:c1]
        if n_act < env.N:
            f_init[n_act:] = start_frames[c0]
        env.done_eval[:] = False
        env.failed_eval[:] = False
        env.reset(ids, f_init)
        env.refresh()

        alive = torch.ones(n_act, dtype=torch.bool, device=dev)
        steps_alive = torch.zeros(n_act, device=dev)
        act_rate_sum = torch.zeros(n_act, device=dev)
        jlim_sum = torch.zeros(n_act, device=dev)
        amp_sum = torch.zeros(n_act, device=dev)
        pz_sum = torch.zeros(n_act, device=dev)
        tail_pz_sum = torch.zeros(n_act, device=dev)
        tail_r22_sum = torch.zeros(n_act, device=dev)
        q_tail_sum = torch.zeros(n_act, NUM_J, device=dev)
        q_tail_cnt = torch.zeros(n_act, device=dev)
        da_sum = torch.zeros(n_act, device=dev)
        db_sum = torch.zeros(n_act, device=dev)
        post_ret = torch.zeros(n_act, device=dev)
        post_steps = torch.zeros(n_act, device=dev)
        post_alive_b = torch.ones(n_act, dtype=torch.bool, device=dev)
        peak_root_az_g = torch.zeros(n_act, device=dev)
        peak_root_vz = torch.zeros(n_act, device=dev)
        peak_foot_slam_v = torch.zeros(n_act, device=dev)
        peak_nonfoot_slam_v = torch.zeros(n_act, device=dev)
        peak_foot_imp_a = torch.zeros(n_act, device=dev)
        peak_nonfoot_imp_a = torch.zeros(n_act, device=dev)
        peak_qdd = torch.zeros(n_act, device=dev)
        peak_total_grf_bw = torch.zeros(n_act, device=dev)
        peak_foot_f_bw = torch.zeros(n_act, device=dev)
        peak_nonfoot_f_bw = torch.zeros(n_act, device=dev)
        peak_nonfoot_f_n = torch.zeros(n_act, device=dev)

        hist = None
        S_prev = None
        tb_prev = None
        tail_start = max(0, T - min(50, T // 2))
        do_rec = record_limit > 0 and c0 == 0
        rec_n = min(record_limit, n_act) if do_rec else 0

        for t in range(T):
            S_full = env.state()
            o_full = mdp.obs(S_full, env.a_prev, env.xi)
            hist = o_full.unsqueeze(1).repeat(1, hist_len, 1) if hist is None else torch.cat((hist[:, 1:], o_full.unsqueeze(1)), 1)

            z_step = torch.zeros(env.N, z_seq.shape[-1], device=dev, dtype=z_seq.dtype)
            z_step[:n_act] = z_seq[t, c0:c1]
            if n_act < env.N:
                z_step[n_act:] = z_seq[t, c0]
            a_full = pi.decode(hist, z_step)
            a_prev_act = env.a_prev[:n_act].clone()

            if do_rec:
                rec_root_p.append(S_full[0][:rec_n].cpu())
                rec_root_quat.append(mat_to_quat(S_full[1][:rec_n]).cpu())
                rec_q.append(S_full[4][:rec_n, :NUM_J].cpu())
                f_rec = eval_f_b[t, c0 : c0 + rec_n].cpu() if eval_f_b is not None else env.f[:rec_n].cpu()
                rec_f.append(f_rec)
                rec_alive.append(alive[:rec_n].cpu())

            S_prev = tuple(x[:n_act] for x in S_full)
            tb_prev = _sim_tracked_bodies(env, tracked_ids, n_act)
            xi_prev = env.xi[:n_act]

            env.step(a_full)
            env.f = torch.minimum(env.f, motion.clip_end[motion.clip_id[env.f]] - 1)

            S1_full = env.state()
            S1 = tuple(x[:n_act] for x in S1_full)
            tb1 = _sim_tracked_bodies(env, tracked_ids, n_act)
            a_act = a_full[:n_act]

            phys_fail = mdp.mix_hard_termination(S1, min_height=min_height)
            alive_f = alive.float()
            steps_alive += alive_f
            act_rate_sum += alive_f * ((a_act - a_prev_act) ** 2).sum(-1)
            q_act = S1[4][..., :NUM_J]
            jlim_sum += alive_f * (torch.relu(q_act - mdp.soft_hi) + torch.relu(mdp.soft_lo - q_act)).sum(-1)
            pz_sum += alive_f * S1[0][..., 2]

            # Kinematic & actuator impact metrics (skip t == 0 reset impulse artifact)
            if t >= 1:
                root_az_g = ((S1[2][..., 2] - S_prev[2][..., 2]) / (CONTROL_DT * 9.81)).clamp(min=0.0)
                root_vz = S1[2][..., 2].abs()
                z_min_b = torch.minimum(tb_prev[0][..., 2], tb1[0][..., 2])
                near_g = z_min_b < 0.14
                slam_v = (-tb_prev[2][..., 2]).clamp(min=0.0) * near_g.float()
                imp_a = ((tb1[2][..., 2] - tb_prev[2][..., 2]) / CONTROL_DT).clamp(min=0.0) * near_g.float()
                foot_sv = slam_v[:, tracked_foot_mask].amax(dim=-1)
                nonfoot_sv = slam_v[:, tracked_nonfoot_mask].amax(dim=-1)
                foot_ia = imp_a[:, tracked_foot_mask].amax(dim=-1)
                nonfoot_ia = imp_a[:, tracked_nonfoot_mask].amax(dim=-1)
                qdd_max = ((S1[5][..., :NUM_J] - S_prev[5][..., :NUM_J]) / CONTROL_DT).abs().amax(dim=-1)
                peak_root_az_g = torch.maximum(peak_root_az_g, root_az_g * alive_f)
                peak_root_vz = torch.maximum(peak_root_vz, root_vz * alive_f)
                peak_foot_slam_v = torch.maximum(peak_foot_slam_v, foot_sv * alive_f)
                peak_nonfoot_slam_v = torch.maximum(peak_nonfoot_slam_v, nonfoot_sv * alive_f)
                peak_foot_imp_a = torch.maximum(peak_foot_imp_a, foot_ia * alive_f)
                peak_nonfoot_imp_a = torch.maximum(peak_nonfoot_imp_a, nonfoot_ia * alive_f)
                peak_qdd = torch.maximum(peak_qdd, qdd_max * alive_f)
                if hasattr(mdp, "kp") and hasattr(mdp, "effort_limit"):
                    q_tgt = mdp.default_q + xi_prev[:, 1:30] + mdp.action_scale * a_act
                    tau_cmd = mdp.kp * (q_tgt - S_prev[4][..., :NUM_J]) - mdp.kd * S_prev[5][..., :NUM_J]
                    tau_ratio = (tau_cmd.abs() / mdp.effort_limit).amax(dim=-1)
                    if alive.any():
                        step_torque_ratio_list.append(tau_ratio[alive].cpu().numpy())
                if has_cf:
                    cf = env.contact_forces_w()[:n_act]
                    cf_norm = torch.linalg.norm(cf, dim=-1)
                    tot_grf_bw = cf[..., 2].clamp(min=0.0).sum(dim=-1) / bw_n
                    foot_f_bw = cf_norm[:, cf_foot_mask].amax(dim=-1) / bw_n if cf_foot_mask.any() else torch.zeros_like(tot_grf_bw)
                    nonfoot_f_n = cf_norm[:, cf_nonfoot_mask].amax(dim=-1) if cf_nonfoot_mask.any() else torch.zeros_like(tot_grf_bw)
                    nonfoot_f_bw = nonfoot_f_n / bw_n
                    peak_total_grf_bw = torch.maximum(peak_total_grf_bw, tot_grf_bw * alive_f)
                    peak_foot_f_bw = torch.maximum(peak_foot_f_bw, foot_f_bw * alive_f)
                    peak_nonfoot_f_bw = torch.maximum(peak_nonfoot_f_bw, nonfoot_f_bw * alive_f)
                    peak_nonfoot_f_n = torch.maximum(peak_nonfoot_f_n, nonfoot_f_n * alive_f)
                    if alive.any():
                        step_total_grf_bw_list.append(tot_grf_bw[alive].cpu().numpy())
                        step_nonfoot_f_bw_list.append(nonfoot_f_bw[alive].cpu().numpy())

            if amp_disc is not None and S_prev is not None and tb_prev is not None:
                x_tr = amp_transition_features(S_prev, tb_prev[0], S1, tb1[0], heading_mode=heading_mode)
                amp_sum += alive_f * amp_disc.style_reward(x_tr)

            if t >= tail_start:
                q_tail_sum += alive_f[:, None] * q_act
                tail_pz_sum += alive_f * S1[0][..., 2]
                tail_r22_sum += alive_f * S1[1][..., 2, 2]
                q_tail_cnt += alive_f
                if eval_f_a is not None:
                    da_sum += alive_f * torch.linalg.norm(q_act - motion.q[eval_f_a[t, c0:c1]], dim=-1)
                if eval_f_b is not None:
                    db_sum += alive_f * torch.linalg.norm(q_act - motion.q[eval_f_b[t, c0:c1]], dim=-1)

            if post_b_start is not None and eval_f_b is not None and t >= post_b_start:
                fb_t = eval_f_b[t, c0:c1]
                r_hi, _, _ = compute_fused_rewards_and_errors(mdp, motion, S1, tb1, fb_t, a_act, a_prev_act, heading_mode)
                b_fail = mdp.termination(S1, fb_t)
                post_alive_b &= (~b_fail) & alive
                post_ret += torch.where(alive, r_hi, 0.0)
                post_steps += alive_f

            alive &= ~phys_fail

        denom = steps_alive.clamp(min=1.0)
        surv_all[c0:c1] = alive.cpu().numpy()
        alive_steps_all[c0:c1] = steps_alive.cpu().numpy()
        act_rate_all[c0:c1] = (act_rate_sum / denom).cpu().numpy()
        jlim_all[c0:c1] = (jlim_sum / denom).cpu().numpy()
        mean_pz_all[c0:c1] = (pz_sum / denom).cpu().numpy()
        if amp_disc is not None:
            amp_score_all[c0:c1] = (amp_sum / denom).cpu().numpy()
        t_denom = q_tail_cnt.clamp(min=1.0)
        q_steady_all[c0:c1] = (q_tail_sum / t_denom[:, None]).cpu().numpy()
        tail_pz_all[c0:c1] = (tail_pz_sum / t_denom).cpu().numpy()
        tail_r22_all[c0:c1] = (tail_r22_sum / t_denom).cpu().numpy()
        if eval_f_a is not None:
            d_to_a_all[c0:c1] = (da_sum / t_denom).cpu().numpy()
        if eval_f_b is not None:
            d_to_b_all[c0:c1] = (db_sum / t_denom).cpu().numpy()
        if post_b_start is not None and eval_f_b is not None:
            n_post = max(1, T - post_b_start)
            post_b_ret_all[c0:c1] = (post_ret / (float(n_post) * MAX_STEP_REWARD)).cpu().numpy()
            post_b_surv_all[c0:c1] = post_alive_b.float().cpu().numpy()
        peak_root_az_g_all[c0:c1] = peak_root_az_g.cpu().numpy()
        peak_root_vz_all[c0:c1] = peak_root_vz.cpu().numpy()
        peak_foot_slam_v_all[c0:c1] = peak_foot_slam_v.cpu().numpy()
        peak_nonfoot_slam_v_all[c0:c1] = peak_nonfoot_slam_v.cpu().numpy()
        peak_foot_imp_a_all[c0:c1] = peak_foot_imp_a.cpu().numpy()
        peak_nonfoot_imp_a_all[c0:c1] = peak_nonfoot_imp_a.cpu().numpy()
        peak_qdd_all[c0:c1] = peak_qdd.cpu().numpy()
        if has_cf:
            peak_total_grf_bw_all[c0:c1] = peak_total_grf_bw.cpu().numpy()
            peak_foot_f_bw_all[c0:c1] = peak_foot_f_bw.cpu().numpy()
            peak_nonfoot_f_bw_all[c0:c1] = peak_nonfoot_f_bw.cpu().numpy()
            peak_nonfoot_f_n_all[c0:c1] = peak_nonfoot_f_n.cpu().numpy()

    impact_summary: dict[str, float] = {
        "mean_peak_root_az_g": round(float(np.mean(peak_root_az_g_all)), 3),
        "p90_peak_root_az_g": round(float(np.percentile(peak_root_az_g_all, 90)), 3),
        "mean_peak_root_vz_mps": round(float(np.mean(peak_root_vz_all)), 3),
        "mean_peak_nonfoot_slam_vel_mps": round(float(np.mean(peak_nonfoot_slam_v_all)), 3),
        "mean_peak_nonfoot_impact_acc": round(float(np.mean(peak_nonfoot_imp_a_all)), 2),
        "mean_peak_foot_slam_vel_mps": round(float(np.mean(peak_foot_slam_v_all)), 3),
        "mean_peak_foot_impact_acc": round(float(np.mean(peak_foot_imp_a_all)), 2),
        "mean_peak_qdd_radps2": round(float(np.mean(peak_qdd_all)), 1),
    }
    if step_torque_ratio_list:
        tr_cat = np.concatenate(step_torque_ratio_list)
        impact_summary["p95_torque_ratio"] = round(float(np.percentile(tr_cat, 95)), 3)
    if has_cf:
        impact_summary["mean_peak_total_grf_bw"] = round(float(np.nanmean(peak_total_grf_bw_all)), 3)
        impact_summary["p90_peak_total_grf_bw"] = round(float(np.nanpercentile(peak_total_grf_bw_all, 90)), 3)
        impact_summary["mean_peak_foot_force_bw"] = round(float(np.nanmean(peak_foot_f_bw_all)), 3)
        impact_summary["mean_peak_nonfoot_force_bw"] = round(float(np.nanmean(peak_nonfoot_f_bw_all)), 3)
        impact_summary["mean_peak_nonfoot_force_n"] = round(float(np.nanmean(peak_nonfoot_f_n_all)), 1)
        if step_total_grf_bw_list:
            impact_summary["p95_total_grf_bw"] = round(float(np.percentile(np.concatenate(step_total_grf_bw_list), 95)), 3)
        if step_nonfoot_f_bw_list:
            impact_summary["p95_nonfoot_force_bw"] = round(float(np.percentile(np.concatenate(step_nonfoot_f_bw_list), 95)), 3)

    res: dict[str, Any] = {
        "survival_rate": float(surv_all.mean()),
        "mean_alive_steps": float(alive_steps_all.mean()),
        "mean_action_rate": float(act_rate_all.mean()),
        "mean_joint_limit": float(jlim_all.mean()),
        "mean_root_height_m": float(mean_pz_all.mean()),
        "impact": impact_summary,
        "tail_pz": tail_pz_all,
        "tail_r22": tail_r22_all,
        "q_steady": q_steady_all,
        "surv_mask": surv_all,
        "d_to_a": d_to_a_all,
        "d_to_b": d_to_b_all,
        "post_b_ret": post_b_ret_all,
        "post_b_surv": post_b_surv_all,
    }
    if amp_disc is not None:
        res["mean_amp_score"] = float(np.nanmean(amp_score_all))
    if rec_root_p:
        res["recorded"] = {
            "root_p": torch.stack(rec_root_p).numpy(),
            "root_quat": torch.stack(rec_root_quat).numpy(),
            "q": torch.stack(rec_q).numpy(),
            "f": torch.stack(rec_f).numpy(),
            "alive": torch.stack(rec_alive).numpy(),
        }
    return res


def _apply_zoh_seq(z_seq: torch.Tensor, hold: int) -> torch.Tensor:
    if hold <= 1:
        return z_seq
    T = z_seq.shape[0]
    idx = (torch.arange(T, device=z_seq.device) // hold) * hold
    return z_seq[idx]


@torch.no_grad()
def run_interp_probe_suite(
    env,
    pi,
    motion,
    mdp,
    tracked_ids: torch.Tensor,
    z_ref: torch.Tensor,
    *,
    hist_len: int,
    heading_mode: str,
    latent_mode: str,
    num_pairs: int = 16,
    prior_samples: int = 64,
    interp_steps: int = 150,
    min_height: float = 0.10,
    seed: int = 42,
    amp_disc=None,
    record_path: str | None = None,
) -> dict[str, Any]:
    """Suite E: SLERP sweep monotonicity, cross-motion SLERP transitions, and sphere prior sampling."""
    from supermimic.networks import sample_sphere_prior, sphere_slerp

    t0 = time.time()
    dev = z_ref.device
    z_dim = z_ref.shape[-1]
    clip_start_np = motion.clip_start.cpu().numpy()
    clip_len_np = motion.clip_len.cpu().numpy()
    pairs = _select_interp_pairs(
        motion.names, clip_start_np, clip_len_np, num_pairs=num_pairs, min_steps=max(interp_steps, 140), seed=seed
    )
    M = len(pairs)
    f_a0 = torch.tensor([p["start_a"] for p in pairs], dtype=torch.long, device=dev)
    f_b0 = torch.tensor([p["start_b"] for p in pairs], dtype=torch.long, device=dev)
    end_a = motion.clip_end[motion.clip_id[f_a0]]
    end_b = motion.clip_end[motion.clip_id[f_b0]]

    def _interp_z(u, v, alpha):
        if latent_mode == "sphere":
            return sphere_slerp(u, v, alpha)
        return (1.0 - alpha) * u + alpha * v

    rec_clips: list[tuple[str, dict[str, np.ndarray]]] = []

    # ---- E1: Pairwise SLERP Sweep ----
    alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
    ts = torch.arange(interp_steps, device=dev).unsqueeze(1)
    f_a_seq = torch.minimum(f_a0.unsqueeze(0) + ts, end_a.unsqueeze(0))
    f_b_seq = torch.minimum(f_b0.unsqueeze(0) + ts, end_b.unsqueeze(0))
    z_a_seq = z_ref[f_a_seq]
    z_b_seq = z_ref[f_b_seq]

    slerp_sweep: dict[str, Any] = {}
    for hold in (1, 4):
        rows = []
        delta_ab_mat = np.zeros((len(alphas), M), dtype=np.float64)
        for ai, alpha in enumerate(alphas):
            z_seq = _apply_zoh_seq(_interp_z(z_a_seq, z_b_seq, alpha), hold)
            rec_n = 4 if (record_path and hold == 4 and abs(alpha - 0.5) < 1e-6) else 0
            out = _run_interp_batch(
                env, pi, motion, mdp, tracked_ids, f_a0, z_seq,
                hist_len=hist_len, heading_mode=heading_mode, min_height=min_height,
                amp_disc=amp_disc, eval_f_a=f_a_seq, eval_f_b=f_b_seq, record_limit=rec_n,
            )
            delta_ab_mat[ai] = out["d_to_a"] - out["d_to_b"]
            row = {
                "alpha": float(alpha),
                "survival_rate": round(out["survival_rate"], 4),
                "mean_alive_steps": round(out["mean_alive_steps"], 2),
                "mean_action_rate": round(out["mean_action_rate"], 4),
                "mean_joint_limit": round(out["mean_joint_limit"], 5),
                "mean_d_to_a": round(float(np.nanmean(out["d_to_a"])), 4),
                "mean_d_to_b": round(float(np.nanmean(out["d_to_b"])), 4),
                "impact": out["impact"],
            }
            if "mean_amp_score" in out:
                row["mean_amp_score"] = round(out["mean_amp_score"], 4)
            rows.append(row)
            if "recorded" in out:
                for k in range(rec_n):
                    lbl = f"E1_slerp05_h4_{pairs[k]['name_a']}_to_{pairs[k]['name_b']}"
                    rec_clips.append((lbl, {kk: vv[:, k] for kk, vv in out["recorded"].items()}))
        alpha_arr = np.asarray(alphas, dtype=np.float64)
        spearmans = [_spearman_rank_corr(alpha_arr, delta_ab_mat[:, j]) for j in range(M)]
        slerp_sweep[f"hold_{hold}"] = {
            "per_alpha": rows,
            "mid_survival_rate": rows[2]["survival_rate"],
            "semantic_monotonicity_spearman": round(float(np.nanmean(spearmans)), 4),
        }

    # ---- E2: Cross-Motion SLERP Transitions (A -> B) ----
    pre_steps, post_steps = 25, 75
    transitions: dict[str, Any] = {}
    for ramp_steps in (20, 40):
        T_tr = pre_steps + ramp_steps + post_steps
        ts_tr = torch.arange(T_tr, device=dev).unsqueeze(1)
        fa_tr = torch.minimum(f_a0.unsqueeze(0) + ts_tr, end_a.unsqueeze(0))
        fb_tr = torch.minimum(f_b0.unsqueeze(0) + ts_tr, end_b.unsqueeze(0))
        alpha_tr = ((ts_tr.float() - float(pre_steps)) / float(ramp_steps)).clamp(0.0, 1.0)
        z_raw_tr = _interp_z(z_ref[fa_tr], z_ref[fb_tr], alpha_tr)
        for hold in (1, 4):
            z_seq_tr = _apply_zoh_seq(z_raw_tr, hold)
            rec_n = 4 if (record_path and hold == 4 and ramp_steps == 20) else 0
            out = _run_interp_batch(
                env, pi, motion, mdp, tracked_ids, f_a0, z_seq_tr,
                hist_len=hist_len, heading_mode=heading_mode, min_height=min_height,
                amp_disc=amp_disc, eval_f_a=fa_tr, eval_f_b=fb_tr,
                post_b_start=pre_steps + ramp_steps + 25, record_limit=rec_n,
            )
            key = f"ramp{ramp_steps}_hold{hold}"
            entry = {
                "ramp_s": round(ramp_steps * 0.02, 2),
                "hold": int(hold),
                "survival_rate": round(out["survival_rate"], 4),
                "post_b_hi_return": round(float(np.nanmean(out["post_b_ret"])), 4),
                "post_b_track_survival": round(float(np.nanmean(out["post_b_surv"])), 4),
                "mean_action_rate": round(out["mean_action_rate"], 4),
                "impact": out["impact"],
            }
            if "mean_amp_score" in out:
                entry["mean_amp_score"] = round(out["mean_amp_score"], 4)
            transitions[key] = entry
            if "recorded" in out:
                for k in range(rec_n):
                    lbl = f"E2_trans{ramp_steps}_h4_{pairs[k]['name_a']}_to_{pairs[k]['name_b']}"
                    rec_clips.append((lbl, {kk: vv[:, k] for kk, vv in out["recorded"].items()}))

    # ---- E2b: Cross-Height Low-to-High Transitions (kneel/low -> walk/upright) ----
    low_to_high: dict[str, Any] = {}
    root_pz_np = motion.root_p[:, 2].cpu().numpy()
    lh_rng = np.random.default_rng(seed + 4242)
    lh_pre, lh_post = 25, 125
    lh_min_len = lh_pre + 20 + lh_post
    # Candidate low-posture frames (prefer kneel clips when present) and high-posture frames (prefer walk clips)
    low_frames_pref, low_frames_any = [], []
    high_frames_pref, high_frames_any = [], []
    for ci, cname in enumerate(motion.names):
        cs = int(clip_start_np[ci])
        cl = int(clip_len_np[ci])
        max_f = cs + cl - 1 - lh_min_len
        if max_f < cs:
            continue
        pzs = root_pz_np[cs : max_f + 1]
        low_idx = np.flatnonzero(pzs < 0.48)
        high_idx = np.flatnonzero(pzs > 0.68)
        cname_l = cname.lower()
        if low_idx.size > 0:
            pick = cs + int(low_idx[int(lh_rng.integers(0, low_idx.size))])
            low_frames_any.append((ci, pick))
            if "kneel" in cname_l:
                low_frames_pref.append((ci, pick))
        if high_idx.size > 0:
            pick = cs + int(high_idx[int(lh_rng.integers(0, high_idx.size))])
            high_frames_any.append((ci, pick))
            if parse_action_family(cname) == "walk":
                high_frames_pref.append((ci, pick))
    low_pool = low_frames_pref if len(low_frames_pref) >= 4 else low_frames_any
    high_pool = high_frames_pref if len(high_frames_pref) >= 2 else high_frames_any
    if low_pool and high_pool:
        n_lh = min(num_pairs, max(len(low_pool), 1))
        lh_a_idx = [low_pool[int(lh_rng.integers(0, len(low_pool)))] for _ in range(n_lh)]
        lh_b_idx = [high_pool[int(lh_rng.integers(0, len(high_pool)))] for _ in range(n_lh)]
        f_lha = torch.tensor([x[1] for x in lh_a_idx], dtype=torch.long, device=dev)
        f_lhb = torch.tensor([x[1] for x in lh_b_idx], dtype=torch.long, device=dev)
        end_lha = motion.clip_end[motion.clip_id[f_lha]]
        end_lhb = motion.clip_end[motion.clip_id[f_lhb]]
        start_pz_mean = float(motion.root_p[f_lha, 2].mean().item())
        target_pz_mean = float(motion.root_p[f_lhb, 2].mean().item())
        for ramp_steps in (0, 20):
            T_lh = lh_pre + ramp_steps + lh_post
            ts_lh = torch.arange(T_lh, device=dev).unsqueeze(1)
            fa_lh = torch.minimum(f_lha.unsqueeze(0) + ts_lh, end_lha.unsqueeze(0))
            fb_lh = torch.minimum(f_lhb.unsqueeze(0) + ts_lh, end_lhb.unsqueeze(0))
            if ramp_steps <= 0:
                alpha_lh = (ts_lh >= lh_pre).float()
            else:
                alpha_lh = ((ts_lh.float() - float(lh_pre)) / float(ramp_steps)).clamp(0.0, 1.0)
            z_lh = _apply_zoh_seq(_interp_z(z_ref[fa_lh], z_ref[fb_lh], alpha_lh), 4)
            rec_n = min(4, n_lh) if (record_path and ramp_steps == 0) else 0
            out_lh = _run_interp_batch(
                env, pi, motion, mdp, tracked_ids, f_lha, z_lh,
                hist_len=hist_len, heading_mode=heading_mode, min_height=min_height,
                amp_disc=amp_disc, eval_f_a=fa_lh, eval_f_b=fb_lh,
                post_b_start=lh_pre + ramp_steps + 75, record_limit=rec_n,
            )
            reached = out_lh["surv_mask"] & (out_lh["tail_pz"] >= 0.62) & (out_lh["tail_r22"] >= 0.70)
            final_pz = float(np.nanmean(out_lh["tail_pz"]))
            key = "hard_switch_hold4" if ramp_steps == 0 else f"ramp{ramp_steps}_hold4"
            low_to_high[key] = {
                "num_pairs": int(n_lh),
                "ramp_s": round(ramp_steps * 0.02, 2),
                "hold": 4,
                "survival_rate": round(out_lh["survival_rate"], 4),
                "start_pz_m": round(start_pz_mean, 4),
                "target_pz_m": round(target_pz_mean, 4),
                "final_pz_m": round(final_pz, 4),
                "height_gain_m": round(final_pz - start_pz_mean, 4),
                "reached_upright_rate": round(float(reached.mean()), 4),
                "post_b_hi_return": round(float(np.nanmean(out_lh["post_b_ret"])), 4),
                "post_b_track_survival": round(float(np.nanmean(out_lh["post_b_surv"])), 4),
                "mean_action_rate": round(out_lh["mean_action_rate"], 4),
                "impact": out_lh["impact"],
            }
            if "mean_amp_score" in out_lh:
                low_to_high[key]["mean_amp_score"] = round(out_lh["mean_amp_score"], 4)
            if "recorded" in out_lh:
                for k in range(rec_n):
                    na = motion.names[lh_a_idx[k][0]]
                    nb = motion.names[lh_b_idx[k][0]]
                    rec_clips.append((f"E2b_low2high_hard_h4_{na}_to_{nb}", {kk: vv[:, k] for kk, vv in out_lh["recorded"].items()}))

    # ---- E3: Sphere Prior Random Sampling ----
    g_prior = torch.Generator(device=dev).manual_seed(seed + 1337)
    prior_wins = sample_probe_windows(
        motion.names, clip_start_np, clip_len_np, num_windows=prior_samples, probe_steps=interp_steps, seed=seed + 313
    )
    f_p0 = torch.tensor([w["start_frame"] for w in prior_wins], dtype=torch.long, device=dev)
    end_p = motion.clip_end[motion.clip_id[f_p0]]
    ts_p = torch.arange(interp_steps, device=dev).unsqueeze(1)
    fp_seq = torch.minimum(f_p0.unsqueeze(0) + ts_p, end_p.unsqueeze(0))
    z_a_p = z_ref[fp_seq]

    def _sample_prior_vecs(n_vecs: int) -> torch.Tensor:
        if latent_mode == "sphere":
            return sample_sphere_prior((n_vecs, z_dim), dev, generator=g_prior)
        return torch.empty((n_vecs, z_dim), device=dev).uniform_(-1.0, 1.0, generator=g_prior)

    # Constant prior: ramp from z_A over 20 steps then hold random z
    z_rand_const = _sample_prior_vecs(prior_samples).unsqueeze(0).expand(interp_steps, -1, -1)
    alpha_p_const = (ts_p.float() / 20.0).clamp(0.0, 1.0)
    z_prior_const = _apply_zoh_seq(_interp_z(z_a_p, z_rand_const, alpha_p_const), 4)
    out_p_const = _run_interp_batch(
        env, pi, motion, mdp, tracked_ids, f_p0, z_prior_const,
        hist_len=hist_len, heading_mode=heading_mode, min_height=min_height,
        amp_disc=amp_disc, record_limit=4 if record_path else 0,
    )
    surv_c = out_p_const["surv_mask"]
    q_std_const = float(out_p_const["q_steady"][surv_c].std(axis=0).mean()) if surv_c.sum() >= 2 else 0.0
    if "recorded" in out_p_const:
        for k in range(min(4, prior_samples)):
            rec_clips.append((f"E3_prior_const_{k}", {kk: vv[:, k] for kk, vv in out_p_const["recorded"].items()}))

    # Switching prior: jump to a fresh random z every 50 steps (1.0 s)
    n_seg = max(1, (interp_steps + 49) // 50)
    z_segs = _sample_prior_vecs(n_seg * prior_samples).view(n_seg, prior_samples, z_dim)
    seg_idx = (torch.arange(interp_steps, device=dev) // 50).clamp(max=n_seg - 1)
    z_prior_switch = _apply_zoh_seq(z_segs[seg_idx], 4)
    out_p_switch = _run_interp_batch(
        env, pi, motion, mdp, tracked_ids, f_p0, z_prior_switch,
        hist_len=hist_len, heading_mode=heading_mode, min_height=min_height,
        amp_disc=amp_disc,
    )
    surv_s = out_p_switch["surv_mask"]
    q_std_switch = float(out_p_switch["q_steady"][surv_s].std(axis=0).mean()) if surv_s.sum() >= 2 else 0.0

    prior_res = {
        "constant_hold4": {
            "survival_rate": round(out_p_const["survival_rate"], 4),
            "mean_alive_steps": round(out_p_const["mean_alive_steps"], 2),
            "posture_diversity_q_std": round(q_std_const, 4),
            "mean_action_rate": round(out_p_const["mean_action_rate"], 4),
            "impact": out_p_const["impact"],
            **({"mean_amp_score": round(out_p_const["mean_amp_score"], 4)} if "mean_amp_score" in out_p_const else {}),
        },
        "switching_1s_hold4": {
            "survival_rate": round(out_p_switch["survival_rate"], 4),
            "mean_alive_steps": round(out_p_switch["mean_alive_steps"], 2),
            "posture_diversity_q_std": round(q_std_switch, 4),
            "mean_action_rate": round(out_p_switch["mean_action_rate"], 4),
            "impact": out_p_switch["impact"],
            **({"mean_amp_score": round(out_p_switch["mean_amp_score"], 4)} if "mean_amp_score" in out_p_switch else {}),
        },
    }

    if record_path and rec_clips:
        max_T = max(c[1]["root_p"].shape[0] for c in rec_clips)
        n_c = len(rec_clips)
        pad_rp = np.zeros((max_T, n_c, 3), dtype=np.float32)
        pad_rq = np.zeros((max_T, n_c, 4), dtype=np.float32)
        pad_rq[..., 0] = 1.0
        pad_q = np.zeros((max_T, n_c, 29), dtype=np.float32)
        pad_f = np.zeros((max_T, n_c), dtype=np.int64)
        pad_al = np.zeros((max_T, n_c), dtype=bool)
        for ci, (_, tr) in enumerate(rec_clips):
            lt = tr["root_p"].shape[0]
            pad_rp[:lt, ci] = tr["root_p"]
            pad_rq[:lt, ci] = tr["root_quat"]
            pad_q[:lt, ci] = tr["q"]
            pad_f[:lt, ci] = tr["f"]
            pad_al[:lt, ci] = tr["alive"]
        os.makedirs(os.path.dirname(os.path.abspath(record_path)), exist_ok=True)
        np.savez_compressed(
            record_path,
            names=np.array([c[0] for c in rec_clips]),
            root_p=pad_rp,
            root_quat=pad_rq,
            q=pad_q,
            f=pad_f,
            alive=pad_al,
            ref_root_p=motion.root_p.cpu().numpy(),
            ref_root_R=motion.root_R.cpu().numpy(),
            ref_q=motion.q.cpu().numpy(),
            clip_start=motion.clip_start.cpu().numpy(),
            clip_len=motion.clip_len.cpu().numpy(),
        )

    return {
        "config": {
            "num_pairs": int(M),
            "prior_samples": int(prior_samples),
            "interp_steps": int(interp_steps),
            "min_height": float(min_height),
            "seed": int(seed),
            "has_amp_disc": amp_disc is not None,
        },
        "slerp_sweep": slerp_sweep,
        "slerp_transition": transitions,
        **({"low_to_high_transition": low_to_high} if low_to_high else {}),
        "prior_random": prior_res,
        "elapsed_s": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Concise stdout summary table
# ---------------------------------------------------------------------------


def format_stdout_summary(report: dict[str, Any]) -> str:
    """Format a compact, readable summary of all executed suites for stdout."""
    ck = report["checkpoint"]
    ds = report["dataset"]
    lines = [
        "=" * 86,
        f"SuperMimic FSM-Prior Readiness Probe | {os.path.basename(ck['path'])} (it {ck['iteration']})",
        f"Config: robot={ck['robot']} z_dim={ck['z_dim']} latent={ck['latent_mode']} "
        f"heading={ck['heading_mode']} decoupled={ck['decoupled_goal']} "
        f"hold={ck['z_hold_choices']} noise={ck['z_noise_cos']} unif={ck['z_unif_weight']}",
        f"Dataset: {ds['num_clips']} clips, {ds['num_frames']} frames ({ds['source']})",
        "-" * 86,
    ]

    if "online_eval" in report or "offline_replay" in report:
        lines.append(f"{'Rollout Suite':<24} | {'HI Ret':>7} | {'Glb Ret':>7} | {'Fail':>7} | {'Pos(cm)':>7} | {'Ori(deg)':>8} | {'Tilt(deg)':>9}")
        lines.append("-" * 86)

        def _row(label: str, d: dict[str, Any]) -> str:
            return (
                f"{label:<24} | {d['norm_return_hi']:>7.4f} | {d['norm_return_global']:>7.4f} | "
                f"{d['n_failed']:>3d}/{d['num_clips']:<3d} | {100.0 * d['mean_body_pos_err_m']:>7.2f} | "
                f"{d['mean_body_ori_err_deg']:>8.2f} | {d['mean_tilt_err_deg']:>9.2f}"
            )

        if "online_eval" in report:
            lines.append(_row("A: Online Native", report["online_eval"]))
        if "offline_replay" in report:
            off = report["offline_replay"]
            if "hold_1_50hz" in off:
                lines.append(_row("B: Offline z_ref 50Hz", off["hold_1_50hz"]))
            if "hold_4_12p5hz" in off:
                lines.append(_row("B: Offline z_ref 12.5Hz", off["hold_4_12p5hz"]))
        lines.append("-" * 86)

    if "margin_probe" in report:
        mp = report["margin_probe"]
        s_iso = f"{mp['safe_margin_iso']:.2f}" if mp["safe_margin_iso"] is not None else "N/A"
        s_dir = f"{mp['safe_margin_dir']:.2f}" if mp["safe_margin_dir"] is not None else "N/A"
        lines.append(
            f"C: Latent Margin Probe (M={mp['config']['num_windows']}, T={mp['config']['probe_steps']}, "
            f"hold={mp['config']['probe_hold']}) | Safe d (>=95% surv & >=0.70 ret): iso={s_iso}, dir={s_dir}"
        )
        lines.append(
            f"{'d':>6} | {'Iso Surv':>8} {'Iso Ret':>8} {'Iso Z(cm)':>9} {'Iso Tilt':>8} | "
            f"{'Dir Surv':>8} {'Dir Ret':>8} {'Dir Eff_d':>9} {'Dir Tilt':>8}"
        )
        for ri, rd in zip(mp["modes"]["isotropic"], mp["modes"]["directed"]):
            lines.append(
                f"{ri['margin_d']:>6.2f} | {100.0 * ri['survival_rate']:>7.1f}% {ri['norm_return_hi']:>8.4f} "
                f"{100.0 * ri['mean_height_err_m']:>9.2f} {ri['mean_tilt_err_deg']:>7.2f}° | "
                f"{100.0 * rd['survival_rate']:>7.1f}% {rd['norm_return_hi']:>8.4f} "
                f"{rd['effective_cos_dist']:>9.4f} {rd['mean_tilt_err_deg']:>7.2f}°"
            )
        lines.append("-" * 86)

    if "geometry" in report:
        g = report["geometry"]
        pw = g["pairwise_cosine_dist"]
        tm = g["temporal_smoothness"]
        top8 = g["top_k_explained_variance"].get("8", float("nan"))
        top16 = g["top_k_explained_variance"].get("16", float("nan"))
        lines.append(
            f"D: Latent Geometry | EffRank={g['effective_rank']:.2f}/{g['z_dim']} ({100.0 * g['effective_rank_ratio']:.1f}%) "
            f"Centered={g['effective_rank_centered']:.2f} | MRL={g['mean_resultant_length']:.3f} | "
            f"Unif(t=2)={g['uniformity_loss_t2']:.3f}"
        )
        lines.append(
            f"   Top-8 var={100.0 * top8:.1f}% Top-16 var={100.0 * top16:.1f}% | "
            f"Norm={g['norm']['mean']:.3f}±{g['norm']['std']:.3f} | "
            f"Inter-clip d={pw['inter_clip']['mean']:.3f} (p10={pw['inter_clip']['p10']:.3f}, p50={pw['inter_clip']['p50']:.3f}, p90={pw['inter_clip']['p90']:.3f})"
        )
        lines.append(
            f"   Inter-clip NN p50={pw['inter_clip_nn']['p50']:.3f} (p10={pw['inter_clip_nn']['p10']:.3f}) | "
            f"Intra-clip d={pw['intra_clip']['mean']:.3f} | "
            f"Temporal dt1={tm['dt1_20ms']['mean']:.4f}, dt4={tm['dt4_80ms']['mean']:.4f} "
            f"(sep/dt4={g['separation_vs_dt4_ratio']:.1f}x)"
        )
        lines.append("-" * 86)

    if "interp_probe" in report:
        ip = report["interp_probe"]
        sw1 = ip["slerp_sweep"]["hold_1"]
        sw4 = ip["slerp_sweep"]["hold_4"]
        tr20 = ip["slerp_transition"]["ramp20_hold4"]
        tr40 = ip["slerp_transition"]["ramp40_hold4"]
        pr_c = ip["prior_random"]["constant_hold4"]
        pr_s = ip["prior_random"]["switching_1s_hold4"]
        lines.append(
            f"E: Latent Interpolation Probe (pairs={ip['config']['num_pairs']}, prior={ip['config']['prior_samples']})"
        )
        lines.append(
            f"   E1 SLERP@0.5 Surv: 50Hz={100.0 * sw1['mid_survival_rate']:.1f}% (mono={sw1['semantic_monotonicity_spearman']:+.2f}) | "
            f"12.5Hz={100.0 * sw4['mid_survival_rate']:.1f}% (mono={sw4['semantic_monotonicity_spearman']:+.2f})"
        )
        lines.append(
            f"   E2 Transition A->B (12.5Hz): 0.4s surv={100.0 * tr20['survival_rate']:.1f}% postB_ret={tr20['post_b_hi_return']:.3f} | "
            f"0.8s surv={100.0 * tr40['survival_rate']:.1f}% postB_ret={tr40['post_b_hi_return']:.3f}"
        )
        if "low_to_high_transition" in ip:
            l2h = ip["low_to_high_transition"]
            lh0 = l2h.get("hard_switch_hold4")
            lh20 = l2h.get("ramp20_hold4")
            if lh0 and lh20:
                lines.append(
                    f"   E2b Low->High (12.5Hz): hard upright={100.0 * lh0['reached_upright_rate']:.1f}% "
                    f"(pz {lh0['start_pz_m']:.2f}->{lh0['final_pz_m']:.2f}m, postB={lh0['post_b_hi_return']:.3f}) | "
                    f"0.4s upright={100.0 * lh20['reached_upright_rate']:.1f}% "
                    f"(pz {lh20['start_pz_m']:.2f}->{lh20['final_pz_m']:.2f}m, postB={lh20['post_b_hi_return']:.3f})"
                )
                imp0 = lh0.get("impact")
                if imp0:
                    cf_part = ""
                    if "mean_peak_total_grf_bw" in imp0:
                        cf_part = (
                            f"GRF={imp0['mean_peak_total_grf_bw']:.2f}BW "
                            f"nonfootF={imp0['mean_peak_nonfoot_force_bw']:.2f}BW({imp0['mean_peak_nonfoot_force_n']:.0f}N) "
                            f"footF={imp0['mean_peak_foot_force_bw']:.2f}BW | "
                        )
                    lines.append(
                        f"   E2b Impact (hard): {cf_part}"
                        f"az={imp0['mean_peak_root_az_g']:.2f}g vz={imp0['mean_peak_root_vz_mps']:.2f}m/s | "
                        f"nonfoot slam={imp0['mean_peak_nonfoot_slam_vel_mps']:.2f}m/s/{imp0['mean_peak_nonfoot_impact_acc']:.0f}m/s² | "
                        f"foot slam={imp0['mean_peak_foot_slam_vel_mps']:.2f}m/s/{imp0['mean_peak_foot_impact_acc']:.0f}m/s²"
                    )
        lines.append(
            f"   E3 Sphere Prior (12.5Hz): const surv={100.0 * pr_c['survival_rate']:.1f}% q_std={pr_c['posture_diversity_q_std']:.3f} | "
            f"switch1s surv={100.0 * pr_s['survival_rate']:.1f}% q_std={pr_s['posture_diversity_q_std']:.3f}"
        )
        lines.append("=" * 86)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_base_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate a SuperMimic checkpoint on FSM-Prior readiness suites (A: online, B: offline z_ref, C: margin probe, D: geometry)."
    )
    p.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pt)")
    p.add_argument("--out", type=str, required=True, help="Output directory (writes <out>/probe_report.json) or explicit .json file path")
    p.add_argument("--robot", choices=["g1", "h180", "g1_head_flex"], default=None, help="Robot type (default: auto-detected from checkpoint)")
    p.add_argument("--motion_dir", type=str, default=None, help="Directory of motion CSV clips (default: ckpt motion_file if present, else data/lafan1_g1)")
    p.add_argument("--motion_file", type=str, default=None, help="Optional joblib motion pickle file (overrides --motion_dir)")
    p.add_argument(
        "--suite",
        type=str,
        default="all",
        help="Comma-separated suites: all, core (A-D), online (A), offline (B), margin (C), geometry (D), interp (E).",
    )
    p.add_argument("--num_probe_windows", type=int, default=64, help="Number of stratified clip windows for Suite C margin probe")
    p.add_argument("--probe_steps", type=int, default=150, help="Rollout length in 50 Hz steps per Suite C window (150 = 3.0 s)")
    p.add_argument("--probe_hold", type=int, default=1, help="Latent ZOH refresh interval in steps during Suite C (1=50Hz, 4=12.5Hz)")
    p.add_argument(
        "--probe_margins",
        type=str,
        default=",".join(f"{d:g}" for d in DEFAULT_MARGINS),
        help="Comma-separated cosine-distance margins for Suite C",
    )
    p.add_argument("--interp_pairs", type=int, default=16, help="Number of (A, B) clip pairs for Suite E SLERP & transition probe")
    p.add_argument("--interp_prior_samples", type=int, default=64, help="Number of random sphere samples for Suite E prior probe")
    p.add_argument("--interp_steps", type=int, default=150, help="Rollout steps for Suite E SLERP sweep & prior probe")
    p.add_argument("--interp_min_height", type=float, default=0.10, help="Physical safety floor height (m) for Suite E")
    p.add_argument("--record_interp", type=str, default=None, help="Optional .npz path to save representative Suite E trajectories")
    p.add_argument("--max_sim_envs", type=int, default=256, help="Cap on vectorized simulator envs in the single TrackingSim launch")
    p.add_argument("--geometry_max_pairs", type=int, default=4096, help="Max sampled frames for pairwise cosine distance stats in Suite D")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for probe sampling & geometry subsampling")
    return p


def _resolve_out_path(out_arg: str) -> str:
    if out_arg.endswith(".json"):
        parent = os.path.dirname(os.path.abspath(out_arg))
        os.makedirs(parent, exist_ok=True)
        return os.path.abspath(out_arg)
    os.makedirs(out_arg, exist_ok=True)
    return os.path.join(os.path.abspath(out_arg), "probe_report.json")


def resolve_motion_source(
    motion_file: str | None,
    motion_dir: str | None,
    meta: dict[str, Any],
) -> tuple[str | None, str | None]:
    """Resolve motion source with priority: --motion_file > --motion_dir > ckpt motion_file > data/lafan1_g1."""
    if motion_file is not None:
        return motion_file, motion_dir
    if motion_dir is not None:
        return None, motion_dir
    ckpt_mf = meta.get("motion_file")
    if ckpt_mf:
        cand = ckpt_mf if os.path.isabs(ckpt_mf) else os.path.join(REPO, ckpt_mf)
        if os.path.exists(cand):
            return cand, None
        raise FileNotFoundError(
            f"Checkpoint motion_file not found: {cand}. Pass --motion_file or --motion_dir explicitly."
        )
    return None, os.path.join(REPO, "data", "lafan1_g1")


def main(argv: list[str] | None = None) -> None:
    parser = _build_base_parser()
    # Pre-parse to determine whether Isaac Lab launcher args are needed (allows --suite geometry without Isaac Lab).
    pre_args, _ = parser.parse_known_args(argv)
    suites = parse_suites(pre_args.suite)
    needs_sim = any(s in ("online", "offline", "margin", "interp") for s in suites)

    if needs_sim:
        from isaaclab.app import add_launcher_args, launch_simulation

        add_launcher_args(parser)
    else:
        default_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        parser.add_argument("--device", type=str, default=default_dev, help="Torch device for non-sim suites (default: auto)")

    args = parser.parse_args(argv)
    margins = parse_margins(args.probe_margins)
    if args.probe_hold < 1:
        raise ValueError(f"--probe_hold must be >= 1, got {args.probe_hold}")
    if args.num_probe_windows < 1:
        raise ValueError(f"--num_probe_windows must be >= 1, got {args.num_probe_windows}")

    dev = str(getattr(args, "device", "cuda:0" if needs_sim else ("cuda:0" if torch.cuda.is_available() else "cpu")))
    if dev.startswith("cuda") and not torch.cuda.is_available():
        if needs_sim:
            raise RuntimeError("Simulation suites require a CUDA GPU, but torch.cuda.is_available() is False.")
        dev = "cpu"
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    ck, meta = load_checkpoint_meta(args.ckpt, dev)
    if args.robot is not None and args.robot != meta["robot"]:
        raise ValueError(f"--robot={args.robot} does not match checkpoint robot={meta['robot']}")
    robot = meta["robot"]

    # Resolve motion source: explicit --motion_file > explicit --motion_dir > ckpt motion_file > default data/lafan1_g1
    motion_file, motion_dir = resolve_motion_source(args.motion_file, args.motion_dir, meta)

    from supermimic.kinematics import G1Kinematics

    try:
        kin = G1Kinematics(dev, robot=robot)
    except Exception as exc:
        if needs_sim:
            raise
        print(f"[warn] G1Kinematics unavailable ({exc}); using stub FK for geometry-only audit.", file=sys.stderr)
        kin = _NullKinematics(dev, robot=robot)

    motion, motion_source = build_motion_lib(
        motion_dir=motion_dir,
        motion_file=motion_file,
        kin=kin,
        device=dev,
        heading_mode=meta["heading_mode"],
        decoupled_goal=meta["decoupled_goal"],
    )
    pi = build_policy(ck, meta, dev)

    # Precompute offline z_ref ONCE using reference poses only (reused by Suites B, C, D, E).
    z_ref = None
    if any(s in ("offline", "margin", "geometry", "interp") for s in suites):
        z_ref = precompute_z_ref(
            pi,
            motion,
            latent_mode=meta["latent_mode"],
            decoupled_goal=meta["decoupled_goal"],
        )

    amp_disc = None
    if "interp" in suites and "amp_disc" in ck:
        from supermimic.mdp import AMP_TRANS_DIM
        from supermimic.networks import AMPDiscriminator

        amp_disc = AMPDiscriminator(AMP_TRANS_DIM).to(dev)
        amp_disc.load_state_dict(ck["amp_disc"])
        amp_disc.eval()

    fam_counts = Counter(parse_action_family(n) for n in motion.names)
    report: dict[str, Any] = {
        "schema_version": 1,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": {k: v for k, v in meta.items() if k != "args"},
        "checkpoint_args": meta["args"],
        "dataset": {
            "source": motion_source,
            "num_clips": int(len(motion.names)),
            "num_frames": int(motion.num_frames),
            "action_families": dict(sorted(fam_counts.items())),
        },
        "suites_run": suites,
    }

    # Suite D (no simulator needed)
    if "geometry" in suites:
        assert z_ref is not None
        report["geometry"] = compute_geometry_audit(
            z_ref,
            motion.clip_id,
            motion.names,
            latent_mode=meta["latent_mode"],
            seed=args.seed,
            max_pairs=args.geometry_max_pairs,
        )

    # Suites A, B, C inside a SINGLE simulator launch!
    if needs_sim:
        from supermimic.env import TrackingSim, make_sim
        from supermimic.robot import TRACKED_BODIES, default_joint_pos_list

        default_q = torch.tensor(default_joint_pos_list(robot), device=dev, dtype=torch.float32)
        mdp_native = build_mdp(
            kin,
            motion,
            default_q,
            heading_mode=meta["heading_mode"],
            heading_invariant_reward=meta["heading_invariant_reward"],
        )

        n_clips = len(motion.names)
        req_envs = max(
            n_clips if ("online" in suites or "offline" in suites) else 1,
            args.num_probe_windows if "margin" in suites else 1,
            max(args.interp_pairs, args.interp_prior_samples) if "interp" in suites else 1,
        )
        num_envs = max(1, min(req_envs, int(args.max_sim_envs)))

        sim_cfg = make_sim(dev, args)
        with launch_simulation(sim_cfg, args):
            sim_kw = _filter_kwargs(
                TrackingSim.__init__,
                {"eval_mode": True, "enable_contact_sensor": ("interp" in suites)},
            )
            env = TrackingSim(sim_cfg, num_envs, motion, _NoOpRewardMDP(mdp_native), **sim_kw)
            tracked_ids = torch.tensor(
                [env.robot.body_names.index(b) for b in TRACKED_BODIES],
                device=dev,
                dtype=torch.long,
            )

            if "online" in suites:
                report["online_eval"] = _run_full_clip_suite(
                    env,
                    pi,
                    motion,
                    mdp_native,
                    tracked_ids,
                    hist_len=meta["hist"],
                    heading_mode=meta["heading_mode"],
                    latent_mode=meta["latent_mode"],
                    mode="online",
                    native_hi_reward=meta["heading_invariant_reward"],
                )

            if "offline" in suites:
                assert z_ref is not None
                res_h1 = _run_full_clip_suite(
                    env,
                    pi,
                    motion,
                    mdp_native,
                    tracked_ids,
                    hist_len=meta["hist"],
                    heading_mode=meta["heading_mode"],
                    latent_mode=meta["latent_mode"],
                    mode="offline",
                    z_ref=z_ref,
                    hold=1,
                    native_hi_reward=meta["heading_invariant_reward"],
                )
                res_h4 = _run_full_clip_suite(
                    env,
                    pi,
                    motion,
                    mdp_native,
                    tracked_ids,
                    hist_len=meta["hist"],
                    heading_mode=meta["heading_mode"],
                    latent_mode=meta["latent_mode"],
                    mode="offline",
                    z_ref=z_ref,
                    hold=4,
                    native_hi_reward=meta["heading_invariant_reward"],
                )
                if "online_eval" in report:
                    on_hi = report["online_eval"]["norm_return_hi"]
                    res_h1["delta_vs_online_hi"] = round(res_h1["norm_return_hi"] - on_hi, 5)
                    res_h4["delta_vs_online_hi"] = round(res_h4["norm_return_hi"] - on_hi, 5)
                res_h4["delta_vs_hold1_hi"] = round(res_h4["norm_return_hi"] - res_h1["norm_return_hi"], 5)
                report["offline_replay"] = {
                    "hold_1_50hz": res_h1,
                    "hold_4_12p5hz": res_h4,
                }

            if "margin" in suites:
                assert z_ref is not None
                report["margin_probe"] = run_margin_probe_suite(
                    env,
                    pi,
                    motion,
                    mdp_native,
                    tracked_ids,
                    z_ref,
                    hist_len=meta["hist"],
                    heading_mode=meta["heading_mode"],
                    latent_mode=meta["latent_mode"],
                    margins=margins,
                    num_windows=args.num_probe_windows,
                    probe_steps=args.probe_steps,
                    probe_hold=args.probe_hold,
                    seed=args.seed,
                )

            if "interp" in suites:
                assert z_ref is not None
                report["interp_probe"] = run_interp_probe_suite(
                    env,
                    pi,
                    motion,
                    mdp_native,
                    tracked_ids,
                    z_ref,
                    hist_len=meta["hist"],
                    heading_mode=meta["heading_mode"],
                    latent_mode=meta["latent_mode"],
                    num_pairs=args.interp_pairs,
                    prior_samples=args.interp_prior_samples,
                    interp_steps=args.interp_steps,
                    min_height=args.interp_min_height,
                    seed=args.seed,
                    amp_disc=amp_disc,
                    record_path=args.record_interp,
                )

    out_path = _resolve_out_path(args.out)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, out_path)

    print(format_stdout_summary(report), flush=True)
    print(f"Wrote report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
