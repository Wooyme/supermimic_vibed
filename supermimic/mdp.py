"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: pelvis position, rotation matrix, world linear/angular
velocity of the pelvis link frame, joint positions and velocities.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .dimensions import STATE_DIM, XI_DIM, inv_dim_for
from .head_shell import HEAD_SHELL_DR_DIM, normalize_head_shell_xi
from .kinematics import G1Kinematics
from .motion import CONTROL_DT, WM_GOAL_DIM, MotionLib
from .rotations import mat_to_6d, quat_to_mat, mat_to_quat, rot_angle_sq, yaw_mat

OBS_DIM = 29 + 29 + 3 + 3 + 29
NUM_J = 29

# Table A.1 sensor noise (uniform half-widths)
OBS_NOISE = torch.cat(
    (
        torch.full((29,), 0.01),
        torch.full((29,), 0.5),
        torch.full((3,), 0.2),
        torch.full((3,), 0.05),
        torch.zeros(29),
    )
)
# normalization of the obs before the policy (qd and angular velocity are large)
OBS_SCALE = torch.cat((torch.ones(29), torch.full((29,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(29)))
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor, num_passive: int = 0):
    nj = NUM_J + int(num_passive)
    return (
        x[..., 0:3],
        quat_to_mat(x[..., 3:7]),
        x[..., 7:10],
        x[..., 10:13],
        x[..., 13 : 13 + nj],
        x[..., 13 + nj : 13 + 2 * nj],
    )


def invariant_features(S, heading_mode: str = "pelvis_x") -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R, mode=heading_mode)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ),
        -1,
    )


INV_DIM = 1 + 6 + 3 + 3 + 29 + 29


class MDP:
    def __init__(
        self,
        kin: G1Kinematics,
        motion: MotionLib,
        default_q: torch.Tensor,
        cfg: RewardCfg = RewardCfg(),
        heading_mode: str | None = None,
        heading_invariant_reward: bool | None = None,
    ):
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.heading_mode = motion.heading_mode if heading_mode is None else heading_mode
        if self.heading_mode not in ("pelvis_x", "pelvis_y"):
            raise ValueError(f"Unsupported heading_mode: {self.heading_mode!r}")
        self.heading_invariant_reward = (
            bool(motion.decoupled_goal) if heading_invariant_reward is None else bool(heading_invariant_reward)
        )
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        self.obs_noise = OBS_NOISE.to(dev)
        self.obs_scale = OBS_SCALE.to(dev)

    def _yaw_delta(self, R: torch.Tensor, rR: torch.Tensor) -> torch.Tensor:
        """Pure-yaw rotation aligning reference heading frame to robot heading frame."""
        if self.heading_invariant_reward or self.heading_mode != "pelvis_x":
            return yaw_mat(R, mode=self.heading_mode) @ yaw_mat(rR, mode=self.heading_mode).transpose(-1, -2)
        return yaw_mat(R @ rR.transpose(-1, -2), mode="pelvis_x")

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi) -> torch.Tensor:
        """Noise-free unprivileged proprioceptive observation (active 29 joints only)."""
        p, R, v, w, q, qd = S
        q_act, qd_act = q[..., :NUM_J], qd[..., :NUM_J]
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1:30]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        return torch.cat((q_act - self.default_q - dq0, qd_act, (Rt @ w.unsqueeze(-1)).squeeze(-1), g_b, a_prev), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        q_act, qd_act = q[..., :NUM_J], qd[..., :NUM_J]
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q_act, qd_act)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = self._yaw_delta(R, rR)
        dR_b = dR.unsqueeze(-3)
        if self.heading_invariant_reward:
            dz = torch.cat((torch.zeros_like(p[..., :2]), rp[..., 2:3] - p[..., 2:3]), -1)
            rel_ref_bp = (dR_b @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
            e_pos = ((dz.unsqueeze(-2) + rel_ref_bp - (bp - p.unsqueeze(-2))) ** 2).sum(-1).mean(-1)
            ref_bR = dR_b @ m.body_R[f]
            e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
            ref_bv = (dR_b @ m.body_v[f].unsqueeze(-1)).squeeze(-1)
            ref_bw = (dR_b @ m.body_w[f].unsqueeze(-1)).squeeze(-1)
            e_lv = ((ref_bv - bv) ** 2).sum(-1).mean(-1)
            e_av = ((ref_bw - bw) ** 2).sum(-1).mean(-1)
            e_rp = (rp[..., 2] - p[..., 2]) ** 2
            e_ro = rot_angle_sq(dR @ rR, R)
        else:
            anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
            ref_bp = anchor.unsqueeze(-2) + ((dR_b @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
            ref_bR = dR_b @ m.body_R[f]
            e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
            e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
            e_lv = ((m.body_v[f] - bv) ** 2).sum(-1).mean(-1)
            e_av = ((m.body_w[f] - bw) ** 2).sum(-1).mean(-1)
            e_rp = ((rp - p) ** 2).sum(-1)
            e_ro = rot_angle_sq(rR, R)
        r_track = (
            torch.exp(-e_pos / c.body_pos_std**2)
            + torch.exp(-e_ori / c.body_ori_std**2)
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q_act - self.soft_hi) + torch.relu(self.soft_lo - q_act)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
        return r

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        return 1 - alive

    def critic_features(self, S, f, xi_n, wm_goal) -> torch.Tensor:
        """Critic input: invariant state (including passive flex joints), tracking errors, sim context, and privileged goal."""
        m = self.motion
        p, R, v, w, q, qd = S
        q_act, qd_act = q[..., :NUM_J], qd[..., :NUM_J]
        Ht = yaw_mat(R, mode=self.heading_mode).transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q_act, qd_act)[0]
        dR = self._yaw_delta(R, rR)
        if self.heading_invariant_reward:
            dz = torch.cat((torch.zeros_like(p[..., :2]), rp[..., 2:3] - p[..., 2:3]), -1)
            rel_ref_bp = (dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
            e_body = (Ht.unsqueeze(-3) @ (dz.unsqueeze(-2) + rel_ref_bp - (bp - p.unsqueeze(-2))).unsqueeze(-1)).squeeze(-1).flatten(-2)
            e_root = dz
        else:
            anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
            ref_bp = anchor.unsqueeze(-2) + ((dR.unsqueeze(-3) @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1))
            e_body = (Ht.unsqueeze(-3) @ (ref_bp - bp).unsqueeze(-1)).squeeze(-1).flatten(-2)
            e_root = (Ht @ (rp - p).unsqueeze(-1)).squeeze(-1)
        return torch.cat((invariant_features(S, heading_mode=self.heading_mode), m.q[f] - q_act, e_body, e_root, xi_n, wm_goal), -1)


CRITIC_EXTRA = 29 + 14 * 3 + 3 + XI_DIM  # plus INV_DIM and WM_GOAL_DIM (legacy g1/h180)


def critic_in_dim(num_passive: int = 0, xi_dim: int = XI_DIM, wm_goal_dim: int = WM_GOAL_DIM) -> int:
    return inv_dim_for(num_passive) + 29 + 14 * 3 + 3 + int(xi_dim) + int(wm_goal_dim)


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    base = torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1:30] / 0.01, xi[..., 30:33] / 0.05), -1)
    if xi.shape[-1] == 33:
        return base
    if xi.shape[-1] == 33 + HEAD_SHELL_DR_DIM:
        return torch.cat((base, normalize_head_shell_xi(xi[..., 33 : 33 + HEAD_SHELL_DR_DIM])), -1)
    raise ValueError(f"Unsupported xi dim: {xi.shape[-1]}")
