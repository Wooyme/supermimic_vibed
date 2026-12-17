"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: pelvis position, rotation matrix, world linear/angular
velocity of the pelvis link frame, joint positions and velocities.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .dimensions import STATE_DIM, XI_DIM, inv_dim_for
from .head_shell import HEAD_SHELL_DR_DIM, normalize_head_shell_xi
from .kinematics import G1Kinematics
from .motion import CONTROL_DT, WM_GOAL_DIM, MotionLib
from .robot import G1_JOINT_NAMES, TRACKED_BODIES, robot_action_scale, robot_pd_params
from .rotations import mat_to_6d, quat_to_mat, mat_to_quat, rot_angle_sq, yaw_mat

FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")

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
AMP_NUM_KEY_BODIES = 13  # all TRACKED_BODIES excluding index 0 (pelvis, which is zero relative to root)
AMP_FRAME_DIM = 1 + 6 + 3 + 3 + NUM_J + NUM_J + AMP_NUM_KEY_BODIES * 3  # 110
AMP_TRANS_DIM = 2 * AMP_FRAME_DIM  # 220


def amp_frame_features(S, bp: torch.Tensor, heading_mode: str = "pelvis_y") -> torch.Tensor:
    """Heading- and XY-invariant differentiable single-frame AMP features (active 29 DoF + 13 key bodies).

    Uses only active joints ``q[..., :29], qd[..., :29]`` so simulated/imagined states (including
    robots with passive joints such as ``g1_head_flex``) live in the exact same feature space as
    ``MotionLib`` expert frames.
    """
    p, R, v, w, q, qd = S
    q_act, qd_act = q[..., :NUM_J], qd[..., :NUM_J]
    H = yaw_mat(R, mode=heading_mode)
    Ht = H.transpose(-1, -2)
    Rt = R.transpose(-1, -2)
    rel_bp = (Ht.unsqueeze(-3) @ (bp[..., 1:, :] - p.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1).flatten(-2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(Ht @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q_act,
            qd_act,
            rel_bp,
        ),
        -1,
    )


def amp_transition_features(
    S0,
    bp0: torch.Tensor,
    S1,
    bp1: torch.Tensor,
    heading_mode: str = "pelvis_y",
) -> torch.Tensor:
    """Differentiable AMP transition features ``[phi(S_t), phi(S_{t+1})]`` of shape ``(..., 220)``."""
    return torch.cat(
        (
            amp_frame_features(S0, bp0, heading_mode=heading_mode),
            amp_frame_features(S1, bp1, heading_mode=heading_mode),
        ),
        -1,
    )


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
        robot_name = getattr(kin, "robot_name", "g1")
        kp_l, kd_l, eff_l = robot_pd_params(robot_name)
        self.kp = torch.tensor(kp_l, dtype=default_q.dtype, device=dev)
        self.kd = torch.tensor(kd_l, dtype=default_q.dtype, device=dev)
        self.effort_limit = torch.tensor(eff_l, dtype=default_q.dtype, device=dev)
        self.action_scale = torch.tensor(
            [robot_action_scale(n, robot_name) for n in G1_JOINT_NAMES],
            dtype=default_q.dtype,
            device=dev,
        )
        self.foot_body_mask = torch.tensor(
            [n in FOOT_BODY_NAMES for n in TRACKED_BODIES],
            dtype=torch.bool,
            device=dev,
        )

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
    def reward(self, S, f, a, a_prev, terms: bool = False, fk=None):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        Args:
            fk: optional precomputed ``(bp, bR, bv, bw)`` tuple from ``self.kin.forward`` to avoid
                duplicate FK passes when AMP transition features share the same states.
        """
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        q_act, qd_act = q[..., :NUM_J], qd[..., :NUM_J]
        if fk is None:
            bp, bR, bv, bw = self.kin.forward(p, R, v, w, q_act, qd_act)
        else:
            bp, bR, bv, bw = fk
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

    def mix_reg_penalty(
        self,
        S,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        action_rate_scale: float = 1.0,
    ) -> torch.Tensor:
        """Reference-free action-rate and soft-joint-limit penalty (already multiplied by dt)."""
        c = self.cfg
        q_act = S[4][..., :NUM_J]
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q_act - self.soft_hi) + torch.relu(self.soft_lo - q_act)).sum(-1)
        return (c.w_action_rate * float(action_rate_scale) * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT

    def mix_impact_grf_penalty(
        self,
        S_prev,
        bp_prev: torch.Tensor,
        bv_prev: torch.Tensor,
        S_curr,
        bp_curr: torch.Tensor,
        bv_curr: torch.Tensor,
        a: torch.Tensor,
        xi: torch.Tensor,
        *,
        w_impact: float = 0.0,
        w_grf: float = 0.0,
        w_effort: float = 0.0,
        non_foot_scale: float = 2.0,
        cap: float = 1.5,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Differentiable ground-impact, net-GRF, and PD-effort penalty for mixup rollouts (multiplied by dt).

        All deadzones are empirically calibrated against LAFAN1 walking & human ``fallAndGetUp`` rising
        trajectories so gentle hand/knee planting and normal locomotion stay near-zero while impulsive
        floor-slamming and ballistic get-up launches receive smooth, bounded negative gradients:
          - Near-ground proximity gate: ``sigmoid((0.14 - min(z_t, z_{t+1})) / 0.025)`` covering ankles
            (0.03-0.13 m), knees (0.05-0.08 m), and wrists/hands (0.03-0.12 m) during ground contact.
          - Pre-impact downward speed deadzone ``0.45 m/s`` (gentle planting free; >1.5 m/s slam penalized).
          - Contact vertical rebound acc deadzone ``25.0 m/s^2`` (human getup <= ~30-50; slamming hits 95-158).
          - Net vertical GRF / root acc deadzone ``a_z > 6.0 m/s^2`` (~1.61x BW), ``||a_root|| > 8.0 m/s^2``,
            and vertical root speed ``|v_z| > 0.85 m/s`` (prevents ballistic overshoot).
          - Analytical PD torque ratio ``|tau_cmd| / tau_lim > 0.50`` (protects 5 Nm wrists / 25 Nm elbows)
            and joint acceleration ``|qdd| > 100 rad/s^2``.
        Smooth ``cap * tanh(raw / cap)`` saturation keeps episode returns strictly positive so the policy
        cannot exploit early termination to escape penalties.
        """
        v0, q0, qd0 = S_prev[2], S_prev[4][..., :NUM_J], S_prev[5][..., :NUM_J]
        v1, qd1 = S_curr[2], S_curr[5][..., :NUM_J]
        zero = v1[..., 0] * 0.0

        # 1. Per-body ground-impact penalty (pre-contact downward slam velocity + contact rebound impulse)
        if w_impact > 0.0:
            z_min = torch.minimum(bp_prev[..., 2], bp_curr[..., 2])
            w_near = torch.sigmoid((0.14 - z_min) / 0.025)
            vz_down = F.softplus((-bv_prev[..., 2] - 0.45) / 0.15) * 0.15
            abz = (bv_curr[..., 2] - bv_prev[..., 2]) / CONTROL_DT
            a_imp = F.softplus((abz - 25.0) / 5.0) * 5.0
            body_w = torch.where(
                self.foot_body_mask,
                torch.ones(len(TRACKED_BODIES), dtype=v1.dtype, device=v1.device),
                torch.full((len(TRACKED_BODIES),), float(non_foot_scale), dtype=v1.dtype, device=v1.device),
            )
            pen_slam_v = (w_near * body_w * (vz_down ** 2)).sum(-1)
            pen_slam_a = (w_near * body_w * ((a_imp / 30.0) ** 2)).sum(-1)
            pen_impact = pen_slam_v + pen_slam_a
        else:
            pen_slam_v = zero
            pen_slam_a = zero
            pen_impact = zero

        # 2. Net GRF (Newton's 2nd law root acceleration) + ballistic vertical speed limiter
        if w_grf > 0.0:
            a_root = (v1 - v0) / CONTROL_DT
            az_exc = F.softplus((a_root[..., 2] - 6.0) / 1.5) * 1.5
            anorm = torch.sqrt((a_root * a_root).sum(-1) + 1e-6)
            anorm_exc = F.softplus((anorm - 8.0) / 2.0) * 2.0
            vz_exc = F.softplus((v1[..., 2].abs() - 0.85) / 0.15) * 0.15
            pen_grf = (az_exc / 6.0) ** 2 + 0.5 * (anorm_exc / 8.0) ** 2 + (vz_exc / 0.5) ** 2
        else:
            pen_grf = zero

        # 3. Analytical PD torque saturation + joint acceleration smoothness
        if w_effort > 0.0:
            q_tgt = self.default_q + xi[..., 1:30] + self.action_scale * a
            tau_cmd = self.kp * (q_tgt - q0) - self.kd * qd0
            # Keep soft upper bound at 2x limit so gradient does not vanish at actuator clip saturation.
            tau_ratio = (tau_cmd.abs() / self.effort_limit).clamp(max=2.0)
            tau_exc = F.softplus((tau_ratio - 0.50) / 0.10) * 0.10
            qdd = (qd1 - qd0) / CONTROL_DT
            qdd_exc = F.softplus((qdd.abs() - 100.0) / 20.0) * 20.0
            pen_effort = (tau_exc ** 2).sum(-1) + ((qdd_exc / 100.0) ** 2).mean(-1)
        else:
            pen_effort = zero

        raw = float(w_impact) * pen_impact + float(w_grf) * pen_grf + float(w_effort) * pen_effort
        capped = float(cap) * torch.tanh(raw / float(cap)) if cap > 0.0 else raw
        return -capped * CONTROL_DT, {
            "raw": raw.detach(),
            "capped": capped.detach(),
            "slam_v": pen_slam_v.detach(),
            "slam_a": pen_slam_a.detach(),
            "grf": pen_grf.detach(),
            "effort": pen_effort.detach(),
        }

    def mix_soft_termination(
        self,
        S,
        z_lo: torch.Tensor | float = 0.10,
        z_hi: torch.Tensor | float = 1.60,
        r22_lo: torch.Tensor | float | None = None,
        tz: float = 0.02,
        tt: float = 0.04,
    ) -> torch.Tensor:
        """Differentiable reference-free safety termination for latent-mixup imagined rollouts.

        Guards against ground collapse (``p_z < z_lo``), sky divergence (``p_z > z_hi``),
        optional tilt envelope violation (``R[..., 2, 2] < r22_lo``), and world-model velocity
        blow-up so BPTT stays within physically valid states.
        """
        p, R, v, w, _, qd = S
        p_z = p[..., 2]
        alive = (1.0 - torch.sigmoid((z_lo - p_z) / tz)) * (1.0 - torch.sigmoid((p_z - z_hi) / tz))
        if r22_lo is not None:
            alive = alive * (1.0 - torch.sigmoid((r22_lo - R[..., 2, 2]) / tt))
        v_norm = torch.sqrt((v * v).sum(-1) + 1e-8)
        w_norm = torch.sqrt((w * w).sum(-1) + 1e-8)
        qd_max = qd[..., :NUM_J].abs().amax(dim=-1)
        alive = alive * (1.0 - torch.sigmoid((v_norm - 12.0) / 1.0))
        alive = alive * (1.0 - torch.sigmoid((w_norm - 25.0) / 2.0))
        alive = alive * (1.0 - torch.sigmoid((qd_max - 40.0) / 4.0))
        return 1.0 - alive

    def mix_hard_termination(self, S, min_height: float = 0.10, max_height: float = 1.60) -> torch.Tensor:
        """Hard physical safety termination for real-simulator mixup environments."""
        p, _, v, w, _, qd = S
        p_z = p[..., 2]
        v_norm = torch.linalg.norm(v, dim=-1)
        w_norm = torch.linalg.norm(w, dim=-1)
        qd_max = qd[..., :NUM_J].abs().amax(dim=-1)
        return (
            (p_z < min_height)
            | (p_z > max_height)
            | (v_norm > 12.0)
            | (w_norm > 25.0)
            | (qd_max > 40.0)
            | (~torch.isfinite(p_z))
        )

    def mix_semantic_reward(
        self,
        S,
        f_a: torch.Tensor,
        f_b: torch.Tensor,
        alpha: torch.Tensor,
        mode: str = "blend",
    ) -> torch.Tensor:
        """Wide-bandwidth heading-invariant semantic guidance for SLERP mixup rollouts (multiplied by dt).

        Modes:
            - ``"none"``: zero reward (pure AMP + safety).
            - ``"blend"``: tracks linearly-weighted reference features (with normalized gravity vector).
            - ``"soft_either"``: smooth soft-max proximity to either ``f_a`` or ``f_b`` weighted by ``alpha``.
        """
        if mode == "none":
            return torch.zeros(f_a.shape, device=S[0].device, dtype=S[0].dtype)
        if mode not in ("blend", "soft_either"):
            raise ValueError(f"Unsupported mix_semantic_mode: {mode!r}")
        m = self.motion
        p, R, v, w, q, _ = S
        q_act = q[..., :NUM_J]
        pz = p[..., 2]
        Rt = R.transpose(-1, -2)
        v_loc = (Rt @ v.unsqueeze(-1)).squeeze(-1)
        w_loc = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        g_b = -R[..., 2, :]

        q_a, q_b = m.q[f_a], m.q[f_b]
        pz_a, pz_b = m.root_p[f_a][..., 2], m.root_p[f_b][..., 2]
        v_a, v_b = m.root_v_local[f_a], m.root_v_local[f_b]
        w_a, w_b = m.root_w_local[f_a], m.root_w_local[f_b]
        gb_a, gb_b = -m.root_R[f_a][..., 2, :], -m.root_R[f_b][..., 2, :]

        def _kernel(q_t, pz_t, v_t, w_t, gb_t):
            eq = ((q_act - q_t) ** 2).mean(-1)
            ez = (pz - pz_t) ** 2
            ev = ((v_loc - v_t) ** 2).sum(-1)
            ew = ((w_loc - w_t) ** 2).sum(-1)
            eg = ((g_b - gb_t) ** 2).sum(-1)
            return (
                0.35 * torch.exp(-eq / (0.6**2))
                + 0.20 * torch.exp(-ez / (0.25**2))
                + 0.20 * torch.exp(-eg / (0.4**2))
                + 0.15 * torch.exp(-ev / (1.5**2))
                + 0.10 * torch.exp(-ew / (3.0**2))
            )

        a = alpha.to(device=pz.device, dtype=pz.dtype)
        a1 = a.unsqueeze(-1)
        if mode == "blend":
            q_t = (1.0 - a1) * q_a + a1 * q_b
            pz_t = (1.0 - a) * pz_a + a * pz_b
            v_t = (1.0 - a1) * v_a + a1 * v_b
            w_t = (1.0 - a1) * w_a + a1 * w_b
            gb_t = F.normalize((1.0 - a1) * gb_a + a1 * gb_b, dim=-1, eps=1e-6)
            return _kernel(q_t, pz_t, v_t, w_t, gb_t) * CONTROL_DT

        # mode == "soft_either": smooth log-sum-exp proximity weighted by (1 - alpha, alpha)
        r_a = _kernel(q_a, pz_a, v_a, w_a, gb_a)
        r_b = _kernel(q_b, pz_b, v_b, w_b, gb_b)
        tau = 0.2
        wa = (1.0 - a).clamp(min=1e-4)
        wb = a.clamp(min=1e-4)
        lse = tau * torch.logaddexp(r_a / tau + torch.log(wa), r_b / tau + torch.log(wb))
        return lse * CONTROL_DT

    def mix_transition_reward(self, S, f_b: torch.Tensor) -> torch.Tensor:
        """Wide-capture goal-reaching reward directly toward target frame ``f_b`` (multiplied by dt).

        Combines sharp Gaussian capture kernels with smooth-L1 linear potential terms on pelvis
        height, gravity alignment, and joint posture so BPTT retains strong non-vanishing upward
        gradients across large posture/contact-mode gaps (e.g. kneeling ``p_z ~ 0.38 m`` ->
        walking ``p_z ~ 0.75 m``). Root velocity tracking is softly gated by height proximity so
        the policy cannot farm walking-velocity reward by shuffling on its knees.
        """
        m = self.motion
        p, R, v, w, q, _ = S
        q_act = q[..., :NUM_J]
        pz = p[..., 2]
        Rt = R.transpose(-1, -2)
        v_loc = (Rt @ v.unsqueeze(-1)).squeeze(-1)
        w_loc = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        g_b = -R[..., 2, :]

        q_b = m.q[f_b]
        pz_b = m.root_p[f_b][..., 2]
        v_b = m.root_v_local[f_b]
        w_b = m.root_w_local[f_b]
        gb_b = -m.root_R[f_b][..., 2, :]

        dz_sq = (pz - pz_b) ** 2
        dz_abs = torch.sqrt(dz_sq + 0.02**2) - 0.02
        r_z = 0.5 * torch.exp(-dz_sq / (0.20**2)) + 0.5 * F.leaky_relu(1.0 - dz_abs / 0.80, negative_slope=0.25)

        eg_sq = ((g_b - gb_b) ** 2).sum(-1)
        eg_abs = torch.sqrt(eg_sq + 0.05**2) - 0.05
        r_g = 0.5 * torch.exp(-eg_sq / (0.40**2)) + 0.5 * F.leaky_relu(1.0 - eg_abs / 1.50, negative_slope=0.25)

        eq_ms = ((q_act - q_b) ** 2).mean(-1)
        eq_rms = torch.sqrt(eq_ms + 0.05**2) - 0.05
        r_q = 0.5 * torch.exp(-eq_ms / (0.60**2)) + 0.5 * F.leaky_relu(1.0 - eq_rms / 1.50, negative_slope=0.25)

        ev = ((v_loc - v_b) ** 2).sum(-1)
        ew = ((w_loc - w_b) ** 2).sum(-1)
        height_gate = torch.exp(-dz_sq / (0.30**2))
        r_vel = height_gate * (0.12 * torch.exp(-ev / (1.5**2)) + 0.08 * torch.exp(-ew / (3.0**2)))

        return (0.35 * r_z + 0.20 * r_g + 0.25 * r_q + r_vel) * CONTROL_DT

    def mix_critic_features(self, S, xi_n: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Reference-free critic input for mixup rollouts: invariant state + sim context + latent z."""
        return torch.cat((invariant_features(S, heading_mode=self.heading_mode), xi_n, z), -1)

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


def mix_critic_in_dim(num_passive: int = 0, xi_dim: int = XI_DIM, z_dim: int = 64) -> int:
    return inv_dim_for(num_passive) + int(xi_dim) + int(z_dim)


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    base = torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1:30] / 0.01, xi[..., 30:33] / 0.05), -1)
    if xi.shape[-1] == 33:
        return base
    if xi.shape[-1] == 33 + HEAD_SHELL_DR_DIM:
        return torch.cat((base, normalize_head_shell_xi(xi[..., 33 : 33 + HEAD_SHELL_DR_DIM])), -1)
    raise ValueError(f"Unsupported xi dim: {xi.shape[-1]}")
