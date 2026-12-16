"""Unit tests for pelvis_y heading, decoupled goals, heading-invariant MDP, spherical Policy, and ZOH."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import unittest

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from supermimic.kinematics import G1Kinematics
from supermimic.mdp import CRITIC_EXTRA, INV_DIM, MAX_STEP_REWARD, MDP, OBS_DIM, invariant_features, normalize_xi
from supermimic.motion import ACTOR_GOAL_DIM, GOAL_FRAMES, GOAL_STRIDE, WM_GOAL_DIM, MotionLib
from supermimic.networks import (
    Policy,
    WorldModel,
    parse_z_hold_choices,
    perturb_sphere_geodesic,
    sample_zoh_refresh_mask,
    spherical_uniformity_loss,
    z_noise_cos_at,
)
from supermimic.robot import default_joint_pos_list
from supermimic.rotations import axis_angle_to_mat, mat_to_6d, rot_angle_sq, so3_exp, yaw_mat


def rot_x(a: torch.Tensor) -> torch.Tensor:
    axis = torch.tensor([1.0, 0.0, 0.0], dtype=a.dtype, device=a.device).expand(a.shape + (3,))
    return axis_angle_to_mat(axis, a)


def rot_y(a: torch.Tensor) -> torch.Tensor:
    axis = torch.tensor([0.0, 1.0, 0.0], dtype=a.dtype, device=a.device).expand(a.shape + (3,))
    return axis_angle_to_mat(axis, a)


def rot_z(a: torch.Tensor) -> torch.Tensor:
    axis = torch.tensor([0.0, 0.0, 1.0], dtype=a.dtype, device=a.device).expand(a.shape + (3,))
    return axis_angle_to_mat(axis, a)


def make_synthetic_motion(
    kin: G1Kinematics,
    heading_mode: str = "pelvis_x",
    decoupled_goal: bool = False,
    include_supine: bool = False,
) -> MotionLib:
    """Build a synthetic 2-clip MotionLib with full 3D root orientation and valid FK."""
    lib = MotionLib.__new__(MotionLib)
    lib.device = "cpu"
    lib.heading_mode = heading_mode
    lib.decoupled_goal = decoupled_goal
    lib.names = ["clip0", "clip1"]
    n0, n1 = 30, 40
    total = n0 + n1
    lib.clip_len = torch.tensor([n0, n1], dtype=torch.long)
    lib.clip_start = torch.tensor([0, n0], dtype=torch.long)
    lib.clip_end = torch.tensor([n0 - 1, total - 1], dtype=torch.long)
    lib.num_frames = total
    lib.clip_id = torch.tensor([0] * n0 + [1] * n1, dtype=torch.long)

    t = torch.arange(total, dtype=torch.float32)
    psi = t * 0.09 - 1.2
    if include_supine:
        # Include near-90 deg pitch (supine/prone) and moderate roll
        pitch = torch.where(t < n0, torch.full_like(t, math.pi / 2), torch.sin(t * 0.15) * 1.45)
        roll = torch.cos(t * 0.11) * 0.25
    else:
        pitch = torch.sin(t * 0.13) * 0.4
        roll = torch.cos(t * 0.17) * 0.3
    lib.root_R = rot_z(psi) @ rot_y(pitch) @ rot_x(roll)
    lib.root_p = torch.stack((t * 0.03 - 0.5, torch.sin(t * 0.1) * 0.4, 0.72 + 0.05 * torch.cos(t * 0.2)), -1)
    lib.root_v = torch.stack((0.5 * torch.cos(t * 0.1), 0.3 * torch.sin(t * 0.1), -0.1 * torch.sin(t * 0.2)), -1)
    lib.root_w = torch.stack((0.2 * torch.sin(t * 0.07), -0.3 * torch.cos(t * 0.09), 0.4 * torch.cos(t * 0.05)), -1)
    Rt = lib.root_R.transpose(-1, -2)
    lib.root_v_local = (Rt @ lib.root_v.unsqueeze(-1)).squeeze(-1)
    lib.root_w_local = (Rt @ lib.root_w.unsqueeze(-1)).squeeze(-1)
    lib.root_gz = lib.root_R[:, 2, 2]

    default_q = torch.tensor(default_joint_pos_list("g1"), dtype=torch.float32)
    phase = t[:, None] * 0.05 + torch.arange(29, dtype=torch.float32)[None, :] * 0.2
    lib.q = torch.clamp(default_q[None, :] + 0.15 * torch.sin(phase), kin.q_lo + 0.1, kin.q_hi - 0.1)
    lib.qd = 0.5 * torch.cos(phase)
    with torch.no_grad():
        lib.body_p, lib.body_R, lib.body_v, lib.body_w = kin.forward(
            lib.root_p, lib.root_R, lib.root_v, lib.root_w, lib.q, lib.qd
        )
    return lib


def rigid_horiz_yaw_transform(S, dx: float, dy: float, dyaw: float):
    """Apply horizontal translation (dx, dy) and global yaw rotation dyaw to state S."""
    p, R, v, w, q, qd = S
    Rz = rot_z(torch.tensor(dyaw, dtype=p.dtype, device=p.device))
    shift = torch.tensor([dx, dy, 0.0], dtype=p.dtype, device=p.device)
    p2 = p + shift
    R2 = Rz @ R
    v2 = (Rz @ v.unsqueeze(-1)).squeeze(-1)
    w2 = (Rz @ w.unsqueeze(-1)).squeeze(-1)
    return (p2, R2, v2, w2, q, qd)


class TestLazyRobotImport(unittest.TestCase):
    def test_pure_pytorch_imports_do_not_load_isaaclab(self):
        code = (
            "import sys; "
            f"sys.path.insert(0, {REPO!r}); "
            "import supermimic.rotations, supermimic.kinematics, supermimic.motion, supermimic.mdp, supermimic.networks; "
            "assert 'isaaclab' not in sys.modules, [k for k in sys.modules if 'isaaclab' in k]"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


class TestYawMatPelvisY(unittest.TestCase):
    def test_upright_matches_pelvis_x(self):
        psi = torch.linspace(-math.pi, math.pi, 65)
        R = rot_z(psi)
        Hx = yaw_mat(R, mode="pelvis_x")
        Hy = yaw_mat(R, mode="pelvis_y")
        torch.testing.assert_close(Hy, Hx, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(Hy, R, atol=1e-5, rtol=1e-5)

    def test_supine_prone_gimbal_lock_immunity(self):
        psi = torch.linspace(-math.pi + 0.1, math.pi - 0.1, 32)
        for pitch_val in (math.pi / 2, -math.pi / 2):
            pitch = torch.full_like(psi, pitch_val)
            R = rot_z(psi) @ rot_y(pitch)
            R_req = R.detach().clone().requires_grad_(True)
            Hy = yaw_mat(R_req, mode="pelvis_y")
            torch.testing.assert_close(Hy, rot_z(psi), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(Hy @ Hy.transpose(-1, -2), torch.eye(3).expand_as(Hy), atol=1e-5, rtol=0)
            Hy.sum().backward()
            self.assertTrue(torch.isfinite(R_req.grad).all())

    def test_sideways_roll_fallback_and_finite_grad(self):
        psi = torch.linspace(-2.5, 2.5, 16)
        for roll_val in (math.pi / 2, -math.pi / 2):
            R = rot_z(psi) @ rot_x(torch.full_like(psi, roll_val))
            # Lateral +Y is purely vertical here: yx = yy = 0 -> must fall back to pelvis_x without NaN grad
            R_req = R.detach().clone().requires_grad_(True)
            Hy = yaw_mat(R_req, mode="pelvis_y")
            torch.testing.assert_close(Hy, rot_z(psi), atol=1e-5, rtol=1e-5)
            Hy.sum().backward()
            self.assertTrue(torch.isfinite(R_req.grad).all())

    def test_upside_down_roll_pi_is_orthogonal_and_equivariant(self):
        psi = torch.linspace(-2.5, 2.5, 16)
        R = rot_z(psi) @ rot_x(torch.full_like(psi, math.pi))
        Hy = yaw_mat(R, mode="pelvis_y")
        torch.testing.assert_close(Hy @ Hy.transpose(-1, -2), torch.eye(3).expand_as(Hy), atol=1e-5, rtol=0)
        phi = torch.tensor(0.73)
        Hy_shifted = yaw_mat(rot_z(phi) @ R, mode="pelvis_y")
        torch.testing.assert_close(Hy_shifted, rot_z(phi) @ Hy, atol=1e-5, rtol=1e-5)

    def test_global_yaw_left_equivariance_random_3d(self):
        g = torch.Generator().manual_seed(42)
        R = so3_exp(torch.randn(64, 3, generator=g) * 1.5)
        phi = torch.rand(64, generator=g) * 2 * math.pi - math.pi
        Rz = rot_z(phi)
        for mode in ("pelvis_x", "pelvis_y"):
            H = yaw_mat(R, mode=mode)
            H_shift = yaw_mat(Rz @ R, mode=mode)
            torch.testing.assert_close(H_shift, Rz @ H, atol=1e-5, rtol=1e-5)

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            yaw_mat(torch.eye(3), mode="pelvis_z")


class TestDecoupledGoal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = G1Kinematics("cpu", robot="g1")

    def test_decoupled_actor_goal_independent_of_robot_pose(self):
        for heading_mode in ("pelvis_x", "pelvis_y"):
            lib = make_synthetic_motion(self.kin, heading_mode=heading_mode, decoupled_goal=True, include_supine=(heading_mode == "pelvis_y"))
            frames = torch.tensor([0, 12, 27, 30, 55, 68])
            g = torch.Generator().manual_seed(7)
            p1 = torch.randn(len(frames), 3, generator=g) * 5.0
            R1 = so3_exp(torch.randn(len(frames), 3, generator=g) * 1.2)
            p2 = torch.randn(len(frames), 3, generator=g) * 20.0
            R2 = so3_exp(torch.randn(len(frames), 3, generator=g) * 1.2)

            p1_req = p1.clone().requires_grad_(True)
            R1_req = R1.clone().requires_grad_(True)
            a1, wm1 = lib.goal(frames, p1_req, R1_req)
            a2, _ = lib.goal(frames, p2, R2)
            a_ref = lib.ref_goal(frames)

            self.assertEqual(a1.shape, (len(frames), ACTOR_GOAL_DIM))
            self.assertEqual(wm1.shape, (len(frames), WM_GOAL_DIM))
            torch.testing.assert_close(a1, a2, rtol=0, atol=0)
            torch.testing.assert_close(a1, a_ref, rtol=0, atol=0)
            # Zero gradient of actor_goal w.r.t. robot (p, R)
            self.assertFalse(a1.requires_grad)

            # Check explicit algebraic formula for decoupled wm_goal rel_pos
            fut, _ = lib.goal_frames(frames)
            rp = lib.root_p[frames]
            dR = yaw_mat(R1, mode=heading_mode) @ yaw_mat(lib.root_R[frames], mode=heading_mode).transpose(-1, -2)
            anchor = torch.cat((p1[:, :2], rp[:, 2:3]), -1)
            ref_p_anchored = anchor[:, None, :] + (dR[:, None] @ (lib.root_p[fut] - rp[:, None, :]).unsqueeze(-1)).squeeze(-1)
            exp_rel_pos = (R1.transpose(-1, -2)[:, None] @ (ref_p_anchored - p1[:, None, :]).unsqueeze(-1)).squeeze(-1)
            torch.testing.assert_close(wm1[:, ACTOR_GOAL_DIM:], exp_rel_pos.flatten(-2), atol=1e-5, rtol=1e-5)

    def test_decoupled_wm_goal_invariant_to_xy_and_yaw(self):
        for heading_mode in ("pelvis_x", "pelvis_y"):
            lib = make_synthetic_motion(self.kin, heading_mode=heading_mode, decoupled_goal=True, include_supine=(heading_mode == "pelvis_y"))
            frames = torch.tensor([2, 14, 29, 35, 65])
            g = torch.Generator().manual_seed(11)
            p = torch.randn(len(frames), 3, generator=g)
            R = so3_exp(torch.randn(len(frames), 3, generator=g) * 0.9)
            a0, wm0 = lib.goal(frames, p, R)

            for dx, dy, dyaw in ((15.0, -42.0, 1.85), (-200.0, 350.0, -2.7)):
                Rz = rot_z(torch.tensor(dyaw))
                p_s = p + torch.tensor([dx, dy, 0.0])
                R_s = Rz @ R
                a1, wm1 = lib.goal(frames, p_s, R_s)
                torch.testing.assert_close(a1, a0, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(wm1, wm0, atol=1e-5, rtol=1e-5)

    def test_legacy_ref_goal_matches_goal_at_reference_pose(self):
        lib = make_synthetic_motion(self.kin, heading_mode="pelvis_x", decoupled_goal=False)
        frames = torch.tensor([0, 10, 28, 45, 69])
        a_ref = lib.ref_goal(frames)
        a_goal, _ = lib.goal(frames, lib.root_p[frames], lib.root_R[frames])
        torch.testing.assert_close(a_ref, a_goal, atol=1e-6, rtol=1e-6)


class TestHeadingInvariantMDP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = G1Kinematics("cpu", robot="g1")
        cls.default_q = torch.tensor(default_joint_pos_list("g1"), dtype=torch.float32)

    def test_exact_xy_yaw_invariance_reward_and_critic_including_non_upright(self):
        for heading_mode in ("pelvis_x", "pelvis_y"):
            lib = make_synthetic_motion(self.kin, heading_mode=heading_mode, decoupled_goal=True, include_supine=(heading_mode == "pelvis_y"))
            mdp = MDP(self.kin, lib, self.default_q, heading_mode=heading_mode, heading_invariant_reward=True)
            wm = WorldModel(hidden=(16,), heading_mode=heading_mode)
            frames = torch.tensor([1, 10, 22, 33, 50, 62])
            B = len(frames)
            g = torch.Generator().manual_seed(19)
            # Non-upright perturbed robot state
            rp, rR, rv, rw, rq, rqd = lib.ref_state(frames)
            S = (
                rp + torch.randn(B, 3, generator=g) * 0.15,
                so3_exp(torch.randn(B, 3, generator=g) * 0.35) @ rR,
                rv + torch.randn(B, 3, generator=g) * 0.3,
                rw + torch.randn(B, 3, generator=g) * 0.3,
                torch.clamp(rq + torch.randn(B, 29, generator=g) * 0.1, self.kin.q_lo, self.kin.q_hi),
                rqd + torch.randn(B, 29, generator=g) * 0.2,
            )
            a = torch.randn(B, 29, generator=g) * 0.2
            a_prev = torch.randn(B, 29, generator=g) * 0.2
            xi = torch.randn(B, 33, generator=g) * 0.01
            xi_n = normalize_xi(xi)

            _, wm_g0 = lib.goal(frames, S[0], S[1])
            r0, terms0 = mdp.reward(S, frames, a, a_prev, terms=True)
            term0 = mdp.termination(S, frames)
            sterm0 = mdp.soft_termination(S, frames)
            cf0 = mdp.critic_features(S, frames, xi_n, wm_g0)
            obs0 = mdp.obs(S, a_prev, xi)
            inv0 = invariant_features(S, heading_mode=heading_mode)
            wmin0 = wm.inputs(S, a, xi_n)

            # Check e_root xy channels in critic_features are identically 0
            e_root_offset = INV_DIM + 29 + 14 * 3
            torch.testing.assert_close(cf0[:, e_root_offset : e_root_offset + 2], torch.zeros(B, 2), atol=0, rtol=0)
            torch.testing.assert_close(cf0[:, e_root_offset + 2], rp[:, 2] - S[0][:, 2], atol=1e-6, rtol=1e-6)

            for dx, dy, dyaw in ((12.5, -8.3, 1.23), (-50.0, 75.0, -2.65)):
                S2 = rigid_horiz_yaw_transform(S, dx, dy, dyaw)
                _, wm_g1 = lib.goal(frames, S2[0], S2[1])
                r1, terms1 = mdp.reward(S2, frames, a, a_prev, terms=True)
                term1 = mdp.termination(S2, frames)
                sterm1 = mdp.soft_termination(S2, frames)
                cf1 = mdp.critic_features(S2, frames, xi_n, wm_g1)
                obs1 = mdp.obs(S2, a_prev, xi)
                inv1 = invariant_features(S2, heading_mode=heading_mode)
                wmin1 = wm.inputs(S2, a, xi_n)

                torch.testing.assert_close(r1, r0, atol=1e-4, rtol=1e-4)
                for k in terms0:
                    torch.testing.assert_close(terms1[k], terms0[k], atol=1e-4, rtol=1e-4)
                self.assertTrue(torch.equal(term1, term0))
                torch.testing.assert_close(sterm1, sterm0, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(cf1, cf0, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(obs1, obs0, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(inv1, inv0, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(wmin1, wmin0, atol=1e-5, rtol=1e-5)

    def test_no_tilt_leakage_in_yaw_delta(self):
        lib = make_synthetic_motion(self.kin, heading_mode="pelvis_y", decoupled_goal=True, include_supine=True)
        mdp = MDP(self.kin, lib, self.default_q, heading_mode="pelvis_y", heading_invariant_reward=True)
        rR = rot_z(torch.tensor([math.radians(30.0)])) @ rot_y(torch.tensor([math.radians(80.0)]))
        R = rot_z(torch.tensor([math.radians(120.0)])) @ rot_y(torch.tensor([math.radians(60.0)]))
        dR = mdp._yaw_delta(R, rR)
        torch.testing.assert_close(dR, rot_z(torch.tensor([math.radians(90.0)])), atol=1e-5, rtol=1e-5)
        e_ro = rot_angle_sq(dR @ rR, R)
        torch.testing.assert_close(e_ro, torch.tensor([math.radians(20.0) ** 2]), atol=1e-4, rtol=1e-4)

    def test_perfect_tracking_with_arbitrary_xy_yaw_achieves_max_step_reward(self):
        lib = make_synthetic_motion(self.kin, heading_mode="pelvis_y", decoupled_goal=True, include_supine=True)
        mdp = MDP(self.kin, lib, self.default_q, heading_mode="pelvis_y", heading_invariant_reward=True)
        frames = torch.tensor([0, 15, 35, 55])
        S_ref = lib.ref_state(frames)
        S_shifted = rigid_horiz_yaw_transform(S_ref, dx=25.0, dy=-17.0, dyaw=2.1)
        a = torch.zeros(len(frames), 29)
        r = mdp.reward(S_shifted, frames, a, a)
        torch.testing.assert_close(r, torch.full_like(r, MAX_STEP_REWARD), atol=1e-4, rtol=1e-4)

    def test_legacy_mdp_penalizes_world_xy_and_yaw(self):
        lib = make_synthetic_motion(self.kin, heading_mode="pelvis_x", decoupled_goal=False)
        mdp = MDP(self.kin, lib, self.default_q)
        self.assertFalse(mdp.heading_invariant_reward)
        frames = torch.tensor([5, 20])
        S_ref = lib.ref_state(frames)
        S_shifted = rigid_horiz_yaw_transform(S_ref, dx=1.0, dy=0.0, dyaw=1.0)
        a = torch.zeros(2, 29)
        r_ref = mdp.reward(S_ref, frames, a, a)
        r_shift = mdp.reward(S_shifted, frames, a, a)
        self.assertTrue((r_shift < r_ref - 0.01).all())


class TestSphericalPolicyAndGeometry(unittest.TestCase):
    def test_sphere_policy_encode_decode_scale_invariance(self):
        torch.manual_seed(0)
        pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=10, z_dim=64, latent_mode="sphere")
        obs_hist = torch.randn(8, 10, OBS_DIM)
        goal = torch.randn(8, ACTOR_GOAL_DIM)

        u = pi.encode(goal)
        self.assertEqual(u.shape, (8, 64))
        norms = torch.linalg.norm(u, dim=-1)
        torch.testing.assert_close(norms, torch.ones(8), atol=1e-5, rtol=1e-5)

        a0 = pi.decode(obs_hist, u)
        a_scaled_up = pi.decode(obs_hist, u * 8.0)
        a_scaled_down = pi.decode(obs_hist, u * 0.25)
        a_fwd = pi(obs_hist, goal)
        torch.testing.assert_close(a0, a_scaled_up, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(a0, a_scaled_down, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(a0, a_fwd, atol=1e-6, rtol=1e-6)

    def test_tanh_policy_matches_legacy_forward(self):
        torch.manual_seed(1)
        pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=10, z_dim=32, latent_mode="tanh")
        obs_hist = torch.randn(4, 10, OBS_DIM)
        goal = torch.randn(4, ACTOR_GOAL_DIM)
        z = pi.encode(goal)
        self.assertTrue((z.abs() <= 1.0).all())
        expected = pi.dec(torch.cat((torch.tanh(pi.enc(pi.goal_norm(goal))), pi.obs_norm(obs_hist).flatten(-2)), -1))
        torch.testing.assert_close(pi(obs_hist, goal), expected, atol=1e-6, rtol=1e-6)

    def test_perturb_sphere_geodesic_exact_and_uniform_and_grad(self):
        g = torch.Generator().manual_seed(123)
        u = torch.nn.functional.normalize(torch.randn(128, 64, generator=g), dim=-1)
        for d in (0.0, 1e-4, 0.01, 0.05, 0.25, 1.0, 1.99, 2.0):
            u_tilde = perturb_sphere_geodesic(u, d, mode="exact", generator=g)
            torch.testing.assert_close(torch.linalg.norm(u_tilde, dim=-1), torch.ones(128), atol=1e-5, rtol=1e-5)
            cos_dist = 1.0 - (u * u_tilde).sum(-1)
            torch.testing.assert_close(cos_dist, torch.full((128,), d), atol=1e-4, rtol=1e-4)

        # Uniform mode range & mean
        u_big = torch.nn.functional.normalize(torch.randn(4096, 64, generator=g), dim=-1)
        d_max = 0.06
        u_unif = perturb_sphere_geodesic(u_big, d_max, mode="uniform", generator=g)
        cd = 1.0 - (u_big * u_unif).sum(-1)
        self.assertGreaterEqual(cd.min().item(), -1e-5)
        self.assertLessEqual(cd.max().item(), d_max + 1e-5)
        self.assertAlmostEqual(cd.mean().item(), d_max / 2.0, delta=0.003)

        # Differentiable w.r.t. Policy.enc parameters (both d=0 and d>0)
        pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=10, z_dim=32, latent_mode="sphere")
        goal = torch.randn(16, ACTOR_GOAL_DIM)
        obs = torch.randn(16, 10, OBS_DIM)
        for d_val in (0.0, 0.05):
            pi.zero_grad()
            z = perturb_sphere_geodesic(pi.encode(goal), torch.tensor(d_val), mode="uniform")
            a = pi.decode(obs, z)
            a.pow(2).mean().backward()
            enc_grad_norms = [p.grad.norm().item() for p in pi.enc.parameters() if p.grad is not None]
            self.assertEqual(len(enc_grad_norms), len(list(pi.enc.parameters())))
            self.assertTrue(all(math.isfinite(gn) for gn in enc_grad_norms))
            self.assertGreater(sum(enc_grad_norms), 0.0)

    def test_spherical_uniformity_loss(self):
        # Identical vectors -> loss == 0.0 and finite grad (no NaN from 0/0!)
        u_same = torch.ones(16, 32, requires_grad=True)
        loss_same = spherical_uniformity_loss(u_same, t=2.0)
        self.assertAlmostEqual(loss_same.item(), 0.0, places=5)
        loss_same.backward()
        self.assertTrue(torch.isfinite(u_same.grad).all())

        # Spread-out orthonormal vectors have much lower loss than tightly clustered vectors
        u_orth = torch.eye(32)
        loss_orth = spherical_uniformity_loss(u_orth, t=2.0)
        self.assertAlmostEqual(loss_orth.item(), -4.0, places=5)

        g = torch.Generator().manual_seed(5)
        pole = torch.zeros(32)
        pole[0] = 1.0
        u_clust = torch.nn.functional.normalize(pole[None, :] + 0.05 * torch.randn(64, 32, generator=g), dim=-1)
        u_spread = torch.nn.functional.normalize(torch.randn(64, 32, generator=g), dim=-1)
        self.assertLess(spherical_uniformity_loss(u_spread).item(), spherical_uniformity_loss(u_clust).item())

        # Subsampling > max_samples and edge case N < 2
        u_large = torch.randn(1024, 32, requires_grad=True)
        loss_large = spherical_uniformity_loss(u_large, max_samples=128)
        self.assertTrue(torch.isfinite(loss_large).item())
        loss_large.backward()
        self.assertTrue(torch.isfinite(u_large.grad).all())
        self.assertEqual(spherical_uniformity_loss(torch.randn(1, 32)).item(), 0.0)


class TestZOHAndSchedules(unittest.TestCase):
    def test_parse_z_hold_choices(self):
        self.assertEqual(parse_z_hold_choices("1"), (1,))
        self.assertEqual(parse_z_hold_choices("1, 2, 4"), (1, 2, 4))
        for bad in ("", "0", "-1", "1,0"):
            with self.assertRaises(ValueError):
                parse_z_hold_choices(bad)

    def test_sample_zoh_refresh_mask(self):
        g = torch.Generator().manual_seed(99)
        m1 = sample_zoh_refresh_mask(32, 32, (1,), "cpu", generator=g)
        self.assertEqual(m1.shape, (32, 32))
        self.assertTrue(m1.all().item())

        m4 = sample_zoh_refresh_mask(256, 32, (4,), "cpu", generator=g)
        self.assertTrue(m4[0].all().item())
        first_after_zero = set()
        for b in range(256):
            idx = m4[:, b].nonzero(as_tuple=False).squeeze(-1).tolist()
            self.assertEqual(idx[0], 0)
            self.assertIn(idx[1], (1, 2, 3, 4))
            first_after_zero.add(idx[1])
            for a, c in zip(idx[1:-1], idx[2:]):
                self.assertEqual(c - a, 4)
        # All 4 phases present across 256 envs (desynchronized boundaries)
        self.assertEqual(first_after_zero, {1, 2, 3, 4})

        m14 = sample_zoh_refresh_mask(256, 32, (1, 4), "cpu", generator=g)
        self.assertTrue(m14[0].all().item())
        periods = set()
        for b in range(256):
            idx = m14[:, b].nonzero(as_tuple=False).squeeze(-1).tolist()
            diffs = {c - a for a, c in zip(idx[1:-1], idx[2:])}
            self.assertEqual(len(diffs), 1)
            p = next(iter(diffs))
            self.assertIn(p, (1, 4))
            periods.add(p)
        self.assertEqual(periods, {1, 4})

    def test_z_noise_warmup_schedule(self):
        self.assertEqual(z_noise_cos_at(0, 0.05, 500, 2000), 0.0)
        self.assertEqual(z_noise_cos_at(499, 0.05, 500, 2000), 0.0)
        self.assertEqual(z_noise_cos_at(500, 0.05, 500, 2000), 0.0)
        self.assertAlmostEqual(z_noise_cos_at(1500, 0.05, 500, 2000), 0.025)
        self.assertAlmostEqual(z_noise_cos_at(2500, 0.05, 500, 2000), 0.05)
        self.assertAlmostEqual(z_noise_cos_at(10000, 0.05, 500, 2000), 0.05)
        self.assertAlmostEqual(z_noise_cos_at(500, 0.05, 500, 0), 0.05)
        self.assertEqual(z_noise_cos_at(1000, 0.0, 500, 2000), 0.0)

    def test_imag_step_zoh_gradient_flow(self):
        """Verify imagined rollout with ZOH + geodesic noise + uniformity backprops finite grads."""
        torch.manual_seed(0)
        kin = G1Kinematics("cpu", robot="g1")
        default_q = torch.tensor(default_joint_pos_list("g1"), dtype=torch.float32)
        lib = make_synthetic_motion(kin, heading_mode="pelvis_y", decoupled_goal=True, include_supine=True)
        mdp = MDP(kin, lib, default_q, heading_mode="pelvis_y", heading_invariant_reward=True)
        wm = WorldModel(hidden=(32,), heading_mode="pelvis_y")
        pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=4, z_dim=16, latent_mode="sphere")
        for p in wm.parameters():
            p.requires_grad_(False)

        B, HZ = 8, 6
        f = torch.tensor([0, 2, 4, 6, 30, 32, 34, 36])
        S = lib.ref_state(f)
        xi = torch.zeros(B, 33)
        xi[:, 0] = 1.0
        xi_n = normalize_xi(xi)
        a_prev = torch.zeros(B, 29)
        o_hist = mdp.obs(S, a_prev, xi).unsqueeze(1).repeat(1, 4, 1)
        g, _ = lib.goal(f, S[0], S[1])
        g0 = g
        z = torch.zeros(B, 16)
        mask = sample_zoh_refresh_mask(B, HZ, (1, 4), "cpu").unsqueeze(-1)
        noise_t = torch.tensor(0.03)

        rewards = []
        for t in range(HZ):
            z_new = perturb_sphere_geodesic(pi.encode(g), noise_t, mode="uniform")
            z = torch.where(mask[t], z_new, z)
            a = pi.decode(o_hist, z)
            S = wm.step(S, a, xi_n)
            f = f + 1
            o1 = mdp.obs(S, a, xi)
            o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
            rewards.append(mdp.reward(S, f, a, a_prev))
            a_prev = a
            g, _ = lib.goal(f, S[0], S[1])

        loss = -torch.stack(rewards).mean() + 1e-3 * spherical_uniformity_loss(pi.encode(g0))
        loss.backward()
        for name, param in pi.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"Missing grad on {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), msg=f"Non-finite grad on {name}")

    def test_fullgraph_compile_no_graph_breaks(self):
        """Verify _imag_step, mdp.reward, and mdp.critic_features trace with fullgraph=True (zero graph breaks)."""
        torch.manual_seed(0)
        kin = G1Kinematics("cpu", robot="g1")
        default_q = torch.tensor(default_joint_pos_list("g1"), dtype=torch.float32)
        lib = make_synthetic_motion(kin, heading_mode="pelvis_y", decoupled_goal=True, include_supine=True)
        mdp = MDP(kin, lib, default_q, heading_mode="pelvis_y", heading_invariant_reward=True)
        wm = WorldModel(hidden=(32,), heading_mode="pelvis_y")
        pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=4, z_dim=16, latent_mode="sphere")
        for p in wm.parameters():
            p.requires_grad_(False)

        def _imag_step(S, o_hist, f, xi, xi_n, g, z_prev, refresh_t, noise_cos_t):
            z_new = perturb_sphere_geodesic(pi.encode(g), noise_cos_t, mode="uniform")
            z = torch.where(refresh_t, z_new, z_prev)
            a = pi.decode(o_hist, z)
            S1 = wm.step(S, a, xi_n)
            f1 = f + 1
            o1 = mdp.add_noise(mdp.obs(S1, a, xi))
            o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
            g1, gw1 = lib.goal(f1, S1[0], S1[1])
            return S1, a, o_hist, f1, g1, gw1, z

        imag_step = torch.compile(_imag_step, fullgraph=True, backend="aot_eager")
        reward_term = torch.compile(lambda S, f, a, ap: (mdp.reward(S, f, a, ap), mdp.soft_termination(S, f)), fullgraph=True, backend="aot_eager")
        critic_in = torch.compile(lambda S, f, xi_n, gw: mdp.critic_features(S, f, xi_n, gw), fullgraph=True, backend="aot_eager")

        B, HZ = 8, 4
        for nc in (0.0, 0.03):
            pi.zero_grad()
            f = torch.tensor([0, 2, 4, 6, 30, 32, 34, 36])
            S = lib.ref_state(f)
            xi = torch.zeros(B, 33)
            xi[:, 0] = 1.0
            xi_n = normalize_xi(xi)
            a_prev = torch.zeros(B, 29)
            o_hist = mdp.obs(S, a_prev, xi).unsqueeze(1).repeat(1, 4, 1)
            g, gw = lib.goal(f, S[0], S[1])
            z = torch.zeros(B, 16)
            mask = sample_zoh_refresh_mask(B, HZ, (1, 4), "cpu").unsqueeze(-1)
            nc_t = torch.tensor(nc, dtype=torch.float32)
            Ss, As, Aps, Fs = [], [], [], []
            for t in range(HZ):
                Aps.append(a_prev)
                S, a_prev, o_hist, f, g, gw, z = imag_step(S, o_hist, f, xi, xi_n, g, z, mask[t], nc_t)
                Ss.append(S); As.append(a_prev); Fs.append(f)
            flat = lambda xs: torch.stack(xs).flatten(0, 1)
            S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
            r, d = reward_term(S_all, flat(Fs), flat(As), flat(Aps))
            cf = critic_in(S, f, xi_n, gw)
            self.assertEqual(cf.shape, (B, INV_DIM + CRITIC_EXTRA + WM_GOAL_DIM))
            loss = -r.mean() + 0.0 * cf.sum()
            loss.backward()
            self.assertTrue(torch.isfinite(loss).item())
            for name, param in pi.named_parameters():
                self.assertIsNotNone(param.grad, msg=f"Missing grad on {name}")
                self.assertTrue(torch.isfinite(param.grad).all(), msg=f"Non-finite grad on {name}")


class TestLegacyCheckpointCompat(unittest.TestCase):
    def _check_ckpt(self, rel_path: str):
        path = os.path.join(REPO, rel_path)
        if not os.path.exists(path):
            self.skipTest(f"Checkpoint not present: {path}")
        ck = torch.load(path, map_location="cpu")
        a_ = ck["args"]
        Hh = int(a_.get("hist", 10))
        z_dim = int(a_.get("z_dim", 32))
        latent_mode = a_.get("latent_mode", "tanh")
        heading_mode = a_.get("heading_mode", "pelvis_x")

        pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=Hh, z_dim=z_dim, latent_mode=latent_mode)
        pi.load_state_dict(ck["pi"], strict=True)
        pi.eval()

        wm = WorldModel(heading_mode=heading_mode)
        wm.load_state_dict(ck["wm"], strict=True)
        wm.eval()

        with torch.no_grad():
            obs_hist = torch.zeros(2, Hh, OBS_DIM)
            goal = torch.zeros(2, ACTOR_GOAL_DIM)
            a_fwd = pi(obs_hist, goal)
            z = pi.encode(goal)
            a_dec = pi.decode(obs_hist, z)
            self.assertEqual(a_fwd.shape, (2, 29))
            self.assertTrue(torch.isfinite(a_fwd).all())
            torch.testing.assert_close(a_fwd, a_dec, atol=0, rtol=0)

    def test_lafan1_g1_legacy_checkpoint(self):
        self._check_ckpt("checkpoints/lafan1_g1_it10000.pt")

    def test_h180_legacy_checkpoint(self):
        self._check_ckpt("logs/h180_20261111_2h/ckpt_027112.pt")


if __name__ == "__main__":
    unittest.main()
