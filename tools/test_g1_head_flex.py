"""Unit tests for g1_head_flex assets, CapsuleShell DR, 75-D/43-D WorldModel, MDP, and backward compat."""

from __future__ import annotations

import json
import math
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import mujoco
import numpy as np
import torch

from supermimic.buffer import ReplayBuffer
from supermimic.dimensions import BASE_STATE_DIM, BASE_XI_DIM, HEAD_SHELL_DR_DIM, state_dim_for, xi_dim_for
from supermimic.head_shell import (
    CapsuleShell,
    DEFAULT_HEAD_SHELL_RANGE,
    nominal_head_shell_xi,
    normalize_head_shell_xi,
    sample_head_shell_dr,
    validate_shell_ranges,
)
from supermimic.kinematics import G1Kinematics
from supermimic.mdp import MDP, OBS_DIM, critic_in_dim, flatten_state, normalize_xi, unflatten_state
from supermimic.motion import ACTOR_GOAL_DIM, WM_GOAL_DIM, MotionLib
from supermimic.networks import Critic, Policy, WorldModel
from supermimic.robot import (
    G1_JOINT_NAMES,
    default_joint_pos_list,
    g1_head_flex_config,
    mjcf_path,
    passive_joint_names,
    robot_action_scale,
    robot_state_dim,
    robot_xi_dim,
)
from supermimic.rotations import quat_to_mat


class G1HeadFlexUnitTest(unittest.TestCase):
    def test_asset_matches_bfm_zero_manifest(self):
        cfg = g1_head_flex_config()
        m = mujoco.MjModel.from_xml_path(mjcf_path("g1_head_flex"))
        self.assertEqual(m.nq, 38)
        self.assertEqual(m.nv, 37)
        jnames = [m.joint(i).name for i in range(1, m.njnt)]
        self.assertEqual(jnames, list(G1_JOINT_NAMES) + ["head_flex_pitch_joint", "head_flex_roll_joint"])
        self.assertAlmostEqual(float(m.body_mass.sum()), 35.161143, places=4)

        # Verify passive joint spring-damper values, mechanical stops, and natural frequency.
        nom_k = float(cfg["head_flex"]["stiffness"])
        nom_c = float(cfg["head_flex"]["damping"])
        limit_deg = cfg["head_flex"].get("limit_deg")
        self.assertAlmostEqual(nom_k, 80.0, places=5)
        self.assertAlmostEqual(nom_c, 0.9, places=5)
        self.assertAlmostEqual(limit_deg, 30.0, places=5)
        for pname in ("head_flex_pitch_joint", "head_flex_roll_joint"):
            jid = m.joint(pname).id
            dof = int(m.jnt_dofadr[jid])
            self.assertAlmostEqual(float(m.jnt_stiffness[jid]), nom_k, places=5)
            self.assertAlmostEqual(float(m.dof_damping[dof]), nom_c, places=5)
            self.assertEqual(int(m.jnt_limited[jid]), 1)
            limit_rad = math.radians(limit_deg)
            np.testing.assert_allclose(m.jnt_range[jid], [-limit_rad, limit_rad], rtol=1e-6)

        shell = CapsuleShell(**{k: cfg["head_shell"][k] for k in ("height", "radius", "thickness", "mass")})
        i_pivot = shell.inertia[0, 0] + shell.mass * (shell.height / 2.0) ** 2
        fn = math.sqrt(nom_k / i_pivot) / (2 * math.pi)
        zeta = nom_c / (2 * math.sqrt(nom_k * i_pivot))
        self.assertAlmostEqual(fn, cfg["head_flex"]["natural_frequency_hz"], places=5)
        self.assertAlmostEqual(zeta, cfg["head_flex"]["damping_ratio"], places=5)

        bfm_manifest = REPO.parent.parent / "BFM-Zero/humanoidverse/data/robots/g1/head_flex_manifest.json"
        if bfm_manifest.is_file():
            mf = json.loads(bfm_manifest.read_text())
            np.testing.assert_allclose(np.diag(shell.inertia), np.diag(mf["shell_inertia_at_com"]), rtol=1e-6)
            self.assertAlmostEqual(float(m.body_mass.sum()), mf["rigid_body_mass_after"], delta=2e-3)

    def test_kinematics_excludes_passive_bodies_and_matches_mujoco(self):
        kin = G1Kinematics("cpu", robot="g1_head_flex")
        self.assertEqual(kin.num_bodies, 30)
        self.assertNotIn("head_flex_link", kin.body_names)
        self.assertNotIn("head_shell_link", kin.body_names)
        m = mujoco.MjModel.from_xml_path(mjcf_path("g1_head_flex"))
        rng = np.random.default_rng(7)
        for _ in range(20):
            d = mujoco.MjData(m)
            d.qpos[:3] = rng.normal(size=3)
            quat = rng.normal(size=4)
            quat /= np.linalg.norm(quat)
            d.qpos[3:7] = quat
            d.qpos[7:36] = rng.uniform(kin.q_lo.numpy(), kin.q_hi.numpy())
            # Deflect passive flex joints arbitrarily — active tracked bodies must stay unaffected!
            d.qpos[36:38] = rng.uniform(-0.4, 0.4, size=2)
            mujoco.mj_forward(m, d)
            t = lambda x: torch.tensor(x, dtype=torch.float32).unsqueeze(0)
            p, R, _, _ = kin.forward(
                t(d.qpos[:3]),
                quat_to_mat(t(quat)),
                t(np.zeros(3)),
                t(np.zeros(3)),
                t(d.qpos[7:38]),  # pass 31-D q directly; kin.forward should index first 29 cleanly
                t(np.zeros(31)),
            )
            ids = [m.body(kin.body_names[i]).id for i in kin.tracked_idx]
            np.testing.assert_allclose(p[0].numpy(), d.xpos[ids], atol=1e-5)
            np.testing.assert_allclose(R[0].numpy(), d.xmat[ids].reshape(-1, 3, 3), atol=1e-5)

    def test_hard_waist_gains_and_action_scales(self):
        cfg = g1_head_flex_config()
        self.assertEqual(cfg["control"]["stiffness"]["waist_pitch"], 300.0)
        self.assertEqual(cfg["control"]["damping"]["waist_pitch"], 5.0)
        self.assertAlmostEqual(robot_action_scale("waist_pitch_joint", "g1_head_flex"), 0.25 * 50.0 / 300.0, places=6)
        self.assertAlmostEqual(robot_action_scale("left_hip_pitch_joint", "g1_head_flex"), 0.25 * 139.0 / 99.09843, places=5)
        def_q = default_joint_pos_list("g1_head_flex")
        self.assertAlmostEqual(def_q[G1_JOINT_NAMES.index("left_hip_pitch_joint")], -0.1)
        self.assertAlmostEqual(def_q[G1_JOINT_NAMES.index("left_knee_joint")], 0.3)
        self.assertAlmostEqual(def_q[G1_JOINT_NAMES.index("left_ankle_pitch_joint")], -0.2)

    def test_head_shell_dr_sampling_and_normalization(self):
        validate_shell_ranges(DEFAULT_HEAD_SHELL_RANGE)
        masses, coms, inertias_9, k_scale, c_scale, xi_head = sample_head_shell_dr(
            256, DEFAULT_HEAD_SHELL_RANGE, 0.30, [0.0, 0.0, 0.15], device="cpu"
        )
        self.assertEqual(masses.shape, (256, 1))
        self.assertEqual(coms.shape, (256, 1, 3))
        self.assertEqual(inertias_9.shape, (256, 1, 9))
        self.assertEqual(xi_head.shape, (256, HEAD_SHELL_DR_DIM))
        self.assertTrue((masses >= 1.2).all() and (masses <= 2.8).all())
        self.assertTrue((inertias_9[:, 0, 0] > 0).all() and (inertias_9[:, 0, 8] > 0).all())
        self.assertTrue((k_scale >= 0.8).all() and (k_scale <= 1.25).all())
        self.assertTrue((c_scale >= 0.8).all() and (c_scale <= 1.25).all())
        xi_n = normalize_head_shell_xi(xi_head)
        self.assertTrue((xi_n >= -1.001).all() and (xi_n <= 1.001).all())
        nom_n = normalize_head_shell_xi(nominal_head_shell_xi())
        self.assertTrue((nom_n.abs() <= 1.0).all())

    def test_privileged_wm_critic_buffer_and_unprivileged_policy(self):
        self.assertEqual(robot_state_dim("g1"), BASE_STATE_DIM)
        self.assertEqual(robot_xi_dim("g1"), BASE_XI_DIM)
        self.assertEqual(robot_state_dim("g1_head_flex"), 75)
        self.assertEqual(robot_xi_dim("g1_head_flex"), 43)
        self.assertEqual(state_dim_for(2), 75)
        self.assertEqual(xi_dim_for(True), 43)

        num_passive = len(passive_joint_names("g1_head_flex"))
        state_dim = robot_state_dim("g1_head_flex")
        xi_dim = robot_xi_dim("g1_head_flex")

        kin = G1Kinematics("cpu", robot="g1_head_flex")
        csv_file = str(REPO / "data/lafan1_g1/walk1_subject1.csv")
        motion = MotionLib([csv_file], kin, "cpu", heading_mode="pelvis_y", decoupled_goal=True)
        mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list("g1_head_flex")), heading_mode="pelvis_y")

        wm = WorldModel(hidden=(64, 64), heading_mode="pelvis_y", num_passive=num_passive, xi_dim=xi_dim)
        pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=10, z_dim=64, latent_mode="sphere")
        critic = Critic(critic_in_dim(num_passive=num_passive, xi_dim=xi_dim, wm_goal_dim=WM_GOAL_DIM))
        buf = ReplayBuffer(T=16, N=4, device="cpu", state_dim=state_dim, xi_dim=xi_dim)

        B = 4
        f = torch.tensor([10, 20, 30, 40], dtype=torch.long)
        p, R, v, w, q29, qd29 = motion.ref_state(f)
        q31 = torch.cat((q29, 0.05 * torch.randn(B, 2)), -1)
        qd31 = torch.cat((qd29, 0.2 * torch.randn(B, 2)), -1)
        S = (p, R, v, w, q31, qd31)
        s_flat = flatten_state(S)
        self.assertEqual(s_flat.shape, (B, 75))
        S_rt = unflatten_state(s_flat, num_passive=2)
        for a, b in zip(S, S_rt):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

        xi = torch.zeros(B, 43)
        xi[:, 0] = 0.8
        xi[:, 33:43] = nominal_head_shell_xi()
        xi_n = normalize_xi(xi)
        self.assertEqual(xi_n.shape, (B, 43))

        a_prev = torch.zeros(B, 29)
        o = mdp.obs(S, a_prev, xi)
        self.assertEqual(o.shape, (B, OBS_DIM))
        # Policy obs must NOT change when passive flex joints change!
        S_alt = (p, R, v, w, torch.cat((q29, q31[:, 29:] + 0.5), -1), torch.cat((qd29, qd31[:, 29:] - 1.0), -1))
        torch.testing.assert_close(o, mdp.obs(S_alt, a_prev, xi), atol=0.0, rtol=0.0)

        o_hist = o.unsqueeze(1).repeat(1, 10, 1)
        g, gw = motion.goal(f, p, R)
        a = pi(o_hist, g)
        self.assertEqual(a.shape, (B, 29))
        S1 = wm.step(S, a, xi_n)
        self.assertEqual(S1[4].shape, (B, 31))
        self.assertEqual(S1[5].shape, (B, 31))
        err = wm.weighted_sq_error(S1, S)
        self.assertEqual(err.shape, (B, 3 + 9 + 3 + 3 + 31 + 31))
        r = mdp.reward(S1, f + 1, a, a_prev)
        self.assertEqual(r.shape, (B,))
        cx = mdp.critic_features(S1, f + 1, xi_n, gw)
        val = critic(cx)
        self.assertEqual(val.shape, (B,))
        (r.mean() + val.mean()).backward()
        self.assertTrue(any(p_.grad is not None for p_ in pi.parameters()))

        # Buffer round-trip
        for _ in range(10):
            buf.add(
                {
                    "s": s_flat,
                    "s1": flatten_state(S1).detach(),
                    "a": a.detach(),
                    "a_prev": a_prev,
                    "xi": xi,
                    "r": r.detach(),
                    "f": f,
                    "ep_step": torch.zeros(B, dtype=torch.int32),
                    "done": torch.zeros(B, dtype=torch.bool),
                }
            )
        win = buf.sample_windows(8, 4)
        self.assertEqual(win["s"].shape, (8, 4, 75))
        self.assertEqual(win["xi"].shape, (8, 4, 43))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
