"""Unit tests for Route-1 spherical latent interpolation: SLERP, AMP discriminator, BPTT, and buffer."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from supermimic.buffer import FIELDS, ReplayBuffer
from supermimic.kinematics import G1Kinematics
from supermimic.mdp import (
    AMP_FRAME_DIM,
    AMP_TRANS_DIM,
    MDP,
    NUM_J,
    OBS_DIM,
    amp_frame_features,
    amp_transition_features,
    mix_critic_in_dim,
)
from supermimic.motion import ACTOR_GOAL_DIM, CONTROL_DT
from supermimic.networks import (
    AMPDiscriminator,
    MixCritic,
    Policy,
    WorldModel,
    sample_sphere_prior,
    sphere_slerp,
)
from supermimic.robot import default_joint_pos_list
from supermimic.rotations import so3_exp
from tools.test_decoupled_spherical import make_synthetic_motion, rigid_horiz_yaw_transform


class TestSphereSlerpAndPrior(unittest.TestCase):
    def test_endpoints_midpoint_and_no_antipodal_flip(self):
        g = torch.Generator().manual_seed(123)
        u = sample_sphere_prior((32, 64), "cpu", generator=g)
        v = sample_sphere_prior((32, 64), "cpu", generator=g)
        # Force half of pairs to have negative dot product (arc > pi/2)
        v[:16] = -v[:16]
        dot_uv = (u * v).sum(-1)

        s0 = sphere_slerp(u, v, 0.0)
        s1 = sphere_slerp(u, v, 1.0)
        sm = sphere_slerp(u, v, 0.5)
        torch.testing.assert_close(s0, u, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s1, v, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sm.norm(dim=-1), torch.ones(32), atol=1e-5, rtol=0)
        # Midpoint must be equidistant from u and v
        du = (sm * u).sum(-1)
        dv = (sm * v).sum(-1)
        torch.testing.assert_close(du, dv, atol=1e-5, rtol=1e-5)
        # Verify exact half-angle cosine: cos(theta/2) = sqrt((1 + cos(theta))/2)
        expected_cos = torch.sqrt(((1.0 + dot_uv.clamp(-1.0, 1.0)) * 0.5).clamp(min=0.0))
        torch.testing.assert_close(du, expected_cos, atol=1e-4, rtol=1e-4)

    def test_collinear_and_antipodal_edge_cases_and_gradients(self):
        u = F.normalize(torch.randn(8, 64, generator=torch.Generator().manual_seed(7)), dim=-1)
        u_req = u.clone().requires_grad_(True)
        v_same = u.clone().requires_grad_(True)
        v_opp = (-u).clone().requires_grad_(True)

        alpha = torch.linspace(0.0, 1.0, 8)
        out_same = sphere_slerp(u_req, v_same, alpha)
        out_opp = sphere_slerp(u_req, v_opp, alpha)
        self.assertTrue(torch.isfinite(out_same).all())
        self.assertTrue(torch.isfinite(out_opp).all())
        torch.testing.assert_close(out_same.norm(dim=-1), torch.ones(8), atol=1e-5, rtol=0)
        torch.testing.assert_close(out_opp.norm(dim=-1), torch.ones(8), atol=1e-5, rtol=0)
        torch.testing.assert_close(out_same, u, atol=1e-5, rtol=1e-5)
        # Antipodal at alpha=0.5 must be orthogonal to u
        mid_opp = sphere_slerp(u, -u, 0.5)
        torch.testing.assert_close((mid_opp * u).sum(-1), torch.zeros(8), atol=1e-5, rtol=0)

        (out_same.sum() + out_opp.sum()).backward()
        self.assertTrue(torch.isfinite(u_req.grad).all())
        self.assertTrue(torch.isfinite(v_same.grad).all())
        self.assertTrue(torch.isfinite(v_opp.grad).all())

    def test_sample_sphere_prior_unit_and_isotropic(self):
        g = torch.Generator().manual_seed(99)
        z = sample_sphere_prior((2048, 64), "cpu", generator=g)
        self.assertEqual(z.shape, (2048, 64))
        torch.testing.assert_close(z.norm(dim=-1), torch.ones(2048), atol=1e-5, rtol=0)
        # Mean resultant length of 2048 uniform draws on S^63 is O(1/sqrt(2048)) ~ 0.022
        self.assertLess(float(z.mean(0).norm().item()), 0.1)


class TestAMPFeaturesAndMotionSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = G1Kinematics("cpu", robot="g1")
        cls.lib = make_synthetic_motion(cls.kin, heading_mode="pelvis_y", decoupled_goal=True, include_supine=True)

    def test_amp_features_xy_yaw_invariance_and_passive_joint_parity(self):
        frames = torch.tensor([0, 5, 18, 32, 48, 61])
        S = self.lib.ref_state(frames)
        bp = self.lib.body_p[frames]
        feat0 = amp_frame_features(S, bp, heading_mode="pelvis_y")
        self.assertEqual(feat0.shape, (len(frames), AMP_FRAME_DIM))
        self.assertEqual(AMP_FRAME_DIM, 110)
        self.assertEqual(AMP_TRANS_DIM, 220)

        # Rigid horizontal translation + global yaw rotation must leave AMP features invariant
        for dx, dy, dyaw in ((12.5, -30.0, 1.4), (-50.0, 80.0, -2.6)):
            S_t = rigid_horiz_yaw_transform(S, dx, dy, dyaw)
            bp_t = self.kin.forward(*S_t)[0]
            feat_t = amp_frame_features(S_t, bp_t, heading_mode="pelvis_y")
            torch.testing.assert_close(feat_t, feat0, atol=1e-4, rtol=1e-4)

        # Adding non-zero passive joints (e.g. g1_head_flex 2 passive DoF) must not alter AMP features
        q_full = torch.cat((S[4], torch.full((len(frames), 2), 0.35)), dim=-1)
        qd_full = torch.cat((S[5], torch.full((len(frames), 2), -1.2)), dim=-1)
        S_passive = (S[0], S[1], S[2], S[3], q_full, qd_full)
        feat_p = amp_frame_features(S_passive, bp, heading_mode="pelvis_y")
        torch.testing.assert_close(feat_p, feat0, atol=0.0, rtol=0.0)

    def test_motion_sample_amp_transitions_and_horizon_frames(self):
        g = torch.Generator().manual_seed(55)
        x = self.lib.sample_amp_transitions(64, generator=g)
        self.assertEqual(x.shape, (64, AMP_TRANS_DIM))
        self.assertTrue(torch.isfinite(x).all())

        # Verify bit-for-bit match against fresh FK on a specific consecutive pair
        f0 = torch.tensor([2, 15, 35, 50])
        f1 = f0 + 1
        S0, S1 = self.lib.ref_state(f0), self.lib.ref_state(f1)
        bp0 = self.kin.forward(*S0)[0]
        bp1 = self.kin.forward(*S1)[0]
        x_fk = amp_transition_features(S0, bp0, S1, bp1, heading_mode="pelvis_y")
        x_cached = amp_transition_features(S0, self.lib.body_p[f0], S1, self.lib.body_p[f1], heading_mode="pelvis_y")
        torch.testing.assert_close(x_fk, x_cached, atol=1e-5, rtol=1e-5)

        # Valid horizon frames stay inside clip bounds and prefer distinct clips
        f_a = torch.tensor([0, 1, 2, 30, 31, 32])
        f_b = self.lib.sample_valid_horizon_frames(6, horizon=10, exclude_clip=self.lib.clip_id[f_a], generator=g)
        self.assertTrue(((f_b + 10) <= self.lib.clip_end[self.lib.clip_id[f_b]]).all())


class TestAMPDiscriminatorAndBPTT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = G1Kinematics("cpu", robot="g1")
        cls.lib = make_synthetic_motion(cls.kin, heading_mode="pelvis_y", decoupled_goal=True)

    def test_discriminator_loss_gp_and_no_dead_zone(self):
        torch.manual_seed(0)
        disc = AMPDiscriminator(AMP_TRANS_DIM, hidden=(64, 32))
        x_real = self.lib.sample_amp_transitions(32)
        x_fake = x_real + 0.5 * torch.randn_like(x_real)
        disc.in_norm.update(torch.cat((x_real, x_fake), dim=0))

        loss, stats = disc.compute_loss(x_real, x_fake, gp_weight=5.0, logit_reg=0.01)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(stats["gp"].item()), 0.0)
        loss.backward()
        for p in disc.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

        # Verify no zero-gradient dead zone even when discriminator logit is deeply negative (D = -5)
        with torch.no_grad():
            disc.net[-1].weight.zero_()
            disc.net[-1].bias.fill_(-5.0)
        # Put non-zero weights on last linear so d(logit)/dx != 0 while bias keeps D ~ -5
        with torch.no_grad():
            disc.net[-1].weight.fill_(0.05)
        x_probe = x_fake.clone().requires_grad_(True)
        r = disc.style_reward(x_probe)
        r.sum().backward()
        self.assertGreater(float(x_probe.grad.abs().sum().item()), 0.0)

    def test_end_to_end_bptt_updates_decoder_only_when_z_mix_detached(self):
        torch.manual_seed(1)
        B = 4
        pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=4, z_dim=16, latent_mode="sphere")
        wm = WorldModel(hidden=(32,), heading_mode="pelvis_y")
        # WorldModel last layer is zero-initialized; give non-zero weights to simulate a trained WM
        nn.init.normal_(wm.net[-1].weight, std=0.05)
        disc = AMPDiscriminator(AMP_TRANS_DIM, hidden=(32, 16))
        for m in (wm, disc):
            for p in m.parameters():
                p.requires_grad_(False)

        f_a = torch.tensor([1, 4, 31, 35])
        f_b = torch.tensor([33, 36, 3, 7])
        S0 = self.lib.ref_state(f_a)
        bp0 = self.lib.body_p[f_a]
        xi_n = torch.zeros(B, 33)
        o_hist = torch.randn(B, 4, OBS_DIM)

        # Detached SLERP z_mix (default Route-1 behavior: mixup updates decoder only)
        with torch.no_grad():
            z_a = pi.encode(self.lib.ref_goal(f_a))
            z_b = pi.encode(self.lib.ref_goal(f_b))
            z_mix = sphere_slerp(z_a, z_b, 0.5).detach()

        a = pi.decode(o_hist, z_mix)
        S1 = wm.step(S0, a, xi_n)
        bp1 = self.kin.forward(S1[0], S1[1], S1[2], S1[3], S1[4][..., :NUM_J], S1[5][..., :NUM_J])[0]
        x_tr = amp_transition_features(S0, bp0, S1, bp1, heading_mode="pelvis_y")
        loss = -disc.style_reward(x_tr).mean()
        loss.backward()

        dec_grad_norm = sum(float(p.grad.abs().sum().item()) for p in pi.dec.parameters() if p.grad is not None)
        enc_has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in pi.enc.parameters())
        self.assertGreater(dec_grad_norm, 0.0)
        self.assertFalse(enc_has_grad)

    def test_mix_critic_dimensions_and_forward(self):
        in_d = mix_critic_in_dim(num_passive=2, xi_dim=43, z_dim=64)
        self.assertEqual(in_d, (13 + 2 * 31) + 43 + 64)
        mc = MixCritic(in_d)
        x = torch.randn(8, in_d)
        v = mc(x)
        self.assertEqual(v.shape, (8,))
        self.assertTrue(torch.isfinite(v).all())


class TestMixSafetyAndSemanticRewards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = G1Kinematics("cpu", robot="g1")
        cls.lib = make_synthetic_motion(cls.kin, heading_mode="pelvis_y", decoupled_goal=True, include_supine=True)
        cls.mdp = MDP(cls.kin, cls.lib, torch.tensor(default_joint_pos_list("g1")), heading_mode="pelvis_y", heading_invariant_reward=True)

    def test_mix_soft_and_hard_termination_floor_aware(self):
        f_up = torch.tensor([35])
        S_raw = self.lib.ref_state(f_up)
        # Explicit healthy upright pose inside upright envelope
        p_up = S_raw[0].clone()
        p_up[..., 2] = 0.78
        R_up = torch.eye(3).unsqueeze(0)
        S_up = (p_up, R_up, S_raw[2], S_raw[3], S_raw[4], S_raw[5])
        d_ok = self.mdp.mix_soft_termination(S_up, z_lo=0.45, z_hi=1.10, r22_lo=0.20)
        self.assertLess(float(d_ok.item()), 1e-3)

        # Fallen pose violates upright envelope
        p_low = S_up[0].clone()
        p_low[..., 2] = 0.20
        R_tilted = so3_exp(torch.tensor([[0.0, math.pi / 2, 0.0]]))
        S_low = (p_low, R_tilted, S_up[2], S_up[3], S_up[4], S_up[5])
        d_fall_upright = self.mdp.mix_soft_termination(S_low, z_lo=0.45, z_hi=1.10, r22_lo=0.20)
        self.assertGreater(float(d_fall_upright.item()), 0.99)

        # Same low supine pose is ALLOWED inside floor-inclusive envelope (e.g. stand <-> supine SLERP)
        d_floor_ok = self.mdp.mix_soft_termination(S_low, z_lo=0.10, z_hi=1.10, r22_lo=-0.80)
        self.assertLess(float(d_floor_ok.item()), 0.05)

        # Velocity blow-up triggers soft & hard termination
        S_fast = (S_up[0], S_up[1], torch.tensor([[20.0, 0.0, 0.0]]), S_up[3], S_up[4], S_up[5])
        self.assertGreater(float(self.mdp.mix_soft_termination(S_fast, z_lo=0.10, z_hi=1.60).item()), 0.99)
        self.assertTrue(bool(self.mdp.mix_hard_termination(S_fast, min_height=0.10).item()))
        self.assertFalse(bool(self.mdp.mix_hard_termination(S_low, min_height=0.10).item()))

    def test_mix_semantic_reward_modes(self):
        f_a = torch.tensor([5])
        f_b = torch.tensor([45])
        S_a = self.lib.ref_state(f_a)
        S_b = self.lib.ref_state(f_b)

        # none mode -> zero
        r0 = self.mdp.mix_semantic_reward(S_a, f_a, f_b, torch.tensor([0.5]), mode="none")
        self.assertEqual(float(r0.item()), 0.0)

        # blend mode: at state A, reward decreases as alpha moves from 0 -> 0.5 -> 1.0
        r_a0 = float(self.mdp.mix_semantic_reward(S_a, f_a, f_b, torch.tensor([0.0]), mode="blend").item())
        r_a5 = float(self.mdp.mix_semantic_reward(S_a, f_a, f_b, torch.tensor([0.5]), mode="blend").item())
        r_a1 = float(self.mdp.mix_semantic_reward(S_a, f_a, f_b, torch.tensor([1.0]), mode="blend").item())
        self.assertAlmostEqual(r_a0, CONTROL_DT, places=5)
        self.assertGreater(r_a0, r_a5)
        self.assertGreater(r_a5, r_a1)

        # soft_either mode: state B gets max reward at alpha=1.0 and high reward at alpha=0.5
        r_e1 = float(self.mdp.mix_semantic_reward(S_b, f_a, f_b, torch.tensor([1.0]), mode="soft_either").item())
        r_e5 = float(self.mdp.mix_semantic_reward(S_b, f_a, f_b, torch.tensor([0.5]), mode="soft_either").item())
        self.assertAlmostEqual(r_e1, CONTROL_DT, places=3)
        self.assertGreater(r_e5, 0.75 * CONTROL_DT)


class TestBufferMixExtensions(unittest.TestCase):
    def test_is_mix_optional_and_sample_transitions(self):
        buf = ReplayBuffer(T=16, N=4, device="cpu")
        # Legacy dict WITHOUT is_mix key must still add cleanly
        tr_legacy = {}
        for k, (shape, dt) in FIELDS.items():
            if k == "is_mix":
                continue
            tr_legacy[k] = torch.zeros((4,) + ((shape,) if isinstance(shape, int) else shape), dtype=dt)
        for _ in range(4):
            buf.add(tr_legacy)
        self.assertFalse(buf.data["is_mix"][:4].any())

        # Add mixed transitions with env 3 marked is_mix=True and env 0 done=True
        tr_mix = dict(tr_legacy)
        tr_mix["is_mix"] = torch.tensor([False, False, False, True])
        tr_mix["done"] = torch.tensor([True, False, False, False])
        for _ in range(4):
            buf.add(tr_mix)

        s, _ = buf.sample_starts(32, hist=4)
        self.assertIn("is_mix", s)
        trans = buf.sample_transitions(64, prefer_non_terminal=True)
        self.assertEqual(trans["s"].shape, (64, 71))
        self.assertEqual(trans["s1"].shape, (64, 71))
        self.assertEqual(trans["is_mix"].shape, (64,))


class TestLazyImportsAndSuiteParsing(unittest.TestCase):
    def test_pure_pytorch_imports_do_not_load_isaaclab(self):
        code = (
            "import sys; "
            f"sys.path.insert(0, {REPO!r}); "
            "import supermimic.networks, supermimic.mdp, supermimic.motion, supermimic.buffer; "
            "from tools.eval_latent_probe import parse_suites; "
            "assert 'interp' in parse_suites('all'); "
            "assert parse_suites('e') == ['interp']; "
            "assert 'isaaclab' not in sys.modules, [k for k in sys.modules if 'isaaclab' in k]"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
