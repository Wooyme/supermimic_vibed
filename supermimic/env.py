"""Motion-tracking simulator on Isaac Lab 3 (kit-less, Newton physics with the MuJoCo-Warp solver).

The environment is a thin batched wrapper: it applies the joint setpoint, steps MuJoCo-Warp, labels
the transition with the analytic reward/termination of :mod:`supermimic.mdp`, and resets episodes to
reference-motion states drawn by return-based bin sampling (paper Appendix D.1).
"""

from __future__ import annotations

import math

import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from newton import ModelFlags

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass, instantiate, replace

from .head_shell import nominal_head_shell_xi, sample_head_shell_dr
from .mdp import MAX_STEP_REWARD, MDP, flatten_state
from .motion import CONTROL_DT, MotionLib
from .reset_sampling import update_bin_returns
from .robot import (
    DATA_DIR,
    G1_CFG,
    G1_JOINT_NAMES,
    articulation_config,
    g1_head_flex_config,
    has_head_shell_dr,
    passive_joint_names,
    robot_action_scale,
    robot_xi_dim,
)
from .rotations import mat_to_quat, quat_to_mat, so3_exp


@configclass
class TrackingSceneCfg(InteractiveSceneCfg):
    # Use the official asset cached by download_data.sh, avoiding OmniClient's S3 download at startup.
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(usd_path=f"{DATA_DIR}/ground/default_ground_plane.usda"),
    )
    robot = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class TrackingSceneWithContactCfg(TrackingSceneCfg):
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        update_period=0.0,
        history_length=0,
    )


def make_sim(device: str, args) -> SimulationContext:
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=500, nconmax=128, cone="pyramidal", integrator="implicitfast", use_mujoco_contacts=True),
        num_substeps=4,
    )
    return sim_utils.SimulationCfg(dt=CONTROL_DT, device=device, physics=physics)


class TrackingSim:
    """Batched G1 motion-tracking simulator.

    Must be constructed inside ``launch_simulation(sim_cfg, ...)`` with ``sim_cfg`` from :func:`make_sim`.
    """

    def __init__(self, sim_cfg, num_envs: int, motion: MotionLib, mdp: MDP, gamma: float = 0.99, eval_mode: bool = False,
                 max_episode_steps: int = 500, reset_noise: bool = True, randomize_head_shell: bool = True,
                 sim_mix_frac: float = 0.0, mix_min_height: float = 0.10, slal_bin_weight: float = 1.0,
                 enable_contact_sensor: bool = False):
        self.device = sim_cfg.device
        self.sim = SimulationContext(sim_cfg)
        self.robot_name = mdp.kin.robot_name
        scene_cls = TrackingSceneWithContactCfg if enable_contact_sensor else TrackingSceneCfg
        scene_cfg = scene_cls(num_envs=num_envs, env_spacing=0.0, replicate_physics=True)
        robot_cfg = replace(articulation_config(self.robot_name), prim_path="{ENV_REGEX_NS}/Robot")
        if enable_contact_sensor:
            robot_cfg.spawn = replace(robot_cfg.spawn, activate_contact_sensors=True)
        scene_cfg.robot = robot_cfg
        self.scene = instantiate(scene_cfg)
        self.sim.reset()
        self.robot = self.scene["robot"]
        self.contact_sensor = self.scene["contact_forces"] if enable_contact_sensor else None
        passive_names = passive_joint_names(self.robot_name)
        sim_jnames = list(self.robot.joint_names)
        expected_jnames = list(G1_JOINT_NAMES) + passive_names
        if set(sim_jnames) != set(expected_jnames) or len(sim_jnames) != len(expected_jnames):
            raise AssertionError(f"Unexpected joint names for {self.robot_name}: {sim_jnames}")
        dev = self.device
        self.passive_names = passive_names
        self.num_passive = len(passive_names)
        self.actuated_ids = [sim_jnames.index(n) for n in G1_JOINT_NAMES]
        self.passive_ids = [sim_jnames.index(n) for n in passive_names]
        self.canon_joint_ids = torch.tensor(self.actuated_ids + self.passive_ids, dtype=torch.long, device=dev)
        self._identity_joint_order = (sim_jnames == expected_jnames)
        self._sim_from_canon = torch.tensor([expected_jnames.index(n) for n in sim_jnames], dtype=torch.long, device=dev)

        self.N = num_envs
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.eval_mode = eval_mode
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        self.has_head_shell = has_head_shell_dr(self.robot_name)
        self.randomize_head_shell = bool(randomize_head_shell) and self.has_head_shell and not eval_mode
        self.xi_dim = robot_xi_dim(self.robot_name)
        self.default_q = self.robot.data.default_joint_pos.torch[0, self.actuated_ids].clone()
        self.alpha = torch.tensor([robot_action_scale(n, self.robot_name) for n in G1_JOINT_NAMES], device=dev)
        self.torso_id = self.robot.find_bodies("torso_link")[0][0]
        self.head_shell_id = self.robot.find_bodies("head_shell_link")[0][0] if self.has_head_shell else None
        self._zero_passive_full = torch.zeros(self.N, self.num_passive, device=dev) if self.num_passive > 0 else None

        # ---- sim context xi = [friction(1), joint offsets(29), torso com offset(3), (optional) head_shell_dr(10)] ----
        self.xi = torch.zeros(self.N, self.xi_dim, device=dev)
        self._setup_friction()
        if eval_mode:
            self.xi[:, 0] = 1.0
        else:
            self.xi[:, 0] = torch.empty(self.N, device=dev).uniform_(0.3, 1.2)
            com = torch.stack(
                (
                    torch.empty(self.N, device=dev).uniform_(-0.025, 0.025),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                ),
                -1,
            )
            self.xi[:, 30:33] = com
            default_com = self.robot.data.body_com_pose_b.torch[:, self.torso_id, :3].clone()
            self.robot.set_coms_index(coms=(default_com + com).unsqueeze(1), body_ids=[self.torso_id])
        if self.has_head_shell:
            if self.randomize_head_shell:
                self._apply_head_shell_dr()
            else:
                self.xi[:, 33:43] = nominal_head_shell_xi(device=dev).unsqueeze(0).expand(self.N, -1)
        self._apply_friction()

        # ---- episode bookkeeping ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, 29, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = MAX_STEP_REWARD / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        if slal_bin_weight < 0.0:
            raise ValueError(f"slal_bin_weight must be >= 0, got {slal_bin_weight}")
        is_slal_clip = torch.tensor([n.lower().startswith("slal") for n in motion.names], dtype=torch.bool, device=dev)
        is_slal_bin = is_slal_clip[motion.bin_clip]
        bin_w = torch.where(is_slal_bin, torch.full((motion.num_bins,), float(slal_bin_weight), device=dev), torch.ones(motion.num_bins, device=dev))
        w_sum = float(bin_w.sum().item())
        self.bin_prior = (bin_w / w_sum) if w_sum > 0.0 else torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        self.bin_w_avg = self.bin_prior.clone()
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.mix_min_height = float(mix_min_height)
        self.n_mix_envs = 0 if eval_mode else min(self.N - 1 if self.N > 1 else 0, max(0, int(round(self.N * float(sim_mix_frac)))))
        self.is_mix_env = torch.zeros(self.N, dtype=torch.bool, device=dev)
        if self.n_mix_envs > 0:
            self.is_mix_env[self.N - self.n_mix_envs :] = True
        self.reset(torch.arange(self.N, device=dev))

    # ------------------------------------------------------------------ friction
    def _setup_friction(self):
        mgr = self.sim.backend_manager
        model = mgr.get_model()
        self._mu_view = wp.to_torch(self.robot._root_view.get_attribute("shape_material_mu", model)[:, 0])
        # ground shapes (body == -1): lowest friction of the range, since MuJoCo takes the max of a pair
        shape_body = wp.to_torch(model.shape_body)
        mu_all = wp.to_torch(model.shape_material_mu)
        mu_all[shape_body < 0] = 0.3 if not self.eval_mode else 1.0

    def _apply_friction(self):
        self._mu_view[:] = self.xi[:, :1]
        self.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    def _apply_head_shell_dr(self):
        """Sample per-env head-shell inertia and passive flex gains matching BFM-Zero's randomize_head_shell."""
        cfg = g1_head_flex_config()
        shell_cfg = cfg["head_shell"]
        flex_cfg = cfg["head_flex"]
        ranges = cfg["head_shell_range"]
        nominal_com = self.robot.data.body_com_pose_b.torch[0, self.head_shell_id, :3].detach().cpu().numpy()
        masses, coms, inertias_9, k_scale, c_scale, xi_head = sample_head_shell_dr(
            self.N,
            ranges,
            nominal_height=float(shell_cfg["height"]),
            nominal_com=nominal_com,
            device=self.device,
        )
        self.robot.set_masses_index(masses=masses, body_ids=[self.head_shell_id])
        self.robot.set_coms_index(coms=coms, body_ids=[self.head_shell_id])
        self.robot.set_inertias_index(inertias=inertias_9, body_ids=[self.head_shell_id])
        nom_k = float(flex_cfg["stiffness"])
        nom_c = float(flex_cfg["damping"])
        self.robot.write_joint_stiffness_to_sim_index(stiffness=nom_k * k_scale, joint_ids=self.passive_ids)
        self.robot.write_joint_damping_to_sim_index(damping=nom_c * c_scale, joint_ids=self.passive_ids)
        self.xi[:, 33:43] = xi_head

    # ------------------------------------------------------------------ state
    def state(self):
        d = self.robot.data
        pose = d.root_link_pose_w.torch.clone()
        vel = d.root_link_vel_w.torch.clone()
        p = pose[:, :3] - self.scene.env_origins
        quat = pose[:, 3:7]  # Isaac Lab 3 uses xyzw
        R = quat_to_mat(torch.cat((quat[:, 3:4], quat[:, :3]), -1))
        jpos = d.joint_pos.torch.clone()
        jvel = d.joint_vel.torch.clone()
        if not self._identity_joint_order:
            jpos = jpos.index_select(1, self.canon_joint_ids)
            jvel = jvel.index_select(1, self.canon_joint_ids)
        return (p, R, vel[:, :3], vel[:, 3:6], jpos, jvel)

    def contact_forces_w(self) -> torch.Tensor | None:
        """World-frame net contact forces ``(N, num_bodies, 3)`` in Newtons when ``enable_contact_sensor=True``."""
        if self.contact_sensor is None:
            return None
        d = self.contact_sensor.data
        if d.net_forces_w is not None:
            return d.net_forces_w.torch
        if d.net_normal_forces_w is not None:
            return d.net_normal_forces_w.torch
        return None

    def contact_body_names(self) -> list[str]:
        """Body names corresponding to axis 1 of :meth:`contact_forces_w`."""
        if self.contact_sensor is None:
            return []
        names = getattr(self.contact_sensor, "sensor_names", None)
        if names:
            return list(names)
        return list(self.robot.body_names)

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.motion
        raw_soft = self.bin_prior * torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        soft = raw_soft / raw_soft.sum().clamp(min=1e-12)
        self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        probs = 0.5 * self.bin_prior + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum().clamp(min=1e-12)
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        end = torch.minimum(start + 50, m.clip_end[m.bin_clip[bins]])  # keep >= 1 step before the clip end
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return f, bins

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = self.motion.frame_bin[frames]
        m = self.motion
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            p = p + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.05, 0.05), torch.empty(n, device=dev).uniform_(-0.05, 0.05),
                 torch.empty(n, device=dev).uniform_(-0.01, 0.01)), -1)  # fmt: skip
            rv = torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.1, 0.1), torch.empty(n, device=dev).uniform_(-0.1, 0.1),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            R = so3_exp(rv) @ R
            v = v + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.5, 0.5), torch.empty(n, device=dev).uniform_(-0.5, 0.5),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            w = w + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.52, 0.52), torch.empty(n, device=dev).uniform_(-0.52, 0.52),
                 torch.empty(n, device=dev).uniform_(-0.78, 0.78)), -1)  # fmt: skip
            q = q + torch.empty_like(q).uniform_(-0.1, 0.1)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        quat = mat_to_quat(R)
        pose = torch.cat((p + self.scene.env_origins[env_ids], quat[:, 1:4], quat[:, 0:1]), -1)
        if self.num_passive > 0:
            z_p = torch.zeros(n, self.num_passive, device=dev, dtype=q.dtype)
            q_full = torch.cat((q, z_p), -1)
            qd_full = torch.cat((qd, z_p), -1)
            tgt_full = torch.cat((q, z_p), -1)
        else:
            q_full, qd_full, tgt_full = q, qd, q
        if not self._identity_joint_order:
            q_full = q_full.index_select(1, self._sim_from_canon)
            qd_full = qd_full.index_select(1, self._sim_from_canon)
            tgt_full = tgt_full.index_select(1, self._sim_from_canon)
        self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=q_full, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=qd_full, env_ids=env_ids)
        self.robot.set_joint_position_target_index(target=tgt_full, env_ids=env_ids)
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = 0.0
        self.start_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0
        if not self.eval_mode:
            self.xi[env_ids, 1:30] = torch.empty(n, 29, device=dev).uniform_(-0.01, 0.01)
        self.scene.reset(env_ids)

    def refresh(self):
        """Propagate written states so that ``state()`` is consistent after a reset."""
        self.sim.forward() if hasattr(self.sim, "forward") else None
        self.scene.update(0.0)

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor) -> dict:
        S = self.state()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        target_act = self.default_q + xi[:, 1:30] + self.alpha * a
        if self.num_passive > 0:
            target = torch.cat((target_act, self._zero_passive_full), -1)
        else:
            target = target_act
        if not self._identity_joint_order:
            target = target.index_select(1, self._sim_from_canon)
        self.robot.set_joint_position_target_index(target=target)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        S1 = self.state()
        f1 = f + 1
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        f1_safe = torch.minimum(f1, clip_end)
        r, terms = self.mdp.reward(S1, f1_safe, a, a_prev, terms=True)
        term_track = self.mdp.termination(S1, f1_safe)
        timeout_track = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        if self.n_mix_envs > 0:
            term_mix = self.mdp.mix_hard_termination(S1, min_height=self.mix_min_height)
            timeout_mix = (ep_step + 1) >= self.max_episode_steps
            term = torch.where(self.is_mix_env, term_mix, term_track)
            timeout = torch.where(self.is_mix_env, timeout_mix, timeout_track)
        else:
            term = term_track
            timeout = timeout_track
        done = term | timeout
        out = {
            "s": flatten_state(S), "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms,
            "is_mix": self.is_mix_env.clone(),
        }  # fmt: skip
        # bookkeeping
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1_safe if self.n_mix_envs > 0 else f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        if self.eval_mode:
            self.failed_eval |= term & ~self.done_eval
            self.done_eval |= done
            return out
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            if self.n_mix_envs > 0:
                mix_mask = self.is_mix_env[ids]
                track_ids = ids[~mix_mask]
                mix_ids = ids[mix_mask]
                if len(track_ids) > 0:
                    T = self.ep_step[track_ids].float()
                    boot = torch.where(term[track_ids], 0.0, (self.gamma**T) * (self.ep_ret[track_ids] / T) / (1 - self.gamma))
                    G = self.ep_disc_ret[track_ids] + boot
                    b = self.start_bin[track_ids]
                    update_bin_returns(self.bin_G, b, G)
                    out["ep_len"] = T
                    out["ep_ret_norm"] = self.ep_ret[track_ids] / (T * MAX_STEP_REWARD)
                    out["track_term"] = term[track_ids]
                    out["track_done"] = done[track_ids]
                if len(mix_ids) > 0:
                    out["mix_ep_len"] = self.ep_step[mix_ids].float()
                    out["mix_term"] = term[mix_ids]
                    out["mix_done"] = done[mix_ids]
            else:
                # bin return estimate; truncated episodes bootstrap with their mean reward
                T = self.ep_step[ids].float()
                boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
                G = self.ep_disc_ret[ids] + boot
                b = self.start_bin[ids]
                update_bin_returns(self.bin_G, b, G)
                out["ep_len"] = T
                out["ep_ret_norm"] = self.ep_ret[ids] / (T * MAX_STEP_REWARD)
            self.reset(ids)
        return out
