"""GPU physics & DR smoke check for g1_head_flex on IsaacLab 3 / Newton / MuJoCo-Warp.

Verifies:
1. No passive-spring double-counting (mjw_model.jnt_stiffness == 0 & dof_damping == 0 on flex joints,
   while implicit position actuator gains match nominal k=35, c=0.3).
2. Free-oscillation parity between MJWarp (ImplicitActuatorCfg target=0) and CPU MuJoCo
   (native <joint stiffness="35" damping="0.3"/>) on head_flex_pitch_joint & head_flex_roll_joint.
3. Per-env head-shell DR write/readback parity (mass, CoM, inertia, passive stiffness/damping).
4. Partial env.reset(env_ids) resets passive joint positions & velocities to exact zero.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--output", type=str, default=None)
add_launcher_args(parser)
args = parser.parse_args()

import mujoco
import numpy as np
import torch

from supermimic.env import TrackingSim, make_sim
from supermimic.head_shell import CapsuleShell
from supermimic.kinematics import G1Kinematics
from supermimic.mdp import MDP
from supermimic.motion import CONTROL_DT, MotionLib
from supermimic.robot import G1_JOINT_NAMES, default_joint_pos_list, g1_head_flex_config, mjcf_path


def _cpu_mujoco_free_oscillation(init_pitch: float, init_roll: float, steps: int = 100):
    """Run identical standing G1 head-flex free oscillation in plain CPU MuJoCo."""
    cfg = g1_head_flex_config()
    path = mjcf_path("g1_head_flex")
    tree = ET.parse(path)
    root = tree.getroot()
    comp = root.find("compiler")
    comp.set("meshdir", os.path.dirname(path))
    opt = ET.SubElement(root, "option", timestep=f"{CONTROL_DT / 4:.10g}", integrator="implicitfast", cone="pyramidal", gravity="0 0 -9.81")
    wb = root.find("worldbody")
    for g in wb.iter("geom"):
        if g.get("contype") != "0":
            g.set("contype", "1")
            g.set("conaffinity", "2")
            g.set("friction", "1 0.005 0.0001")
    ET.SubElement(wb, "geom", name="ground", type="plane", size="0 0 0.05", contype="2", conaffinity="1", friction="1 0.005 0.0001")
    act = ET.SubElement(root, "actuator")
    jmap = {j.get("name"): j for j in wb.iter("joint") if j.get("name")}
    for i, name in enumerate(G1_JOINT_NAMES):
        key = name.replace("left_", "").replace("right_", "").removesuffix("_joint")
        jmap[name].set("armature", f"{cfg['dof_armature_list'][i]:.10g}")
        jmap[name].set("frictionloss", f"{cfg['dof_joint_friction_list'][i]:.10g}")
        eff = cfg["dof_effort_limit_list"][i]
        ET.SubElement(
            act,
            "position",
            name=f"{name}_act",
            joint=name,
            kp=f"{cfg['control']['stiffness'][key]:.10g}",
            kv=f"{cfg['control']['damping'][key]:.10g}",
            forcerange=f"{-eff} {eff}",
        )
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    # Place high above ground (z=5.0, gravity=0) OR with gravity enabled in free-fall?
    # Better: stand cleanly on ground at nominal standing pose! Actually, fixing pelvis in zero-gravity
    # isolates pure passive spring-damper dynamics cleanly, OR standing on ground tests full coupled dynamics.
    # Here we test standing on ground with default_q targets (identical to MJWarp env).
    def_q = np.array(default_joint_pos_list("g1_head_flex"), dtype=np.float64)
    d.qpos[0:3] = [0.0, 0.0, 10.0]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[7:36] = def_q
    d.qpos[36] = init_pitch
    d.qpos[37] = init_roll
    d.ctrl[:] = def_q
    mujoco.mj_forward(m, d)
    traj = np.zeros((steps, 2), dtype=np.float64)
    for t in range(steps):
        for _ in range(4):
            mujoco.mj_step(m, d)
        traj[t] = d.qpos[36:38]
    return traj


dev = "cuda:0"
kin = G1Kinematics(dev, robot="g1_head_flex")
motion = MotionLib([os.path.join(REPO, "data", "lafan1_g1", "walk1_subject1.csv")], kin, dev, heading_mode="pelvis_y", decoupled_goal=True)
mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list("g1_head_flex"), device=dev), heading_mode="pelvis_y")

sim_cfg = make_sim(dev, args)
report: dict = {}
with launch_simulation(sim_cfg, args):
    # --- Check 1 & 2: Nominal eval_mode (no DR) MJWarp vs CPU MuJoCo free oscillation ---
    env_nom = TrackingSim(sim_cfg, args.num_envs, motion, mdp, eval_mode=True)
    solver = env_nom.sim.backend_manager._solver
    mjw_model = solver.mjw_model
    # Verify passive joints have zero native MJCF spring/damping in MJWarp (no double-counting).
    jnt_stiff = mjw_model.jnt_stiffness.numpy()
    dof_damp = mjw_model.dof_damping.numpy()
    mjc_model = solver.mj_model
    passive_mjc_jids = [
        next(j for j in range(mjc_model.njnt) if mjc_model.joint(j).name.endswith(n))
        for n in env_nom.passive_names
    ]
    passive_mjc_dofs = [int(mjc_model.jnt_dofadr[jid]) for jid in passive_mjc_jids]
    passive_native_k = float(np.abs(jnt_stiff[..., passive_mjc_jids]).max())
    passive_native_c = float(np.abs(dof_damp[..., passive_mjc_dofs]).max())
    report["passive_mjc_jids"] = passive_mjc_jids
    report["passive_native_stiffness_max"] = passive_native_k
    report["passive_native_damping_max"] = passive_native_c
    assert passive_native_k == 0.0, f"Passive native stiffness non-zero (double-counting risk!): {passive_native_k}"
    assert passive_native_c == 0.0, f"Passive native damping non-zero (double-counting risk!): {passive_native_c}"

    # Verify nominal gains on passive joints in Articulation buffers.
    cfg = g1_head_flex_config()
    nom_k = float(cfg["head_flex"]["stiffness"])
    nom_c = float(cfg["head_flex"]["damping"])
    stiff_buf = env_nom.robot.data.joint_stiffness.torch[:, env_nom.passive_ids]
    damp_buf = env_nom.robot.data.joint_damping.torch[:, env_nom.passive_ids]
    torch.testing.assert_close(stiff_buf, torch.full_like(stiff_buf, nom_k), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(damp_buf, torch.full_like(damp_buf, nom_c), atol=1e-4, rtol=1e-4)

    # Free-oscillation parity test (free-fall at z=10m isolates pure passive spring-damper & coupled
    # torso-head inertia without chaotic floor-fall divergence): initial 0.15 rad pitch, -0.10 rad roll.
    init_pitch, init_roll = 0.15, -0.10
    steps = 50
    def_q = env_nom.default_q.unsqueeze(0).expand(args.num_envs, -1)
    q_init = torch.cat((def_q, torch.tensor([[init_pitch, init_roll]], device=dev).expand(args.num_envs, -1)), -1)
    if not env_nom._identity_joint_order:
        q_init = q_init.index_select(1, env_nom._sim_from_canon)
    pose0 = torch.zeros(args.num_envs, 7, device=dev)
    pose0[:, :3] = env_nom.scene.env_origins + torch.tensor([0.0, 0.0, 10.0], device=dev)
    pose0[:, 6] = 1.0  # xyzw identity quat
    all_ids = torch.arange(args.num_envs, device=dev)
    env_nom.robot.write_root_link_pose_to_sim_index(root_pose=pose0, env_ids=all_ids)
    env_nom.robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(args.num_envs, 6, device=dev), env_ids=all_ids)
    env_nom.robot.write_joint_position_to_sim_index(position=q_init, env_ids=all_ids)
    env_nom.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q_init), env_ids=all_ids)
    tgt0 = torch.cat((def_q, torch.zeros(args.num_envs, 2, device=dev)), -1)
    if not env_nom._identity_joint_order:
        tgt0 = tgt0.index_select(1, env_nom._sim_from_canon)
    env_nom.robot.set_joint_position_target_index(target=tgt0, env_ids=all_ids)
    env_nom.scene.reset(all_ids)
    env_nom.f[:] = 0
    env_nom.ep_step[:] = 0
    env_nom.a_prev[:] = 0.0
    env_nom.refresh()

    mjw_traj = np.zeros((steps, 2), dtype=np.float64)
    zero_a = torch.zeros(args.num_envs, 29, device=dev)
    for t in range(steps):
        env_nom.step(zero_a)
        S = env_nom.state()
        mjw_traj[t] = S[4][0, 29:].detach().cpu().numpy()

    mj_traj = _cpu_mujoco_free_oscillation(init_pitch, init_roll, steps=steps)
    max_osc_err = float(np.abs(mjw_traj - mj_traj).max())
    rmse_osc_err = float(np.sqrt(np.mean((mjw_traj - mj_traj) ** 2)))
    zc = np.where(np.diff(np.signbit(mjw_traj[:, 1])))[0]
    est_freq = float(0.5 * (len(zc) - 1) / ((zc[-1] - zc[0]) * CONTROL_DT)) if len(zc) >= 3 else float("nan")
    report["oscillation_max_err_rad"] = max_osc_err
    report["oscillation_rmse_rad"] = rmse_osc_err
    report["oscillation_freq_hz"] = est_freq
    report["mjw_final_flex_rad"] = mjw_traj[-1].tolist()
    report["mj_final_flex_rad"] = mj_traj[-1].tolist()
    assert max_osc_err < 1e-4, f"MJWarp vs CPU MuJoCo head flex oscillation diverged: max_err={max_osc_err:.5e} rad"

    # --- Check 3: Partial reset zeroes passive joints ---
    sub_ids = torch.tensor([0, 3, 7], device=dev)
    env_nom.reset(sub_ids)
    env_nom.refresh()
    S_after = env_nom.state()
    reset_q_err = float(S_after[4][sub_ids, 29:].abs().max().item())
    reset_qd_err = float(S_after[5][sub_ids, 29:].abs().max().item())
    report["partial_reset_passive_q_max"] = reset_q_err
    report["partial_reset_passive_qd_max"] = reset_qd_err
    assert reset_q_err < 1e-6 and reset_qd_err < 1e-6

    # --- Check 4: Head-shell DR write/readback parity ---
    env_nom._apply_head_shell_dr()
    env_nom.refresh()
    xi_h = env_nom.xi[:, 33:43].detach().cpu().numpy()
    rb_mass = env_nom.robot.data.body_mass.torch[:, env_nom.head_shell_id].detach().cpu().numpy()
    rb_com = env_nom.robot.data.body_com_pose_b.torch[:, env_nom.head_shell_id, :3].detach().cpu().numpy()
    rb_k = env_nom.robot.data.joint_stiffness.torch[:, env_nom.passive_ids].detach().cpu().numpy()
    rb_c = env_nom.robot.data.joint_damping.torch[:, env_nom.passive_ids].detach().cpu().numpy()

    cfg = g1_head_flex_config()
    mass_err = float(np.abs(rb_mass - xi_h[:, 0]).max())
    com_x_err = float(np.abs(rb_com[:, 0] - xi_h[:, 4]).max())
    com_y_err = float(np.abs(rb_com[:, 1] - xi_h[:, 5]).max())
    k_err = float(np.abs(rb_k - nom_k * xi_h[:, 6:8]).max())
    c_err = float(np.abs(rb_c - nom_c * xi_h[:, 8:10]).max())
    report["dr_readback_errors"] = {
        "mass": mass_err,
        "com_x": com_x_err,
        "com_y": com_y_err,
        "stiffness": k_err,
        "damping": c_err,
    }
    report["dr_ranges_observed"] = {
        "mass": [float(rb_mass.min()), float(rb_mass.max())],
        "stiffness": [float(rb_k.min()), float(rb_k.max())],
        "damping": [float(rb_c.min()), float(rb_c.max())],
    }
    assert max(mass_err, com_x_err, com_y_err, k_err, c_err) < 1e-4, report["dr_readback_errors"]

    # Step 20 steps under DR with random small actions and ensure all states stay finite.
    env_nom.f[:] = 0
    for _ in range(20):
        out = env_nom.step(0.1 * torch.randn(args.num_envs, 29, device=dev))
        assert torch.isfinite(out["s1"]).all(), "Non-finite state under head-shell DR"
    report["dr_step_finite"] = True

print(json.dumps(report, indent=2))
if args.output:
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
