"""Checkpoint evaluation (paper Appendix F.1) on all motions of the library.

Each motion plays once from its first frame with friction 1.0, no domain randomization, no
observation or action noise. A motion fails if the rollout triggers the training termination.
Normalized return is the undiscounted reward sum divided by its maximum attainable value.

Run as a watcher: ``python supermimic/evaluate.py --run_dir logs/<run> --watch``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--run_dir", type=str, required=True)
parser.add_argument("--watch", action="store_true")
parser.add_argument("--ckpt", type=str, default=None, help="evaluate one checkpoint")
parser.add_argument("--record", type=str, default=None, help="save trajectories (npz) for rendering")
parser.add_argument("--motion_dir", type=str, default=None, help="motion CSV directory (overrides ckpt motion_file if explicitly given)")
parser.add_argument("--every", type=int, default=1, help="evaluate every n-th checkpoint")
parser.add_argument("--robot", choices=["g1", "h180", "g1_head_flex"], default=None)
parser.add_argument("--motion_file", default=None)
parser.add_argument("--out_json", type=str, default=None, help="optional output path for final_eval JSON (single-ckpt mode)")
add_launcher_args(parser)
args = parser.parse_args()

import numpy as np
import torch

import supermimic.networks as networks
from supermimic.env import TrackingSim, make_sim
from supermimic.kinematics import G1Kinematics
from supermimic.mdp import MAX_STEP_REWARD, OBS_DIM, MDP
from supermimic.motion import ACTOR_GOAL_DIM, MotionLib
from supermimic.networks import Policy
from supermimic.robot import default_joint_pos_list

torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda:0"
if args.ckpt:
    _meta = torch.load(args.ckpt, map_location="cpu")["args"]
else:
    with open(os.path.join(args.run_dir, "args.json")) as _f:
        _meta = json.load(_f)
_saved_robot = _meta.get("robot", "g1")
if args.robot is not None and args.robot != _saved_robot:
    raise ValueError("Checkpoint robot does not match --robot")
args.robot = _saved_robot
if args.motion_file is None and args.motion_dir is None:
    args.motion_file = _meta.get("motion_file")
if args.motion_dir is None:
    args.motion_dir = os.path.join(REPO, "data", "lafan1_g1")
_heading_mode = _meta.get("heading_mode", "pelvis_x")
_decoupled_goal = bool(_meta.get("decoupled_goal", False))
_heading_inv_rew = bool(_meta.get("heading_invariant_reward", _decoupled_goal))
kin = G1Kinematics(dev, robot=args.robot)
motion = (
    MotionLib.from_file(args.motion_file, kin, dev, heading_mode=_heading_mode, decoupled_goal=_decoupled_goal)
    if args.motion_file
    else MotionLib.from_dir(args.motion_dir, kin, dev, heading_mode=_heading_mode, decoupled_goal=_decoupled_goal)
)
mdp = MDP(
    kin,
    motion,
    torch.tensor(default_joint_pos_list(args.robot), device=dev),
    heading_mode=_heading_mode,
    heading_invariant_reward=_heading_inv_rew,
)
C = len(motion.names)


@torch.no_grad()
def evaluate(env: TrackingSim, ck: dict, record: str | None = None) -> dict:
    a_ = ck["args"]
    if a_.get("robot", "g1") != args.robot:
        raise ValueError("Checkpoint robot mismatch")
    Hh = a_["hist"]
    z_dim = int(a_.get("z_dim", 32))
    latent_mode = a_.get("latent_mode", "tanh")
    ck_heading_mode = a_.get("heading_mode", "pelvis_x")
    ck_decoupled_goal = bool(a_.get("decoupled_goal", False))
    ck_heading_inv_rew = bool(a_.get("heading_invariant_reward", ck_decoupled_goal))
    motion.heading_mode = ck_heading_mode
    motion.decoupled_goal = ck_decoupled_goal
    mdp.heading_mode = ck_heading_mode
    mdp.heading_invariant_reward = ck_heading_inv_rew
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=Hh, z_dim=z_dim, latent_mode=latent_mode).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    ids = torch.arange(C, device=dev)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(ids, motion.clip_start.clone())
    clip_end = motion.clip_end.clone()
    ret = torch.zeros(C, device=dev)
    steps = torch.zeros(C, device=dev)
    hist = None
    traj = {"root_p": [], "root_quat": [], "q": [], "f": [], "alive": []}
    if env.num_passive > 0:
        traj["q_flex"] = []
        max_flex_pitch = torch.zeros(C, device=dev)
        max_flex_roll = torch.zeros(C, device=dev)
        max_flex_norm = torch.zeros(C, device=dev)
    while not bool(env.done_eval.all()):
        S = env.state()
        o = mdp.obs(S, env.a_prev, env.xi)
        hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
        a = pi(hist, motion.goal(env.f, S[0], S[1])[0])
        alive = ~env.done_eval.clone()
        if env.num_passive > 0:
            qf = S[4][:, 29:]
            max_flex_pitch = torch.maximum(max_flex_pitch, torch.where(alive, qf[:, 0].abs(), 0.0))
            max_flex_roll = torch.maximum(max_flex_roll, torch.where(alive, qf[:, 1].abs(), 0.0))
            max_flex_norm = torch.maximum(max_flex_norm, torch.where(alive, qf.norm(dim=-1), 0.0))
        if record:
            from supermimic.rotations import mat_to_quat

            traj["root_p"].append(S[0].cpu()), traj["root_quat"].append(mat_to_quat(S[1]).cpu())
            traj["q"].append(S[4][:, :29].cpu()), traj["f"].append(env.f.cpu()), traj["alive"].append(alive.cpu())
            if env.num_passive > 0:
                traj["q_flex"].append(S[4][:, 29:].cpu())
        out = env.step(a)
        ret += torch.where(alive, out["r"], 0.0)
        steps += alive.float()
        env.f = torch.minimum(env.f, clip_end - 1)  # finished clips keep stepping; keep f+1 in range
    norm = ret / ((motion.clip_len - 1).float() * MAX_STEP_REWARD)
    res = {
        "norm_return": norm.mean().item(),
        "norm_return_framew": (ret.sum() / ((motion.clip_len - 1).sum() * MAX_STEP_REWARD)).item(),
        "n_failed": int(env.failed_eval.sum().item()),
        "failed": [motion.names[i] for i in env.failed_eval.nonzero().flatten().tolist()],
        "per_clip": {motion.names[i]: round(norm[i].item(), 4) for i in range(C)},
    }
    if env.num_passive > 0:
        rad2deg = 180.0 / float(np.pi)
        res["head_flex_deg"] = {
            "max_pitch_mean": round(float(max_flex_pitch.mean().item()) * rad2deg, 3),
            "max_roll_mean": round(float(max_flex_roll.mean().item()) * rad2deg, 3),
            "max_deflection_mean": round(float(max_flex_norm.mean().item()) * rad2deg, 3),
            "max_deflection_max": round(float(max_flex_norm.max().item()) * rad2deg, 3),
            "per_clip_max_deg": {motion.names[i]: round(float(max_flex_norm[i].item()) * rad2deg, 3) for i in range(C)},
        }
    if record:
        np.savez_compressed(record, names=np.array(motion.names), **{k: torch.stack(v).numpy() for k, v in traj.items()},
                            ref_root_p=motion.root_p.cpu().numpy(), ref_root_R=motion.root_R.cpu().numpy(), ref_q=motion.q.cpu().numpy(),
                            clip_start=motion.clip_start.cpu().numpy(), clip_len=motion.clip_len.cpu().numpy())  # fmt: skip
    return res


sim_cfg = make_sim(dev, args)
with launch_simulation(sim_cfg, args):
    env = TrackingSim(sim_cfg, C, motion, mdp, eval_mode=True)
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location=dev)
        res = evaluate(env, ck, args.record)
        print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=1))
        out_json = args.out_json or os.path.join(args.run_dir, "final_eval.json")
        json.dump(res, open(out_json, "w"), indent=2)
        sys.exit(0)
    out_csv = os.path.join(args.run_dir, "eval.csv")
    done = set()
    if os.path.exists(out_csv):
        done = {int(l.split(",")[0]) for l in open(out_csv).read().strip().splitlines()[1:]}
    else:
        open(out_csv, "w").write("iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed\n")
    while True:
        ckpts = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))
        todo = [c for c in ckpts if int(os.path.basename(c)[5:11]) not in done]
        todo = [c for c in todo if (int(os.path.basename(c)[5:11]) // 2000) % args.every == 0]
        for c in todo:
            it = int(os.path.basename(c)[5:11])
            ck = torch.load(c, map_location=dev)
            t0 = time.time()
            res = evaluate(env, ck)
            line = f"{it},{ck['wall_time'] / 3600:.4f},{ck['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{res['norm_return']:.4f},{res['norm_return_framew']:.4f},{res['n_failed']},{'|'.join(res['failed'])}\n"
            open(out_csv, "a").write(line)
            json.dump(res, open(c.replace(".pt", "_eval.json"), "w"), indent=1)
            print(f"[eval] it {it} ({ck['wall_time'] / 3600:.2f} h): norm return {res['norm_return']:.4f}, failed {res['n_failed']}/{C} ({time.time() - t0:.0f}s)", flush=True)
            done.add(it)
        if not args.watch:
            break
        time.sleep(60)
