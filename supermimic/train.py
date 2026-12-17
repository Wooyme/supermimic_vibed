"""SuperMimic training (Algorithm A.1): collect -> fit world model -> BPTT policy + critic update."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--max_train_seconds", type=float, default=0)
parser.add_argument("--ckpt_seconds", type=float, default=900)
parser.add_argument("--no_compile", action="store_true")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--iterations", type=int, default=320_000)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--hist", type=int, default=10)
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=10)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--pi_batch", type=int, default=4096)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--no_critic", action="store_true")
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--wm_only_iters", type=int, default=500, help="world-model-only iterations at the start")
parser.add_argument("--lr_decay_iters", type=int, default=250_000)
parser.add_argument("--ckpt_every", type=int, default=2000)
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--motion_dir", type=str, default=os.path.join(REPO, "data", "lafan1_g1"))
parser.add_argument("--log_dir", type=str, default=os.path.join(REPO, "logs", "run"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--init_from", type=str, default=None,
                    help="warm-start wm/pi/critic weights from a checkpoint (Stage-2 fine-tune; resets iteration/optimizers)")
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "muon"],
                    help="muon: Muon on hidden Linear weights, Adam on the rest")
parser.add_argument("--robot", choices=["g1", "h180", "g1_head_flex"], default="g1")
parser.add_argument("--no_head_shell_dr", action="store_true",
                    help="disable per-env head-shell inertia and flex-gain DR for g1_head_flex")
parser.add_argument("--motion_file", default=None)
parser.add_argument("--z_dim", type=int, default=32)
parser.add_argument("--latent_mode", choices=["tanh", "sphere"], default="tanh")
parser.add_argument("--heading_mode", choices=["pelvis_x", "pelvis_y"], default="pelvis_x")
parser.add_argument("--decoupled_goal", action="store_true")
parser.add_argument("--heading_invariant_reward", action="store_true",
                    help="heading- and xy-invariant tracking reward/critic (auto-enabled by --decoupled_goal)")
parser.add_argument("--z_noise_cos", type=float, default=0.0,
                    help="max cosine distance d_max for uniform spherical tangent noise during policy imagination")
parser.add_argument("--z_noise_warmup_iters", type=int, default=2000,
                    help="linearly ramp spherical z noise from 0 to z_noise_cos after wm_only_iters")
parser.add_argument("--z_unif_weight", type=float, default=0.0,
                    help="weight for Wang-Isola spherical uniformity loss on policy latent")
parser.add_argument("--z_hold_choices", type=str, default="1",
                    help="comma-separated positive ZOH latent hold intervals, e.g. '1', '1,4', '1,2,4', '4'")
# ---------------- Route 1: Latent Mixup + Differentiable AMP ----------------
parser.add_argument("--mix_frac", type=float, default=0.0,
                    help="fraction of imagined policy batch used for SLERP/prior latent mixup (e.g. 0.30)")
parser.add_argument("--mix_mode_probs", type=str, default="0.4,0.4,0.2",
                    help="comma-separated weights for (slerp_blend, slerp_transition, prior_random)")
parser.add_argument("--sim_mix_frac", type=float, default=0.0,
                    help="fraction of real simulator envs executing SLERP/transition/prior rollouts (e.g. 0.10)")
parser.add_argument("--amp_weight", type=float, default=1.0,
                    help="AMP style reward weight on latent-mixup imagined rollouts")
parser.add_argument("--track_amp_weight", type=float, default=0.0,
                    help="optional AMP style reward weight on tracking imagined rollouts")
parser.add_argument("--mix_alive_weight", type=float, default=0.5,
                    help="positive survival bonus weight on latent-mixup imagined rollouts")
parser.add_argument("--mix_semantic_mode", choices=["none", "blend", "soft_either"], default="blend",
                    help="anti-collapse semantic guidance mode on SLERP mixup rollouts")
parser.add_argument("--mix_semantic_weight", type=float, default=0.5,
                    help="weight of semantic guidance reward on SLERP mixup rollouts")
parser.add_argument("--mix_min_height", type=float, default=0.10,
                    help="reference-free physical safety floor height (m) for mixup rollouts")
parser.add_argument("--mix_grad_to_enc", action="store_true",
                    help="allow mixup BPTT gradients to flow into pi.enc (default False: detach z_mix, update decoder only)")
parser.add_argument("--no_mix_critic", action="store_true",
                    help="disable reference-free MixCritic bootstrap on latent-mixup rollouts")
parser.add_argument("--amp_lr", type=float, default=1e-4, help="learning rate for AMP discriminator")
parser.add_argument("--amp_batch", type=int, default=4096, help="batch size per AMP discriminator update")
parser.add_argument("--amp_steps", type=int, default=2, help="AMP discriminator gradient steps per iteration")
parser.add_argument("--amp_gp_weight", type=float, default=5.0, help="R1 gradient penalty weight for AMP discriminator")
parser.add_argument("--amp_logit_reg", type=float, default=0.01, help="last-layer L2 weight reg for AMP discriminator")
parser.add_argument("--amp_warmup_iters", type=int, default=500,
                    help="iterations to train AMP discriminator before enabling AMP/mixup gradients on policy")
# ---------------- Route 1-v2: Goal-Reaching Transition & Balanced AMP/Reset Sampling ----------------
parser.add_argument("--reset_amp", action="store_true",
                    help="with --init_from, skip loading amp_disc/mix_critic/trans_critic so a fresh discriminator trains from scratch")
parser.add_argument("--trans_goal_reaching", action="store_true",
                    help="use wide-capture goal-reaching reward directly toward target f_b on transition rollouts")
parser.add_argument("--trans_amp_weight", type=float, default=None,
                    help="AMP style reward weight on transition rollouts (defaults to --amp_weight)")
parser.add_argument("--trans_alive_weight", type=float, default=None,
                    help="survival bonus weight on transition rollouts (defaults to --mix_alive_weight)")
parser.add_argument("--trans_semantic_weight", type=float, default=None,
                    help="goal-reaching semantic weight on transition rollouts (defaults to --mix_semantic_weight)")
parser.add_argument("--mix_hard_switch_prob", type=float, default=0.0,
                    help="fraction of transition rollouts using fast/hard switch (t0=0, ramp_len in [0, 6])")
parser.add_argument("--mix_cross_height_prob", type=float, default=0.0,
                    help="probability of stratified cross-height pairing (low <-> high) in transition & sim_mix rollouts")
parser.add_argument("--mix_low_height", type=float, default=0.50,
                    help="pelvis height threshold (m) defining low/kneeling/floor postures for cross-height pairing")
parser.add_argument("--mix_high_height", type=float, default=0.65,
                    help="pelvis height threshold (m) defining upright/walking postures for cross-height pairing")
parser.add_argument("--amp_slal_weight", type=float, default=1.0,
                    help="sampling weight for SLAL (slal*) frames in AMP real transitions (e.g. 0.0 or 0.05)")
parser.add_argument("--amp_getup_weight", type=float, default=1.0,
                    help="sampling weight for non-SLAL get-up (*getup*) frames in AMP real transitions (e.g. 1.5)")
parser.add_argument("--slal_bin_weight", type=float, default=1.0,
                    help="reset bin prior weight for SLAL (slal*) clips in TrackingSim (e.g. 0.35)")
# ---------------- Route 1-v3: Soft-Contact / Low-Impact Regularization ----------------
parser.add_argument("--mix_impact_weight", type=float, default=0.0,
                    help="near-ground support slam velocity + contact rebound acceleration penalty weight on mixup rollouts")
parser.add_argument("--mix_nonfoot_impact_scale", type=float, default=2.0,
                    help="multiplier for non-foot tracked bodies (wrists/elbows/knees/torso/pelvis) in mix_impact_weight")
parser.add_argument("--mix_grf_weight", type=float, default=0.0,
                    help="net GRF (root acceleration excess) + ballistic vertical speed limiter weight on mixup rollouts")
parser.add_argument("--mix_effort_weight", type=float, default=0.0,
                    help="analytical PD torque saturation + joint acceleration excess penalty weight on mixup rollouts")
parser.add_argument("--mix_impact_cap", type=float, default=1.5,
                    help="smooth tanh upper cap (pre-dt) on total mix_impact_grf_penalty to prevent early-termination exploits")
parser.add_argument("--mix_action_rate_scale", type=float, default=1.0,
                    help="multiplier on w_action_rate specifically for mixup/transition rollouts (default 1.0)")
parser.add_argument("--trans_alpha_gate", action="store_true",
                    help="blend transition goal-reaching reward with mix_semantic_reward via alpha_seq so ramps do not rush")
add_launcher_args(parser)
args = parser.parse_args()
if args.decoupled_goal:
    args.heading_invariant_reward = True
if args.resume and args.init_from:
    raise ValueError("Cannot combine --resume and --init_from")
if args.z_noise_cos < 0.0 or args.z_noise_cos > 2.0:
    raise ValueError(f"--z_noise_cos must be in [0, 2], got {args.z_noise_cos}")
if args.z_noise_cos > 0.0 and args.latent_mode != "sphere":
    raise ValueError("--z_noise_cos > 0 requires --latent_mode sphere")
if args.z_unif_weight < 0.0:
    raise ValueError(f"--z_unif_weight must be >= 0, got {args.z_unif_weight}")
if args.z_unif_weight > 0.0 and args.latent_mode != "sphere":
    raise ValueError("--z_unif_weight > 0 requires --latent_mode sphere")
if not (0.0 <= args.mix_frac < 1.0):
    raise ValueError(f"--mix_frac must be in [0, 1), got {args.mix_frac}")
if not (0.0 <= args.sim_mix_frac < 1.0):
    raise ValueError(f"--sim_mix_frac must be in [0, 1), got {args.sim_mix_frac}")
if (args.mix_frac > 0.0 or args.sim_mix_frac > 0.0) and (args.latent_mode != "sphere" or not args.decoupled_goal):
    raise ValueError("--mix_frac > 0 and --sim_mix_frac > 0 require --latent_mode sphere --decoupled_goal")
_raw_mix_probs = [float(tok.strip()) for tok in args.mix_mode_probs.split(",") if tok.strip()]
if len(_raw_mix_probs) != 3 or any(p < 0.0 for p in _raw_mix_probs) or sum(_raw_mix_probs) <= 0.0:
    raise ValueError(f"Invalid --mix_mode_probs: {args.mix_mode_probs!r}; expected 3 non-negative floats")
_mix_prob_sum = sum(_raw_mix_probs)
mix_mode_probs = tuple(p / _mix_prob_sum for p in _raw_mix_probs)
if not (0.0 <= args.mix_hard_switch_prob <= 1.0):
    raise ValueError(f"--mix_hard_switch_prob must be in [0, 1], got {args.mix_hard_switch_prob}")
if not (0.0 <= args.mix_cross_height_prob <= 1.0):
    raise ValueError(f"--mix_cross_height_prob must be in [0, 1], got {args.mix_cross_height_prob}")
if args.amp_slal_weight < 0.0 or args.amp_getup_weight < 0.0 or args.slal_bin_weight < 0.0:
    raise ValueError("--amp_slal_weight, --amp_getup_weight, and --slal_bin_weight must be >= 0")
if (
    args.mix_impact_weight < 0.0
    or args.mix_grf_weight < 0.0
    or args.mix_effort_weight < 0.0
    or args.mix_nonfoot_impact_scale < 0.0
    or args.mix_impact_cap < 0.0
    or args.mix_action_rate_scale < 0.0
):
    raise ValueError("Impact/GRF/effort regularization weights, scales, and cap must be >= 0")
_use_impact_reg = (args.mix_impact_weight > 0.0) or (args.mix_grf_weight > 0.0) or (args.mix_effort_weight > 0.0)
trans_amp_weight = args.amp_weight if args.trans_amp_weight is None else float(args.trans_amp_weight)
trans_alive_weight = args.mix_alive_weight if args.trans_alive_weight is None else float(args.trans_alive_weight)
trans_semantic_weight = args.mix_semantic_weight if args.trans_semantic_weight is None else float(args.trans_semantic_weight)
args.trans_amp_weight = trans_amp_weight
args.trans_alive_weight = trans_alive_weight
args.trans_semantic_weight = trans_semantic_weight

import torch
import torch.nn as nn

from supermimic.buffer import ReplayBuffer
from supermimic.env import TrackingSim, make_sim
from supermimic.kinematics import G1Kinematics
from supermimic.mdp import (
    AMP_TRANS_DIM,
    MAX_STEP_REWARD,
    MDP,
    NUM_J,
    OBS_DIM,
    amp_transition_features,
    critic_in_dim,
    mix_critic_in_dim,
    normalize_xi,
    unflatten_state,
)
from supermimic.motion import ACTOR_GOAL_DIM, CONTROL_DT, WM_GOAL_DIM, MotionLib
import supermimic.networks as networks
from supermimic.networks import (
    AMPDiscriminator,
    Critic,
    MixCritic,
    Policy,
    WorldModel,
    parse_z_hold_choices,
    perturb_sphere_geodesic,
    sample_sphere_prior,
    sample_zoh_refresh_mask,
    sphere_slerp,
    spherical_uniformity_loss,
    z_noise_cos_at,
)
from supermimic.robot import (
    default_joint_pos_list,
    g1_head_flex_config,
    has_head_shell_dr,
    passive_joint_names,
    robot_state_dim,
    robot_xi_dim,
)

z_hold_choices = parse_z_hold_choices(args.z_hold_choices)
_use_zoh = z_hold_choices != (1,)
_use_z_noise = args.latent_mode == "sphere" and args.z_noise_cos > 0.0
_use_mix = args.mix_frac > 0.0
_use_amp = _use_mix or args.track_amp_weight > 0.0
_use_mix_critic = _use_mix and (not args.no_critic) and (not args.no_mix_critic)
_use_trans_critic = _use_mix_critic and (
    args.trans_goal_reaching
    or (trans_amp_weight != args.amp_weight)
    or (trans_alive_weight != args.mix_alive_weight)
    or (trans_semantic_weight != args.mix_semantic_weight)
)
_log_mix_cols = _use_amp or args.sim_mix_frac > 0.0
B_mix = min(args.pi_batch - 1, max(1, int(round(args.pi_batch * args.mix_frac)))) if _use_mix else 0
B_track = args.pi_batch - B_mix
num_passive = len(passive_joint_names(args.robot))
state_dim = robot_state_dim(args.robot)
xi_dim = robot_xi_dim(args.robot)
randomize_head_shell = has_head_shell_dr(args.robot) and not args.no_head_shell_dr
head_flex_manifest_sha256 = (
    g1_head_flex_config()["provenance"]["bfm_head_flex_manifest_sha256"] if args.robot == "g1_head_flex" else None
)
args.num_passive_joints = num_passive
args.state_dim = state_dim
args.xi_dim = xi_dim
args.randomize_head_shell = randomize_head_shell
if head_flex_manifest_sha256 is not None:
    args.head_flex_manifest_sha256 = head_flex_manifest_sha256

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
dev = "cuda:0"
os.makedirs(args.log_dir, exist_ok=True)
json.dump(vars(args), open(os.path.join(args.log_dir, "args.json"), "w"), indent=2)

kin = G1Kinematics(dev, robot=args.robot)
motion = (
    MotionLib.from_file(args.motion_file, kin, dev, heading_mode=args.heading_mode, decoupled_goal=args.decoupled_goal)
    if args.motion_file
    else MotionLib.from_dir(args.motion_dir, kin, dev, heading_mode=args.heading_mode, decoupled_goal=args.decoupled_goal)
)
if args.amp_slal_weight != 1.0 or args.amp_getup_weight != 1.0:
    amp_w_info = motion.set_amp_sampling_weights(slal_weight=args.amp_slal_weight, getup_weight=args.amp_getup_weight)
    print(
        f"[amp_sampling] slal_w={args.amp_slal_weight} getup_w={args.amp_getup_weight} -> "
        f"slal={100.0 * amp_w_info['slal_frac']:.1f}% getup={100.0 * amp_w_info['getup_frac']:.1f}% "
        f"other={100.0 * amp_w_info['other_frac']:.1f}%",
        flush=True,
    )
mdp = MDP(
    kin,
    motion,
    torch.tensor(default_joint_pos_list(args.robot), device=dev),
    heading_mode=args.heading_mode,
    heading_invariant_reward=args.heading_invariant_reward,
)
Hh, HZ = args.hist, args.horizon
CRITIC_IN = critic_in_dim(num_passive=num_passive, xi_dim=xi_dim, wm_goal_dim=WM_GOAL_DIM)
V_MAX = MAX_STEP_REWARD / (1 - args.gamma)
V_MIX_MAX = (args.amp_weight + args.mix_alive_weight + args.mix_semantic_weight) * CONTROL_DT / (1 - args.gamma)
V_TRANS_MAX = (trans_amp_weight + trans_alive_weight + trans_semantic_weight) * CONTROL_DT / (1 - args.gamma)

wm = WorldModel(heading_mode=args.heading_mode, num_passive=num_passive, xi_dim=xi_dim).to(dev)
pi = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=Hh, z_dim=args.z_dim, latent_mode=args.latent_mode).to(dev)
critic = Critic(CRITIC_IN).to(dev)
amp_disc = AMPDiscriminator(AMP_TRANS_DIM).to(dev) if _use_amp else None
mix_critic = MixCritic(mix_critic_in_dim(num_passive=num_passive, xi_dim=xi_dim, z_dim=args.z_dim)).to(dev) if _use_mix_critic else None
trans_critic = MixCritic(mix_critic_in_dim(num_passive=num_passive, xi_dim=xi_dim, z_dim=args.z_dim)).to(dev) if _use_trans_critic else None


def build_optimizers(module: nn.Module, betas=(0.9, 0.999)) -> list[torch.optim.Optimizer]:
    """Adam; with --optimizer muon, Muon on the hidden Linear weights of each MLP and Adam on the rest."""
    if args.optimizer == "adam":
        return [torch.optim.Adam(module.parameters(), lr=args.lr, betas=betas)]
    hidden = [lin.weight for seq in module.modules() if isinstance(seq, nn.Sequential)
              for lin in [m for m in seq if isinstance(m, nn.Linear)][1:-1]]  # fmt: skip
    ids = {id(p) for p in hidden}
    rest = [p for p in module.parameters() if id(p) not in ids]
    return [torch.optim.Adam(rest, lr=args.lr, betas=betas), torch.optim.Muon(hidden, lr=args.lr, adjust_lr_fn="match_rms_adamw")]


def opt_step(opts, loss, params, max_norm, clip_value=0.0):
    params = list(params)  # a generator would be exhausted by the first clip
    for o in opts:
        o.zero_grad(set_to_none=True)
    loss.backward()
    gn = nn.utils.clip_grad_norm_(params, max_norm)
    if clip_value > 0:
        nn.utils.clip_grad_value_(params, clip_value)
    if torch.isfinite(gn):
        for o in opts:
            o.step()
    return gn


opt_wm = build_optimizers(wm)
opt_pi = build_optimizers(pi, betas=(0.9, 0.95))
opt_v = build_optimizers(critic)
opt_amp = [torch.optim.Adam(amp_disc.parameters(), lr=args.amp_lr, betas=(0.9, 0.999))] if amp_disc is not None else []
opt_mix_v = build_optimizers(mix_critic) if mix_critic is not None else []
opt_trans_v = build_optimizers(trans_critic) if trans_critic is not None else []


def _check_ckpt_compat(ck_a: dict, label: str):
    if ck_a.get("robot", "g1") != args.robot:
        raise ValueError(f"{label} checkpoint robot mismatch")
    if int(ck_a.get("num_passive_joints", 0)) != num_passive or int(ck_a.get("xi_dim", 33)) != xi_dim:
        raise ValueError(f"{label} checkpoint state/xi dimension mismatch")
    if head_flex_manifest_sha256 is not None and ck_a.get("head_flex_manifest_sha256") != head_flex_manifest_sha256:
        raise ValueError(f"{label} checkpoint head_flex_manifest_sha256 mismatch")
    if ck_a.get("z_dim", 32) != args.z_dim or ck_a.get("latent_mode", "tanh") != args.latent_mode:
        raise ValueError(f"{label} checkpoint latent architecture mismatch")
    if ck_a.get("heading_mode", "pelvis_x") != args.heading_mode or bool(ck_a.get("decoupled_goal", False)) != args.decoupled_goal:
        raise ValueError(f"{label} checkpoint heading_mode/decoupled_goal mismatch")


start_it, wall_offset, sim_steps = 0, 0.0, 0
if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    _check_ckpt_compat(ck["args"], "Resume")
    wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck["pi"]), critic.load_state_dict(ck["critic"])
    for opts, key in ((opt_wm, "opt_wm"), (opt_pi, "opt_pi"), (opt_v, "opt_v")):
        for o, sd in zip(opts, ck[key]):
            o.load_state_dict(sd)
    if amp_disc is not None and "amp_disc" in ck:
        amp_disc.load_state_dict(ck["amp_disc"])
        if "opt_amp" in ck:
            for o, sd in zip(opt_amp, ck["opt_amp"]):
                o.load_state_dict(sd)
    if mix_critic is not None and "mix_critic" in ck:
        mix_critic.load_state_dict(ck["mix_critic"])
        if "opt_mix_v" in ck:
            for o, sd in zip(opt_mix_v, ck["opt_mix_v"]):
                o.load_state_dict(sd)
    if trans_critic is not None and "trans_critic" in ck:
        trans_critic.load_state_dict(ck["trans_critic"])
        if "opt_trans_v" in ck:
            for o, sd in zip(opt_trans_v, ck["opt_trans_v"]):
                o.load_state_dict(sd)
    start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
elif args.init_from:
    ck = torch.load(args.init_from, map_location=dev)
    _check_ckpt_compat(ck["args"], "Init-from")
    wm.load_state_dict(ck["wm"])
    pi.load_state_dict(ck["pi"])
    if "critic" in ck:
        critic.load_state_dict(ck["critic"])
    if not args.reset_amp:
        if amp_disc is not None and "amp_disc" in ck:
            amp_disc.load_state_dict(ck["amp_disc"])
        if mix_critic is not None and "mix_critic" in ck:
            mix_critic.load_state_dict(ck["mix_critic"])
        if trans_critic is not None and "trans_critic" in ck:
            trans_critic.load_state_dict(ck["trans_critic"])
    reset_tag = " (fresh amp_disc/mix_critic)" if args.reset_amp else ""
    print(f"[init_from] Loaded weights from {args.init_from} (src iter={ck.get('iteration', '?')}){reset_tag}", flush=True)


def _wm_rollout(s, a, xi):
    S = unflatten_state(s[:, 0], num_passive=num_passive)
    preds = []
    for j in range(args.wm_window):
        S = wm.step(S, a[:, j], normalize_xi(xi[:, j]))
        preds.append(S)
    return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))  # (B, k, ...)


def _wm_err(S_hat, s1, mask):
    e = wm.weighted_sq_error(S_hat, unflatten_state(s1, num_passive=num_passive)).mean(-1)  # (B, k), Bryson-weighted
    return (e * mask).sum() / mask.sum().clamp(min=1), e[:, -1]


_always_refresh = torch.ones(args.pi_batch, 1, dtype=torch.bool, device=dev)
_always_refresh_tr = torch.ones(B_track, 1, dtype=torch.bool, device=dev)


def _imag_step(S, o_hist, f, xi, xi_n, g, z_prev, refresh_t, noise_cos_t):
    z_new = pi.encode(g)
    if _use_z_noise:
        z_new = perturb_sphere_geodesic(z_new, noise_cos_t, mode="uniform")
    z = torch.where(refresh_t, z_new, z_prev) if _use_zoh else z_new
    a = pi.decode(o_hist, z)
    S1 = wm.step(S, a, xi_n)
    f1 = f + 1
    o1 = mdp.add_noise(mdp.obs(S1, a, xi))
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    g1, gw1 = motion.goal(f1, S1[0], S1[1])  # carries gradient through S1 in legacy mode
    return S1, a, o_hist, f1, g1, gw1, z


def _imag_step_mixed(S, o_hist, f_tr, xi, xi_n, g_tr, z_tr_prev, refresh_tr_t, noise_cos_t, z_mix_t):
    z_tr_new = pi.encode(g_tr)
    if _use_z_noise:
        z_tr_new = perturb_sphere_geodesic(z_tr_new, noise_cos_t, mode="uniform")
    z_tr = torch.where(refresh_tr_t, z_tr_new, z_tr_prev) if _use_zoh else z_tr_new
    z = torch.cat((z_tr, z_mix_t), dim=0)
    a = pi.decode(o_hist, z)
    S1 = wm.step(S, a, xi_n)
    f1_tr = f_tr + 1
    o1 = mdp.add_noise(mdp.obs(S1, a, xi))
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    g1_tr, gw1_tr = motion.goal(f1_tr, S1[0][:B_track], S1[1][:B_track])
    return S1, a, o_hist, f1_tr, g1_tr, gw1_tr, z_tr


def _reward_term(S, f, a, a_prev):
    return mdp.reward(S, f, a, a_prev), mdp.soft_termination(S, f)


def _critic_input(S, f, xi_n, gw):
    return mdp.critic_features(S, f, xi_n, gw)


def _mix_critic_input(S, xi_n, z):
    return mdp.mix_critic_features(S, xi_n, z)


wm_rollout = torch.compile(_wm_rollout, disable=args.no_compile)
wm_err = torch.compile(_wm_err, disable=args.no_compile)
imag_step = torch.compile(_imag_step, disable=args.no_compile)
imag_step_mixed = torch.compile(_imag_step_mixed, disable=args.no_compile)
reward_term = torch.compile(_reward_term, disable=args.no_compile)
critic_input_c = torch.compile(_critic_input, disable=args.no_compile)
mix_critic_input_c = torch.compile(_mix_critic_input, disable=args.no_compile)


def lr_at(it: int) -> float:
    if it >= args.lr_decay_iters:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


# ------------------------------------------------------------------------------------------------
def wm_update():
    w = buffer.sample_windows(args.wm_batch, args.wm_window)
    S_hat = wm_rollout(w["s"], w["a"], w["xi"])
    loss, e_last = wm_err(S_hat, w["s1"], w["mask"])
    opt_step(opt_wm, loss, wm.parameters(), 1.0)
    m = w["mask"][:, -1]
    return loss.detach(), (e_last.detach() * m).sum() / m.sum().clamp(min=1)


def _buffer_amp_transitions(n: int) -> torch.Tensor:
    with torch.no_grad():
        tr = buffer.sample_transitions(n)
        S0 = unflatten_state(tr["s"], num_passive=num_passive)
        S1 = unflatten_state(tr["s1"], num_passive=num_passive)
        bp0 = kin.forward(S0[0], S0[1], S0[2], S0[3], S0[4][..., :NUM_J], S0[5][..., :NUM_J])[0]
        bp1 = kin.forward(S1[0], S1[1], S1[2], S1[3], S1[4][..., :NUM_J], S1[5][..., :NUM_J])[0]
        return amp_transition_features(S0, bp0, S1, bp1, heading_mode=args.heading_mode)


def amp_update(imag_fake_trans: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if amp_disc is None or buffer.size < 2:
        z0 = torch.zeros((), device=dev)
        return z0, z0, z0, z0
    loss_acc = torch.zeros((), device=dev)
    d_real_acc = torch.zeros((), device=dev)
    d_fake_acc = torch.zeros((), device=dev)
    gp_acc = torch.zeros((), device=dev)
    n_imag = 0 if imag_fake_trans is None else imag_fake_trans.shape[0]
    for _ in range(args.amp_steps):
        x_real = motion.sample_amp_transitions(args.amp_batch)
        if n_imag > 0:
            n_from_imag = args.amp_batch // 2
            n_from_buf = args.amp_batch - n_from_imag
            idx = torch.randint(0, n_imag, (n_from_imag,), device=dev)
            x_fake = torch.cat((imag_fake_trans[idx], _buffer_amp_transitions(n_from_buf)), dim=0)
        else:
            x_fake = _buffer_amp_transitions(args.amp_batch)
        amp_disc.in_norm.update(torch.cat((x_real, x_fake), dim=0))
        loss, st = amp_disc.compute_loss(x_real, x_fake, gp_weight=args.amp_gp_weight, logit_reg=args.amp_logit_reg)
        opt_step(opt_amp, loss, amp_disc.parameters(), 1.0)
        loss_acc += loss.detach()
        d_real_acc += st["d_real"]
        d_fake_acc += st["d_fake"]
        gp_acc += st["gp"]
    inv = 1.0 / max(args.amp_steps, 1)
    return loss_acc * inv, d_real_acc * inv, d_fake_acc * inv, gp_acc * inv


def sample_valid_starts(B: int):
    starts, hists, n = [], [], 0
    while n < B:
        s, h = buffer.sample_starts(2 * B, Hh)
        f = s["f"]
        ok = (~s["is_mix"]) & (f + HZ <= motion.clip_end[motion.clip_id[f]])
        idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
        starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
        n += len(idx)
    cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
    return cat(starts), cat(hists)


def build_mixup_plan(
    f_a0: torch.Tensor,
    S0_mx,
    refresh_mix: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Vectorized SLERP-blend / SLERP-transition / sphere-prior latent schedule for ``B_mix`` rollouts."""
    bm = f_a0.shape[0]
    p_blend, p_trans, _ = mix_mode_probs
    u_mode = torch.rand(bm, device=dev)
    is_blend = u_mode < p_blend
    is_trans = (u_mode >= p_blend) & (u_mode < p_blend + p_trans)
    is_prior = u_mode >= (p_blend + p_trans)
    is_slerp = ~is_prior

    f_b_unif = motion.sample_valid_horizon_frames(bm, HZ, exclude_clip=motion.clip_id[f_a0])
    if args.mix_cross_height_prob > 0.0:
        f_b_cross = motion.sample_cross_height_horizon_frames(
            bm,
            HZ,
            source_pz=S0_mx[0][..., 2],
            low_height=args.mix_low_height,
            high_height=args.mix_high_height,
            cross_prob=args.mix_cross_height_prob,
            exclude_clip=motion.clip_id[f_a0],
        )
        f_b0 = torch.where(is_trans, f_b_cross, f_b_unif)
    else:
        f_b0 = f_b_unif

    steps = torch.arange(HZ, device=dev)
    ts = steps.float().unsqueeze(1)  # (HZ, 1)
    alpha_blend = (0.15 + 0.70 * torch.rand(1, bm, device=dev)).expand(HZ, bm)
    t0 = torch.randint(0, max(1, HZ // 4), (1, bm), device=dev).float()
    ramp_lo = max(2, HZ // 4)
    ramp_hi = max(ramp_lo + 1, (2 * HZ) // 3)
    ramp_len = torch.randint(ramp_lo, ramp_hi, (1, bm), device=dev).float()
    if args.mix_hard_switch_prob > 0.0:
        is_hard = torch.rand(1, bm, device=dev) < args.mix_hard_switch_prob
        hard_len = torch.randint(0, 7, (1, bm), device=dev).float()
        t0 = torch.where(is_hard, torch.zeros_like(t0), t0)
        ramp_len = torch.where(is_hard, hard_len, ramp_len)
    alpha_trans = torch.where(
        ramp_len <= 0.0,
        (ts >= t0).float(),
        ((ts - t0) / ramp_len.clamp(min=1.0)).clamp(0.0, 1.0),
    )
    # Prior mode: 50% constant random z from t=0, 50% smooth transition from z_A to random z
    prior_const = (torch.rand(1, bm, device=dev) < 0.5).expand(HZ, bm)
    alpha_prior = torch.where(prior_const, torch.ones_like(alpha_trans), alpha_trans)
    alpha_seq = torch.where(
        is_blend.unsqueeze(0),
        alpha_blend,
        torch.where(is_trans.unsqueeze(0), alpha_trans, alpha_prior),
    )

    end_a = motion.clip_end[motion.clip_id[f_a0]].unsqueeze(0)
    end_b = motion.clip_end[motion.clip_id[f_b0]].unsqueeze(0)
    f_a_goal = torch.minimum(f_a0.unsqueeze(0) + steps.unsqueeze(1), end_a)
    f_b_goal = torch.minimum(f_b0.unsqueeze(0) + steps.unsqueeze(1), end_b)
    f_a_next = torch.minimum(f_a0.unsqueeze(0) + steps.unsqueeze(1) + 1, end_a)
    f_b_next = torch.minimum(f_b0.unsqueeze(0) + steps.unsqueeze(1) + 1, end_b)

    with torch.set_grad_enabled(args.mix_grad_to_enc):
        z_a_seq = pi.encode(motion.ref_goal(f_a_goal.reshape(-1))).view(HZ, bm, args.z_dim)
        z_b_seq = pi.encode(motion.ref_goal(f_b_goal.reshape(-1))).view(HZ, bm, args.z_dim)
        z_prior = sample_sphere_prior((1, bm, args.z_dim), dev).expand(HZ, bm, args.z_dim)
        z_tgt_seq = torch.where(is_prior.view(1, bm, 1), z_prior, z_b_seq)
        z_mix_seq = sphere_slerp(z_a_seq, z_tgt_seq, alpha_seq)
        if refresh_mix is not None:
            z_held = [z_mix_seq[0]]
            for t in range(1, HZ):
                z_held.append(torch.where(refresh_mix[t], z_mix_seq[t], z_held[-1]))
            z_mix_seq = torch.stack(z_held, dim=0)
    if not args.mix_grad_to_enc:
        z_mix_seq = z_mix_seq.detach()

    # Safety envelope: SLERP uses [min(A,B)-margin, max(A,B)+margin]; prior uses floor-safe bounds
    pza = motion.root_p[f_a_next][..., 2]
    pzb = motion.root_p[f_b_next][..., 2]
    r22a = motion.root_R[f_a_next][..., 2, 2]
    r22b = motion.root_R[f_b_next][..., 2, 2]
    z_lo_slerp = (torch.minimum(pza, pzb) - mdp.cfg.term_height).clamp(min=args.mix_min_height)
    z_hi_slerp = (torch.maximum(pza, pzb) + mdp.cfg.term_height).clamp(max=1.60)
    r22_lo_slerp = torch.minimum(r22a, r22b) - mdp.cfg.term_tilt
    z_lo = torch.where(is_prior.unsqueeze(0), torch.full_like(z_lo_slerp, args.mix_min_height), z_lo_slerp)
    z_hi = torch.where(is_prior.unsqueeze(0), torch.full_like(z_hi_slerp, 1.60), z_hi_slerp)
    r22_lo = torch.where(is_prior.unsqueeze(0), torch.full_like(r22_lo_slerp, -2.0), r22_lo_slerp)

    return {
        "z_seq": z_mix_seq,
        "alpha_seq": alpha_seq,
        "f_a_next": f_a_next,
        "f_b_next": f_b_next,
        "sem_mask": is_slerp.unsqueeze(0).float(),
        "is_trans": is_trans,
        "z_lo": z_lo,
        "z_hi": z_hi,
        "r22_lo": r22_lo,
    }


PROFILE = bool(int(os.environ.get("SM_PROFILE", "0")))


def _slice_state(S, sl):
    return tuple(x[sl] for x in S)


def _flatten_state_seq(Ss_list, sl=None):
    if sl is None:
        return tuple(torch.stack([St[i] for St in Ss_list]).flatten(0, 1) for i in range(6))
    return tuple(torch.stack([St[i][sl] for St in Ss_list]).flatten(0, 1) for i in range(6))


def _update_critic_gae(crit_net, crit_opts, X, rews, dones, v_max: float):
    H_seq = rews.shape[0]
    crit_net.norm.update(X)
    with torch.no_grad():
        V = crit_net(X).clamp(max=v_max)
        R = V[-1]
        targets = []
        for t in range(H_seq - 1, -1, -1):
            R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
            targets.append(R)
        targets = torch.stack(targets[::-1]).clamp(max=v_max)
    Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
    n = Xf.shape[0]
    mb = max(1, n // args.critic_minibatches)
    v_loss = torch.zeros((), device=dev)
    for _ in range(args.critic_epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(args.critic_minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            if idx.numel() == 0:
                continue
            v_loss = ((crit_net(Xf[idx]) - Yf[idx]) ** 2).mean()
            opt_step(crit_opts, v_loss, crit_net.parameters(), 1.0)
    return v_loss


def policy_update(it: int):
    if PROFILE:
        torch.cuda.synchronize(); tq0 = time.time()
    B = args.pi_batch
    amp_active = _use_amp and (it >= args.amp_warmup_iters)
    mix_active = _use_mix and amp_active
    s, h = sample_valid_starts(B)
    S = unflatten_state(s["s"], num_passive=num_passive)
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    xi_n = normalize_xi(xi)
    with torch.no_grad():
        o_hist = mdp.obs(unflatten_state(h["s"], num_passive=num_passive), h["a_prev"], h["xi"])
    o_hist = mdp.add_noise(o_hist)
    set_requires_grad(wm, False)
    set_requires_grad(critic, False)
    if amp_disc is not None:
        set_requires_grad(amp_disc, False)
    if mix_critic is not None:
        set_requires_grad(mix_critic, False)
    if trans_critic is not None:
        set_requires_grad(trans_critic, False)

    S0 = S
    refresh_mask = sample_zoh_refresh_mask(B, HZ, z_hold_choices, dev).unsqueeze(-1) if _use_zoh else None
    noise_curr = z_noise_cos_at(it, args.z_noise_cos, args.wm_only_iters, args.z_noise_warmup_iters)
    noise_cos_t = torch.tensor(noise_curr, device=dev, dtype=torch.float32)
    disc = args.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
    flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)

    mix_amp_log = torch.zeros((), device=dev)
    mix_sem_log = torch.zeros((), device=dev)
    mix_surv_log = torch.zeros((), device=dev)
    mix_imp_log = torch.zeros((), device=dev)
    trans_sem_log = torch.zeros((), device=dev)
    imag_fake_trans: torch.Tensor | None = None

    if mix_active:
        f_tr = f[:B_track]
        g_tr, gw_tr0 = motion.goal(f_tr, S[0][:B_track], S[1][:B_track])
        g0_unif = g_tr
        gw_tr = gw_tr0
        z_tr = torch.zeros(B_track, args.z_dim, device=dev)
        refresh_mix = refresh_mask[:, B_track:] if _use_zoh else None
        plan = build_mixup_plan(f[B_track:], _slice_state(S0, slice(B_track, None)), refresh_mix)
        z_mix_seq = plan["z_seq"]
        is_trans_mx = plan["is_trans"]

        Ss, As, Aps, Fs_tr, Gws_tr = [], [], [], [], []
        for t in range(HZ):
            Aps.append(a_prev)
            ref_tr_t = refresh_mask[t, :B_track] if _use_zoh else _always_refresh_tr
            S, a_prev, o_hist, f_tr, g_tr, gw_tr, z_tr = imag_step_mixed(
                S, o_hist, f_tr, xi, xi_n, g_tr, z_tr, ref_tr_t, noise_cos_t, z_mix_seq[t]
            )
            Ss.append(S), As.append(a_prev), Fs_tr.append(f_tr), Gws_tr.append(gw_tr)

        S_all = _flatten_state_seq(Ss)
        fk_all = kin.forward(S_all[0], S_all[1], S_all[2], S_all[3], S_all[4][..., :NUM_J], S_all[5][..., :NUM_J])
        with torch.no_grad():
            bp0, _, bv0, _ = kin.forward(S0[0], S0[1], S0[2], S0[3], S0[4][..., :NUM_J], S0[5][..., :NUM_J])
        bp_seq = fk_all[0].view(HZ, B, 14, 3)
        bv_seq = fk_all[2].view(HZ, B, 14, 3)
        S_prev_all = tuple(
            torch.cat((S0[i].unsqueeze(0), torch.stack([St[i] for St in Ss[:-1]], 0)), 0).flatten(0, 1)
            for i in range(6)
        )
        bp_prev_all = torch.cat((bp0.unsqueeze(0), bp_seq[:-1]), 0).flatten(0, 1)
        amp_trans = amp_transition_features(S_prev_all, bp_prev_all, S_all, fk_all[0], heading_mode=args.heading_mode).view(
            HZ, B, AMP_TRANS_DIM
        )
        r_amp = amp_disc.style_reward(amp_trans) * CONTROL_DT  # (HZ, B)
        imag_fake_trans = amp_trans[:, B_track:].detach().reshape(-1, AMP_TRANS_DIM)

        # ---- Tracking slice [:B_track] ----
        S_tr = _flatten_state_seq(Ss, slice(None, B_track))
        fk_tr = tuple(x.view(HZ, B, *x.shape[1:])[:, :B_track].reshape(-1, *x.shape[1:]) for x in fk_all)
        f_tr_all = flat(Fs_tr)
        a_tr_all = torch.stack(As)[:, :B_track].reshape(-1, NUM_J)
        ap_tr_all = torch.stack(Aps)[:, :B_track].reshape(-1, NUM_J)
        r_tr = mdp.reward(S_tr, f_tr_all, a_tr_all, ap_tr_all, fk=fk_tr).view(HZ, B_track)
        if args.track_amp_weight > 0.0:
            r_tr = r_tr + args.track_amp_weight * r_amp[:, :B_track]
        d_tr = mdp.soft_termination(S_tr, f_tr_all).view(HZ, B_track)
        alive_tr = torch.cumprod(1.0 - d_tr, 0)
        c_tr_t = torch.cat((torch.ones(1, B_track, device=dev), alive_tr[:-1]), 0)
        J_tr = (disc * c_tr_t * r_tr).sum(0)
        c_tr = alive_tr[-1]
        r_sum = (c_tr_t * r_tr).detach().sum(0)
        rews_tr, dones_tr = r_tr.detach(), d_tr.detach()
        if not args.no_critic:
            J_tr = J_tr + (args.gamma**HZ) * c_tr * critic(_critic_input(_slice_state(S, slice(None, B_track)), f_tr, xi_n[:B_track], gw_tr)).clamp(max=V_MAX)

        # ---- Mixup slice [B_track:] ----
        S_mx = _flatten_state_seq(Ss, slice(B_track, None))
        a_mx_all = torch.stack(As)[:, B_track:].reshape(-1, NUM_J)
        ap_mx_all = torch.stack(Aps)[:, B_track:].reshape(-1, NUM_J)
        is_trans_col = is_trans_mx.unsqueeze(0)  # (1, B_mix)
        w_amp_mx = torch.where(is_trans_col, trans_amp_weight, args.amp_weight)
        w_alive_mx = torch.where(is_trans_col, trans_alive_weight, args.mix_alive_weight)
        r_mx_amp = w_amp_mx * r_amp[:, B_track:]
        r_mx_reg = mdp.mix_reg_penalty(
            S_mx, a_mx_all, ap_mx_all, action_rate_scale=args.mix_action_rate_scale
        ).view(HZ, B_mix)
        if _use_impact_reg:
            S_prev_mx = tuple(
                torch.cat((S0[i][B_track:].unsqueeze(0), torch.stack([St[i][B_track:] for St in Ss[:-1]], 0)), 0).flatten(0, 1)
                for i in range(6)
            )
            bp_prev_mx = torch.cat((bp0[B_track:].unsqueeze(0), bp_seq[:-1, B_track:]), 0).reshape(-1, 14, 3)
            bv_prev_mx = torch.cat((bv0[B_track:].unsqueeze(0), bv_seq[:-1, B_track:]), 0).reshape(-1, 14, 3)
            bp_mx = bp_seq[:, B_track:].reshape(-1, 14, 3)
            bv_mx = bv_seq[:, B_track:].reshape(-1, 14, 3)
            xi_mx_all = xi[B_track:].unsqueeze(0).expand(HZ, -1, -1).reshape(-1, xi.shape[-1])
            r_mx_imp, imp_terms = mdp.mix_impact_grf_penalty(
                S_prev_mx,
                bp_prev_mx,
                bv_prev_mx,
                S_mx,
                bp_mx,
                bv_mx,
                a_mx_all,
                xi_mx_all,
                w_impact=args.mix_impact_weight,
                w_grf=args.mix_grf_weight,
                w_effort=args.mix_effort_weight,
                non_foot_scale=args.mix_nonfoot_impact_scale,
                cap=args.mix_impact_cap,
            )
            r_mx_reg = r_mx_reg + r_mx_imp.view(HZ, B_mix)
            mix_imp_log = imp_terms["capped"].mean()
        r_mx_sem_raw = torch.zeros(HZ, B_mix, device=dev)
        if args.mix_semantic_weight > 0.0 and args.mix_semantic_mode != "none":
            r_mx_sem_raw = mdp.mix_semantic_reward(
                S_mx,
                plan["f_a_next"].reshape(-1),
                plan["f_b_next"].reshape(-1),
                plan["alpha_seq"].reshape(-1),
                mode=args.mix_semantic_mode,
            ).view(HZ, B_mix)
        if args.trans_goal_reaching and trans_semantic_weight > 0.0:
            r_trans_raw = mdp.mix_transition_reward(S_mx, plan["f_b_next"].reshape(-1)).view(HZ, B_mix)
            if args.trans_alpha_gate:
                r_trans_eff = plan["alpha_seq"] * r_trans_raw + (1.0 - plan["alpha_seq"]) * r_mx_sem_raw
            else:
                r_trans_eff = r_trans_raw
            r_mx_sem = torch.where(
                is_trans_col,
                trans_semantic_weight * r_trans_eff,
                args.mix_semantic_weight * r_mx_sem_raw * plan["sem_mask"],
            )
            if is_trans_mx.any():
                trans_sem_log = (r_trans_eff[:, is_trans_mx].detach() / CONTROL_DT).mean()
        else:
            w_sem_mx = torch.where(is_trans_col, trans_semantic_weight, args.mix_semantic_weight)
            r_mx_sem = w_sem_mx * r_mx_sem_raw * plan["sem_mask"]
            if is_trans_mx.any():
                trans_sem_log = (r_mx_sem_raw[:, is_trans_mx].detach() / CONTROL_DT).mean()
        r_mx = r_mx_amp + w_alive_mx * CONTROL_DT + r_mx_reg + r_mx_sem
        d_mx = mdp.mix_soft_termination(
            S_mx,
            z_lo=plan["z_lo"].reshape(-1),
            z_hi=plan["z_hi"].reshape(-1),
            r22_lo=plan["r22_lo"].reshape(-1),
        ).view(HZ, B_mix)
        alive_mx = torch.cumprod(1.0 - d_mx, 0)
        c_mx_t = torch.cat((torch.ones(1, B_mix, device=dev), alive_mx[:-1]), 0)
        J_mx = (disc * c_mx_t * r_mx).sum(0)
        c_mx = alive_mx[-1]
        rews_mx, dones_mx = r_mx.detach(), d_mx.detach()
        if mix_critic is not None:
            X_term_mx = _mix_critic_input(_slice_state(S, slice(B_track, None)), xi_n[B_track:], z_mix_seq[-1].detach())
            v_mix_term = mix_critic(X_term_mx).clamp(max=V_MIX_MAX)
            if trans_critic is not None:
                v_trans_term = trans_critic(X_term_mx).clamp(max=V_TRANS_MAX)
                v_term_mx = torch.where(is_trans_mx, v_trans_term, v_mix_term)
            else:
                v_term_mx = v_mix_term
            J_mx = J_mx + (args.gamma**HZ) * c_mx * v_term_mx

        loss = -(J_tr.sum() + J_mx.sum()) / float(B)
        c = c_tr
        mix_amp_log = (r_amp[:, B_track:].detach() / CONTROL_DT).mean()
        if args.trans_goal_reaching:
            mix_sem_log = trans_sem_log
        elif args.mix_semantic_weight > 0:
            mix_sem_log = (r_mx_sem.detach() / max(args.mix_semantic_weight, 1e-6) / CONTROL_DT).mean()
        mix_surv_log = c_mx.mean().detach()
    else:
        g, gw0 = motion.goal(f, S[0], S[1])
        g0_unif = g
        gw = gw0
        z = torch.zeros(B, args.z_dim, device=dev)
        Ss, As, Aps, Fs, Gws = [], [], [], [], []
        for t in range(HZ):
            Aps.append(a_prev)
            ref_t = refresh_mask[t] if _use_zoh else _always_refresh
            S, a_prev, o_hist, f, g, gw, z = imag_step(S, o_hist, f, xi, xi_n, g, z, ref_t, noise_cos_t)
            Ss.append(S), As.append(a_prev), Fs.append(f), Gws.append(gw)
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
        f_all = flat(Fs)
        if amp_active and args.track_amp_weight > 0.0:
            fk_all = kin.forward(S_all[0], S_all[1], S_all[2], S_all[3], S_all[4][..., :NUM_J], S_all[5][..., :NUM_J])
            with torch.no_grad():
                bp0 = kin.forward(S0[0], S0[1], S0[2], S0[3], S0[4][..., :NUM_J], S0[5][..., :NUM_J])[0]
            bp_seq = fk_all[0].view(HZ, B, 14, 3)
            S_prev_all = tuple(
                torch.cat((S0[i].unsqueeze(0), torch.stack([St[i] for St in Ss[:-1]], 0)), 0).flatten(0, 1)
                for i in range(6)
            )
            bp_prev_all = torch.cat((bp0.unsqueeze(0), bp_seq[:-1]), 0).flatten(0, 1)
            amp_trans = amp_transition_features(S_prev_all, bp_prev_all, S_all, fk_all[0], heading_mode=args.heading_mode).view(
                HZ, B, AMP_TRANS_DIM
            )
            r_amp = amp_disc.style_reward(amp_trans) * CONTROL_DT
            imag_fake_trans = amp_trans.detach().reshape(-1, AMP_TRANS_DIM)
            r = mdp.reward(S_all, f_all, flat(As), flat(Aps), fk=fk_all).view(HZ, B) + args.track_amp_weight * r_amp
            d = mdp.soft_termination(S_all, f_all).view(HZ, B)
        else:
            r, d = reward_term(S_all, f_all, flat(As), flat(Aps))
            r, d = r.view(HZ, B), d.view(HZ, B)
        alive = torch.cumprod(1 - d, 0)  # c_{t+1}
        c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
        J = (disc * c_t * r).sum(0)
        c = alive[-1]
        r_sum = (c_t * r).detach().sum(0)
        rews_tr, dones_tr = r.detach(), d.detach()
        if not args.no_critic:
            J = J + (args.gamma**HZ) * c * critic(_critic_input(S, f, xi_n, gw)).clamp(max=V_MAX)
        loss = -J.mean()

    n_unif = g0_unif.shape[0]
    if args.z_unif_weight > 0.0:
        idx_u = torch.randperm(n_unif, device=dev)[:512] if n_unif > 512 else torch.arange(n_unif, device=dev)
        z_unif = spherical_uniformity_loss(pi.encode(g0_unif[idx_u]), t=2.0, max_samples=512)
        loss = loss + args.z_unif_weight * z_unif
        z_unif_log = z_unif.detach()
    elif args.latent_mode == "sphere":
        with torch.no_grad():
            idx_u = torch.randperm(n_unif, device=dev)[:512] if n_unif > 512 else torch.arange(n_unif, device=dev)
            z_unif_log = spherical_uniformity_loss(pi.encode(g0_unif[idx_u]), t=2.0, max_samples=512)
    else:
        z_unif_log = torch.zeros((), device=dev)

    if PROFILE:
        torch.cuda.synchronize(); tq1 = time.time()
    gn = opt_step(opt_pi, loss, pi.parameters(), 1.0, clip_value=0.1)
    if PROFILE:
        torch.cuda.synchronize(); tq2 = time.time()
    set_requires_grad(wm, True)
    set_requires_grad(critic, True)
    if amp_disc is not None:
        set_requires_grad(amp_disc, True)
    if mix_critic is not None:
        set_requires_grad(mix_critic, True)
    if trans_critic is not None:
        set_requires_grad(trans_critic, True)

    # ---------------- critic: GAE(lambda) targets over the imagined transitions ----------------
    v_loss = torch.zeros((), device=dev)
    if not args.no_critic:
        if mix_active:
            with torch.no_grad():
                S_c = tuple(
                    torch.cat((S0[i][:B_track].unsqueeze(0), torch.stack([St[i][:B_track].detach() for St in Ss])), 0).flatten(0, 1)
                    for i in range(6)
                )
                f_c = torch.cat((s["f"][:B_track].unsqueeze(0), torch.stack(Fs_tr)), 0).flatten()
                g_c = torch.cat((gw_tr0.unsqueeze(0), torch.stack(Gws_tr)), 0).flatten(0, 1)
                xi_c = xi_n[:B_track].unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
                X_tr = critic_input_c(S_c, f_c, xi_c, g_c).view(HZ + 1, B_track, -1)
            v_loss = _update_critic_gae(critic, opt_v, X_tr, rews_tr, dones_tr, V_MAX)
            if mix_critic is not None:
                with torch.no_grad():
                    S_mc = tuple(
                        torch.cat((S0[i][B_track:].unsqueeze(0), torch.stack([St[i][B_track:].detach() for St in Ss])), 0).flatten(0, 1)
                        for i in range(6)
                    )
                    xi_mc = xi_n[B_track:].unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
                    z_mc = torch.cat((z_mix_seq.detach(), z_mix_seq[-1:].detach()), 0).flatten(0, 1)
                    X_mx = mix_critic_input_c(S_mc, xi_mc, z_mc).view(HZ + 1, B_mix, -1)
                if trans_critic is not None:
                    non_tr = ~is_trans_mx
                    if non_tr.any():
                        _update_critic_gae(mix_critic, opt_mix_v, X_mx[:, non_tr], rews_mx[:, non_tr], dones_mx[:, non_tr], V_MIX_MAX)
                    if is_trans_mx.any():
                        _update_critic_gae(
                            trans_critic, opt_trans_v, X_mx[:, is_trans_mx], rews_mx[:, is_trans_mx], dones_mx[:, is_trans_mx], V_TRANS_MAX
                        )
                else:
                    _update_critic_gae(mix_critic, opt_mix_v, X_mx, rews_mx, dones_mx, V_MIX_MAX)
        else:
            with torch.no_grad():
                S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
                f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
                g_c = torch.cat((gw0.unsqueeze(0), torch.stack(Gws)), 0).flatten(0, 1)
                xi_c = xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
                X = critic_input_c(S_c, f_c, xi_c, g_c).view(HZ + 1, B, -1)
            v_loss = _update_critic_gae(critic, opt_v, X, rews_tr, dones_tr, V_MAX)

    if PROFILE:
        torch.cuda.synchronize()
        print(f"[prof] imagine fwd {1e3*(tq1-tq0):.0f} ms | bwd {1e3*(tq2-tq1):.0f} ms | critic {1e3*(time.time()-tq2):.0f} ms", flush=True)
    return (
        loss.detach(),
        v_loss.detach(),
        (r_sum / HZ / 0.1).mean(),
        gn.detach(),
        c.mean().detach(),
        z_unif_log,
        noise_curr,
        mix_amp_log,
        mix_sem_log,
        mix_surv_log,
        mix_imp_log,
        imag_fake_trans,
    )


# ------------------------------------------------------------------------------------------------
sim_cfg = make_sim(dev, args)
with launch_simulation(sim_cfg, args):
    env = TrackingSim(
        sim_cfg,
        args.num_envs,
        motion,
        mdp,
        gamma=args.gamma,
        randomize_head_shell=randomize_head_shell,
        sim_mix_frac=args.sim_mix_frac,
        mix_min_height=args.mix_min_height,
        slal_bin_weight=args.slal_bin_weight,
    )
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, state_dim=state_dim, xi_dim=xi_dim)
    obs_hist = torch.zeros(args.num_envs, Hh, OBS_DIM, device=dev)
    z_hold_choices_t = torch.tensor(z_hold_choices, dtype=torch.long, device=dev)
    env_z = torch.zeros(args.num_envs, args.z_dim, device=dev)
    env_z_hold = torch.ones(args.num_envs, dtype=torch.long, device=dev)
    n_sim_mix = env.n_mix_envs
    n_sim_tr = args.num_envs - n_sim_mix
    if n_sim_mix > 0:
        sim_mix_mode = torch.zeros(n_sim_mix, dtype=torch.long, device=dev)  # 0=blend, 1=trans, 2=prior
        sim_mix_fb = torch.zeros(n_sim_mix, dtype=torch.long, device=dev)
        sim_mix_alpha = torch.full((n_sim_mix,), 0.5, device=dev)
        sim_mix_t0 = torch.zeros(n_sim_mix, device=dev)
        sim_mix_len = torch.full((n_sim_mix,), 25.0, device=dev)
        sim_mix_zprior = sample_sphere_prior((n_sim_mix, args.z_dim), dev)

    @torch.no_grad()
    def _refresh_sim_mix_plans(fresh_mix: torch.Tensor, f_mix_a: torch.Tensor, pz_curr: torch.Tensor):
        ids = fresh_mix.nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() == 0:
            return
        k = int(ids.numel())
        p_blend, p_trans, _ = mix_mode_probs
        u = torch.rand(k, device=dev)
        mode = torch.where(u < p_blend, 0, torch.where(u < p_blend + p_trans, 1, 2))
        sim_mix_mode[ids] = mode
        fb_unif = motion.sample_valid_horizon_frames(k, HZ, exclude_clip=motion.clip_id[f_mix_a[ids]])
        if args.mix_cross_height_prob > 0.0:
            fb_cross = motion.sample_cross_height_horizon_frames(
                k,
                HZ,
                source_pz=pz_curr[ids],
                low_height=args.mix_low_height,
                high_height=args.mix_high_height,
                cross_prob=args.mix_cross_height_prob,
                exclude_clip=motion.clip_id[f_mix_a[ids]],
            )
            sim_mix_fb[ids] = torch.where(mode == 1, fb_cross, fb_unif)
        else:
            sim_mix_fb[ids] = fb_unif
        sim_mix_alpha[ids] = 0.15 + 0.70 * torch.rand(k, device=dev)
        t0_k = torch.randint(5, 25, (k,), device=dev).float()
        len_k = torch.randint(15, 45, (k,), device=dev).float()
        if args.mix_hard_switch_prob > 0.0:
            is_hard = (mode == 1) & (torch.rand(k, device=dev) < args.mix_hard_switch_prob)
            t0_k = torch.where(is_hard, torch.zeros_like(t0_k), t0_k)
            len_k = torch.where(is_hard, torch.randint(0, 10, (k,), device=dev).float(), len_k)
        sim_mix_t0[ids] = t0_k
        sim_mix_len[ids] = len_k
        sim_mix_zprior[ids] = sample_sphere_prior((k, args.z_dim), dev)

    @torch.no_grad()
    def collect(n_steps: int, stats: dict):
        global obs_hist, env_z, env_z_hold, sim_steps
        for _ in range(n_steps):
            S = env.state()
            o = mdp.add_noise(mdp.obs(S, env.a_prev, env.xi))
            fresh = env.ep_step == 0
            obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
            g, _ = motion.goal(env.f, S[0], S[1])
            pi.obs_norm.update(o)
            pi.goal_norm.update(g[:n_sim_tr] if n_sim_mix > 0 else g)
            z_cmd = pi.encode(g)
            if n_sim_mix > 0:
                fresh_mix = fresh[n_sim_tr:]
                _refresh_sim_mix_plans(fresh_mix, env.f[n_sim_tr:], S[0][n_sim_tr:, 2])
                ep_m = env.ep_step[n_sim_tr:].float()
                z_a_m = z_cmd[n_sim_tr:]
                z_b_m = pi.encode(motion.ref_goal(sim_mix_fb))
                is_blend = sim_mix_mode == 0
                is_prior = sim_mix_mode == 2
                alpha_ramp = torch.where(
                    sim_mix_len <= 0.0,
                    (ep_m >= sim_mix_t0).float(),
                    ((ep_m - sim_mix_t0) / sim_mix_len.clamp(min=1.0)).clamp(0.0, 1.0),
                )
                alpha_m = torch.where(is_blend, sim_mix_alpha, alpha_ramp)
                z_tgt_m = torch.where(is_prior[:, None], sim_mix_zprior, z_b_m)
                z_mix_m = sphere_slerp(z_a_m, z_tgt_m, alpha_m)
                z_cmd = torch.cat((z_cmd[:n_sim_tr], z_mix_m), dim=0)
                # Advance partner frames for next step
                end_b = motion.clip_end[motion.clip_id[sim_mix_fb]]
                sim_mix_fb[:] = torch.minimum(sim_mix_fb + 1, end_b)
            if _use_zoh:
                new_hold = z_hold_choices_t[torch.randint(0, len(z_hold_choices), (args.num_envs,), device=dev)]
                env_z_hold = torch.where(fresh, new_hold, env_z_hold)
                refresh = fresh | ((env.ep_step % env_z_hold) == 0)
                env_z = torch.where(refresh[:, None], z_cmd, env_z)
                a = pi.decode(obs_hist, env_z)
            else:
                a = pi.decode(obs_hist, z_cmd)
            a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
            out = env.step(a)
            buffer.add(out)
            S0, S1 = unflatten_state(out["s"], num_passive=num_passive), unflatten_state(out["s1"], num_passive=num_passive)
            wm.in_norm.update(wm.inputs(S0, out["a"], normalize_xi(out["xi"])))
            wm.out_norm.update(wm.targets(S0, S1))
            sim_steps += args.num_envs
            stats["r"].append((out["r"][:n_sim_tr].mean() if n_sim_mix > 0 else out["r"].mean()) / 0.1)
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret_norm"].mean())
                stats["term"].append((out["track_term"] if "track_term" in out else out["term"]).float().sum())
                stats["done"].append((out["track_done"] if "track_done" in out else out["done"]).float().sum())
            if "mix_ep_len" in out:
                stats["mix_ep_len"].append(out["mix_ep_len"].mean())
                stats["mix_term"].append(out["mix_term"].float().sum())
                stats["mix_done"].append(out["mix_done"].float().sum())

    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": [], "mix_ep_len": [], "mix_term": [], "mix_done": []}
    import signal
    stop_requested = [False]
    def request_stop(signum, frame):
        stop_requested[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    run_started = time.monotonic()
    last_save = run_started
    if buffer.size < args.wm_window:
        collect(max(args.warmup_steps, args.wm_window), stats)
    log_path = os.path.join(args.log_dir, "train_log.csv")
    log_extra_cols = True
    log_mix_cols = _log_mix_cols
    log_imp_cols = _use_impact_reg and _use_mix
    if start_it > 0 and os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        with open(log_path) as _lf:
            _hdr = _lf.readline().strip().split(",")
        log_extra_cols = "z_unif" in _hdr
        log_mix_cols = "amp_loss" in _hdr
        log_imp_cols = "mix_imp_pen" in _hdr
    log_f = open(log_path, "a")
    if start_it == 0 or os.path.getsize(log_path) == 0:
        hdr = (
            "iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,"
            "imag_survival,sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr,z_unif,z_noise_curr"
        )
        if log_mix_cols:
            hdr += ",amp_loss,amp_d_real,amp_d_fake,amp_gp,mix_amp_r,mix_sem_r,mix_surv,sim_mix_len,sim_mix_term"
        if log_imp_cols:
            hdr += ",mix_imp_pen"
        log_f.write(hdr + "\n")
    t_start = time.time() - wall_offset
    t_log = time.time()
    step_acc = 0.0
    agg = {
        "wm": [], "wm8": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": [], "zu": [], "zn": [],
        "amp_l": [], "amp_dr": [], "amp_df": [], "amp_gp": [], "mx_amp": [], "mx_sem": [], "mx_surv": [], "mx_imp": [],
    }
    for it in range(start_it, args.iterations):
        lr = lr_at(it)
        lr_scale = lr / max(args.lr, 1e-12)
        for o in (*opt_wm, *opt_pi, *opt_v, *opt_mix_v, *opt_trans_v):
            for gparam in o.param_groups:
                gparam["lr"] = lr
        for o in opt_amp:
            for gparam in o.param_groups:
                gparam["lr"] = args.amp_lr * lr_scale
        step_acc += 1.0 / args.utd
        n = int(step_acc)
        step_acc -= n
        prof = PROFILE and it % 20 == 0 and it > args.wm_only_iters + 5
        if prof:
            torch.cuda.synchronize(); tp0 = time.time()
        collect(n, stats)
        if prof:
            torch.cuda.synchronize(); tp1 = time.time()
        for _ in range(args.wm_batches):
            l, e8 = wm_update()
        if prof:
            torch.cuda.synchronize(); tp2 = time.time()
        agg["wm"].append(l), agg["wm8"].append(e8)
        imag_fake_trans = None
        if it >= args.wm_only_iters:
            pl, vl, ir, gn, surv, zu, zn, mx_amp, mx_sem, mx_surv, mx_imp, imag_fake_trans = policy_update(it)
            if prof:
                torch.cuda.synchronize(); tp3 = time.time()
                print(f"[prof] collect {1e3*(tp1-tp0):.0f} ms ({n} steps) | wm {1e3*(tp2-tp1):.0f} ms | policy+critic {1e3*(tp3-tp2):.0f} ms", flush=True)
            agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
            agg["zu"].append(zu), agg["zn"].append(zn)
            agg["mx_amp"].append(mx_amp), agg["mx_sem"].append(mx_sem), agg["mx_surv"].append(mx_surv), agg["mx_imp"].append(mx_imp)
        if _use_amp:
            al, adr, adf, agp = amp_update(imag_fake_trans)
            agg["amp_l"].append(al), agg["amp_dr"].append(adr), agg["amp_df"].append(adf), agg["amp_gp"].append(agp)
        if (it + 1) % args.log_every == 0:
            mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
            ips = args.log_every / (time.time() - t_log)
            t_log = time.time()
            wall_h = (time.time() - t_start) / 3600
            term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
            row = [it + 1, wall_h, sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]), mean(agg["ir"]),
                   mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]), mean(stats["ep_len"]), mean(stats["ep_ret"]), term_frac, ips, lr]  # fmt: skip
            if log_extra_cols:
                row.extend([mean(agg["zu"]), mean(agg["zn"])])
            mix_msg = ""
            if log_mix_cols:
                mix_term_frac = float(sum(float(v) for v in stats["mix_term"]) / max(sum(float(v) for v in stats["mix_done"]), 1))
                row.extend([
                    mean(agg["amp_l"]), mean(agg["amp_dr"]), mean(agg["amp_df"]), mean(agg["amp_gp"]),
                    mean(agg["mx_amp"]), mean(agg["mx_sem"]), mean(agg["mx_surv"]),
                    mean(stats["mix_ep_len"]), mix_term_frac,
                ])
                mix_msg = (
                    f" | amp {mean(agg['amp_l']):.3f} (D {mean(agg['amp_dr']):.2f}/{mean(agg['amp_df']):.2f})"
                    f" mix_r {mean(agg['mx_amp']):.2f}/{mean(agg['mx_sem']):.2f} mix_surv {mean(agg['mx_surv']):.2f}"
                )
                if n_sim_mix > 0:
                    mix_msg += f" sim_mix {mean(stats['mix_ep_len']):.0f}/{mix_term_frac:.2f}"
            if log_imp_cols:
                row.append(mean(agg["mx_imp"]))
                mix_msg += f" imp {mean(agg['mx_imp']):.3f}"
            log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
            log_f.flush()
            extra_msg = f" | z_unif {mean(agg['zu']):.3f} z_cos {mean(agg['zn']):.4f}" if args.latent_mode == "sphere" else ""
            print(f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f} | pi {row[5]:.3f} v {row[6]:.4f} imag_r {row[7]:.3f} surv {row[9]:.3f} "
                  f"| sim_r {row[10]:.3f} ep_len {row[11]:.1f} ep_ret {row[12]:.3f} term {term_frac:.2f}{extra_msg}{mix_msg} | {ips:.2f} it/s", flush=True)  # fmt: skip
            stats = {k: [] for k in stats}
            agg = {k: [] for k in agg}
        timed_out = args.max_train_seconds > 0 and time.monotonic() - run_started >= args.max_train_seconds
        stopping = timed_out or stop_requested[0] or it + 1 == args.iterations
        if (it + 1) % args.ckpt_every == 0 or time.monotonic() - last_save >= args.ckpt_seconds or stopping:
            ck = {"wm": wm.state_dict(), "pi": pi.state_dict(), "critic": critic.state_dict(), "opt_wm": [o.state_dict() for o in opt_wm],
                  "opt_pi": [o.state_dict() for o in opt_pi], "opt_v": [o.state_dict() for o in opt_v], "iteration": it + 1,
                  "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
                  "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
            if amp_disc is not None:
                ck["amp_disc"] = amp_disc.state_dict()
                ck["opt_amp"] = [o.state_dict() for o in opt_amp]
            if mix_critic is not None:
                ck["mix_critic"] = mix_critic.state_dict()
                ck["opt_mix_v"] = [o.state_dict() for o in opt_mix_v]
            if trans_critic is not None:
                ck["trans_critic"] = trans_critic.state_dict()
                ck["opt_trans_v"] = [o.state_dict() for o in opt_trans_v]
            last = os.path.join(args.log_dir, "last.pt")
            torch.save(ck, last + ".tmp")
            os.replace(last + ".tmp", last)
            small_keys = ["pi", "wm", "iteration", "wall_time", "sim_steps", "args", "saved_at"]
            if amp_disc is not None:
                small_keys.append("amp_disc")
            small = {k: ck[k] for k in small_keys}
            path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
            torch.save(small, path + ".tmp")
            os.replace(path + ".tmp", path)

            last_save = time.monotonic()
        if stopping:
            print(f"Training stopped at iteration {it+1}, elapsed {time.monotonic()-run_started:.1f}s", flush=True)
            break
