#!/usr/bin/env bash
# Launch Route-1 v3 SuperMimic soft-contact / low-impact spherical-latent interpolation & get-up training
# for g1_head_flex on the combined LAFAN1 + SLAL Physics-Cleaned motion library.
#
# Key upgrades over v2 (warm-started directly from v2 while preserving clean LAFAN1 AMP):
#   1. Support-point ground-impact penalty (--mix_impact_weight 0.25, --mix_nonfoot_impact_scale 2.0):
#      penalizes pre-impact downward slamming velocity (>0.45 m/s) and contact rebound acceleration
#      (>25 m/s^2) near ground (<0.14 m), weighting non-foot support links (wrists/elbows/knees/torso)
#      2x higher than feet while keeping gentle static/quasi-static hand/knee planting free.
#   2. Net GRF & rise-speed limiter (--mix_grf_weight 0.25): bounds root upward acceleration (>6 m/s^2,
#      ~1.61x BW), 3D root acceleration (>8 m/s^2), and vertical speed (>0.85 m/s).
#   3. Actuator PD torque saturation & joint acceleration smoothness (--mix_effort_weight 0.15,
#      --mix_action_rate_scale 1.5, --mix_impact_cap 1.5).
#   4. Rebalanced transition objective (--trans_alpha_gate, trans_sem=1.5, trans_amp=0.8, trans_alive=0.2)
#      so ramped transitions follow alpha smoothly and hard switches favor low-impact human get-up style.
#
# Usage:
#   STAGE=finetune PROFILE=remote ./run_train_g1_head_flex_lafan_slal_interp_v3.sh g1_head_flex_lafan_slal_interp_v3_k80_lim30_20261217
#   STAGE=finetune PROFILE=local12g ./run_train_g1_head_flex_lafan_slal_interp_v3.sh g1_head_flex_lafan_slal_interp_v3_local
set -euo pipefail
cd "$(dirname "$0")"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}

RUN=${1:-g1_head_flex_lafan_slal_interp_v3_k80_lim30}
shift || true
[[ "$RUN" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid run name: $RUN"; exit 1; }

MOTION_FILE=${MOTION_FILE:-data/lafan1_slal_phys_cleaned_g1_head_flex_50hz.pkl}
SLAL_EVAL_FILE=${SLAL_EVAL_FILE:-data/slal_phys_cleaned_g1_head_flex_tiled_50hz.pkl}
[[ -f "$MOTION_FILE" ]] || { echo "Missing MOTION_FILE: $MOTION_FILE (run tools/build_lafan_slal_motion_lib.py first)"; exit 1; }
[[ -f "$SLAL_EVAL_FILE" ]] || { echo "Missing SLAL_EVAL_FILE: $SLAL_EVAL_FILE"; exit 1; }

STAGE=${STAGE:-finetune}
PROFILE=${PROFILE:-remote}
if [[ -z "${INIT_CKPT:-}" ]]; then
  if [[ -f "logs/g1_head_flex_lafan_slal_interp_v2_k80_lim30_20261216/last.pt" ]]; then
    INIT_CKPT="logs/g1_head_flex_lafan_slal_interp_v2_k80_lim30_20261216/last.pt"
  elif [[ -f "logs/g1_head_flex_lafan_slal_interp_v2_k80_lim30_20261216/ckpt_010000.pt" ]]; then
    INIT_CKPT="logs/g1_head_flex_lafan_slal_interp_v2_k80_lim30_20261216/ckpt_010000.pt"
  else
    INIT_CKPT="logs/g1_head_flex_lafan_slal_interp_ft_k80_lim30_20261216/ckpt_010000.pt"
  fi
fi

if [[ "$PROFILE" == "remote" ]]; then
  if [[ "$STAGE" == "finetune" ]]; then
    PROFILE_ARGS=(--num_envs 4096 --buffer_steps 1000 --wm_batch 2048 --pi_batch 4096 --iterations 8000 --ckpt_every 2000)
  else
    PROFILE_ARGS=(--num_envs 4096 --buffer_steps 1000 --wm_batch 2048 --pi_batch 4096 --iterations 15000 --ckpt_every 2000)
  fi
elif [[ "$PROFILE" == "local12g" ]]; then
  if [[ "$STAGE" == "finetune" ]]; then
    PROFILE_ARGS=(--num_envs 1024 --buffer_steps 1000 --wm_batch 512 --pi_batch 512 --iterations 10000 --ckpt_every 2000)
  else
    PROFILE_ARGS=(--num_envs 1024 --buffer_steps 1000 --wm_batch 512 --pi_batch 512 --iterations 25000 --ckpt_every 2000)
  fi
else
  echo "Unknown PROFILE=$PROFILE (expected 'remote' or 'local12g')"
  exit 1
fi

STAGE_ARGS=()
if [[ "$STAGE" == "finetune" ]]; then
  [[ -f "$INIT_CKPT" ]] || { echo "Missing INIT_CKPT: $INIT_CKPT"; exit 1; }
  # Preserve v2's clean LAFAN1 AMP discriminator (no --reset_amp); short 200-iter warmup refreshes WM/AMP buffer.
  STAGE_ARGS=(--init_from "$INIT_CKPT" --wm_only_iters 200 --amp_warmup_iters 200 --z_noise_warmup_iters 0 --lr 1e-4 --amp_lr 1e-4)
elif [[ "$STAGE" == "scratch" ]]; then
  STAGE_ARGS=(--wm_only_iters 500 --amp_warmup_iters 500 --z_noise_warmup_iters 2000 --lr 2e-4 --amp_lr 1e-4)
else
  echo "Unknown STAGE=$STAGE (expected 'finetune' or 'scratch')"
  exit 1
fi

ROUTE1_V3_ARGS=(
  --robot g1_head_flex
  --motion_file "$MOTION_FILE"
  --z_dim 64
  --latent_mode sphere
  --heading_mode pelvis_y
  --decoupled_goal
  --z_noise_cos 0.03
  --z_unif_weight 0.001
  --z_hold_choices 1,4
  --mix_frac 0.30
  --mix_mode_probs 0.35,0.45,0.20
  --sim_mix_frac 0.10
  --amp_weight 1.0
  --track_amp_weight 0.0
  --mix_alive_weight 0.5
  --mix_semantic_mode blend
  --mix_semantic_weight 0.5
  --mix_min_height 0.05
  --trans_goal_reaching
  --trans_alpha_gate
  --trans_amp_weight 0.8
  --trans_alive_weight 0.2
  --trans_semantic_weight 1.5
  --mix_hard_switch_prob 0.5
  --mix_cross_height_prob 0.25
  --mix_low_height 0.50
  --mix_high_height 0.65
  --mix_impact_weight 0.25
  --mix_nonfoot_impact_scale 2.0
  --mix_grf_weight 0.25
  --mix_effort_weight 0.15
  --mix_impact_cap 1.5
  --mix_action_rate_scale 1.5
  --amp_slal_weight 0.0
  --amp_getup_weight 1.5
  --slal_bin_weight 0.35
  --amp_batch 4096
  --amp_steps 2
  --amp_gp_weight 5.0
  --amp_logit_reg 0.01
)

mkdir -p "logs/$RUN"
.venv/bin/python tools/write_run_manifest.py "logs/$RUN" --robot g1_head_flex

nohup bash -c '
  set -euo pipefail
  RUN_DIR="$1"
  SLAL_EVAL_FILE="$2"
  shift 2
  .venv/bin/python -u supermimic/train.py --log_dir "$RUN_DIR" "$@"
  echo "=== Evaluating on LAFAN1 (40 clips) ==="
  .venv/bin/python -u supermimic/evaluate.py --run_dir "$RUN_DIR" --ckpt "$RUN_DIR/last.pt" --motion_dir data/lafan1_g1 --out_json "$RUN_DIR/final_eval_lafan.json" --record "$RUN_DIR/traj_lafan.npz"
  echo "=== Evaluating on SLAL Physics-Cleaned ==="
  .venv/bin/python -u supermimic/evaluate.py --run_dir "$RUN_DIR" --ckpt "$RUN_DIR/last.pt" --motion_file "$SLAL_EVAL_FILE" --out_json "$RUN_DIR/final_eval_slal.json"
  echo "=== Running Latent Probe on LAFAN1 (all suites) ==="
  .venv/bin/python -u tools/eval_latent_probe.py --ckpt "$RUN_DIR/last.pt" --motion_dir data/lafan1_g1 --interp_min_height 0.05 --out "$RUN_DIR/probe_report_lafan.json" --record_interp "$RUN_DIR/interp_traj_lafan.npz" --suite all
  echo "=== Running Latent Probe on Combined LAFAN1+SLAL (geometry,margin,interp) ==="
  .venv/bin/python -u tools/eval_latent_probe.py --ckpt "$RUN_DIR/last.pt" --interp_min_height 0.05 --out "$RUN_DIR/probe_report_combined.json" --record_interp "$RUN_DIR/interp_traj_combined.npz" --suite geometry,margin,interp
  echo "=== ALL TRAINING AND EVALUATIONS COMPLETE ==="
' bash "logs/$RUN" "$SLAL_EVAL_FILE" "${ROUTE1_V3_ARGS[@]}" "${STAGE_ARGS[@]}" "${PROFILE_ARGS[@]}" "$@" > "logs/$RUN/stdout.log" 2>&1 < /dev/null &

LAUNCH_PID=$!
echo "$LAUNCH_PID" > "logs/$RUN/launcher.pid"
nohup bash -c 'while kill -0 "$1" 2>/dev/null; do date -Iseconds; nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader; free -m; sleep 60; done' bash "$LAUNCH_PID" > "logs/$RUN/resources.log" 2>&1 < /dev/null &
echo "Started g1_head_flex LAFAN+SLAL Route-1 v3 ($STAGE/$PROFILE, init=$INIT_CKPT) PID $LAUNCH_PID; log: logs/$RUN/stdout.log"
