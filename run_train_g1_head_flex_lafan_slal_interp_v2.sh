#!/usr/bin/env bash
# Launch Route-1 v2 SuperMimic spherical-latent interpolation + cross-posture goal-reaching training
# for g1_head_flex on the combined LAFAN1 + SLAL Physics-Cleaned motion library.
#
# Minimal necessary upgrades over v1 (validated by lafan_only vs lafan_slal controlled diagnostics):
#   1. Clean AMP landscape: --reset_amp + --amp_slal_weight 0.0 --amp_getup_weight 1.5 so AMP scores
#      dynamic LAFAN1 locomotion/get-up above static SLAL loops (SLAL tracking stays supervised by
#      the 70% pure tracking branch where track_amp_weight=0.0).
#   2. Balanced reset sampling: --slal_bin_weight 0.35 keeps all 1189 SLAL clips covered (~25% bins)
#      without letting 2.6x-tiled SLAL loops consume half of simulator resets.
#   3. A-1 goal-reaching transitions: --trans_goal_reaching directly targets f_b with wide smooth-L1
#      height/posture capture + height-gated velocity, rebalanced transition weights
#      (trans_sem=2.0, trans_amp=0.5, trans_alive=0.1), 50% hard/fast switches, and 25% cross-height pairing.
#
# Usage:
#   STAGE=finetune PROFILE=remote ./run_train_g1_head_flex_lafan_slal_interp_v2.sh g1_head_flex_lafan_slal_interp_v2_k80_lim30
#   STAGE=finetune PROFILE=local12g ./run_train_g1_head_flex_lafan_slal_interp_v2.sh g1_head_flex_lafan_slal_interp_v2_local
set -euo pipefail
cd "$(dirname "$0")"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}

RUN=${1:-g1_head_flex_lafan_slal_interp_v2_k80_lim30}
shift || true
[[ "$RUN" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid run name: $RUN"; exit 1; }

MOTION_FILE=${MOTION_FILE:-data/lafan1_slal_phys_cleaned_g1_head_flex_50hz.pkl}
SLAL_EVAL_FILE=${SLAL_EVAL_FILE:-data/slal_phys_cleaned_g1_head_flex_tiled_50hz.pkl}
[[ -f "$MOTION_FILE" ]] || { echo "Missing MOTION_FILE: $MOTION_FILE (run tools/build_lafan_slal_motion_lib.py first)"; exit 1; }
[[ -f "$SLAL_EVAL_FILE" ]] || { echo "Missing SLAL_EVAL_FILE: $SLAL_EVAL_FILE"; exit 1; }

STAGE=${STAGE:-finetune}
PROFILE=${PROFILE:-remote}
if [[ -z "${INIT_CKPT:-}" ]]; then
  if [[ -f "logs/g1_head_flex_lafan_slal_interp_ft_k80_lim30_20261216/last.pt" ]]; then
    INIT_CKPT="logs/g1_head_flex_lafan_slal_interp_ft_k80_lim30_20261216/last.pt"
  elif [[ -f "logs/g1_head_flex_lafan_slal_interp_ft_k80_lim30_20261216/ckpt_010000.pt" ]]; then
    INIT_CKPT="logs/g1_head_flex_lafan_slal_interp_ft_k80_lim30_20261216/ckpt_010000.pt"
  else
    INIT_CKPT="logs/g1_head_flex_a4_k80_lim30_20261215/last.pt"
  fi
fi

if [[ "$PROFILE" == "remote" ]]; then
  if [[ "$STAGE" == "finetune" ]]; then
    PROFILE_ARGS=(--num_envs 4096 --buffer_steps 1000 --wm_batch 2048 --pi_batch 4096 --iterations 10000 --ckpt_every 2000)
  else
    PROFILE_ARGS=(--num_envs 4096 --buffer_steps 1000 --wm_batch 2048 --pi_batch 4096 --iterations 15000 --ckpt_every 2000)
  fi
elif [[ "$PROFILE" == "local12g" ]]; then
  if [[ "$STAGE" == "finetune" ]]; then
    PROFILE_ARGS=(--num_envs 1024 --buffer_steps 1000 --wm_batch 512 --pi_batch 512 --iterations 12000 --ckpt_every 2000)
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
  # --reset_amp discards any SLAL-biased amp_disc/mix_critic from INIT_CKPT; 300-iter warmup fits fresh AMP on clean LAFAN1.
  STAGE_ARGS=(--init_from "$INIT_CKPT" --reset_amp --wm_only_iters 300 --amp_warmup_iters 300 --z_noise_warmup_iters 200 --lr 1.5e-4 --amp_lr 1e-4)
elif [[ "$STAGE" == "scratch" ]]; then
  STAGE_ARGS=(--wm_only_iters 500 --amp_warmup_iters 500 --z_noise_warmup_iters 2000 --lr 2e-4 --amp_lr 1e-4)
else
  echo "Unknown STAGE=$STAGE (expected 'finetune' or 'scratch')"
  exit 1
fi

ROUTE1_V2_ARGS=(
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
  --trans_amp_weight 0.5
  --trans_alive_weight 0.1
  --trans_semantic_weight 2.0
  --mix_hard_switch_prob 0.5
  --mix_cross_height_prob 0.25
  --mix_low_height 0.50
  --mix_high_height 0.65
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
' bash "logs/$RUN" "$SLAL_EVAL_FILE" "${ROUTE1_V2_ARGS[@]}" "${STAGE_ARGS[@]}" "${PROFILE_ARGS[@]}" "$@" > "logs/$RUN/stdout.log" 2>&1 < /dev/null &

LAUNCH_PID=$!
echo "$LAUNCH_PID" > "logs/$RUN/launcher.pid"
nohup bash -c 'while kill -0 "$1" 2>/dev/null; do date -Iseconds; nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader; free -m; sleep 60; done' bash "$LAUNCH_PID" > "logs/$RUN/resources.log" 2>&1 < /dev/null &
echo "Started g1_head_flex LAFAN+SLAL Route-1 v2 ($STAGE/$PROFILE, init=$INIT_CKPT) PID $LAUNCH_PID; log: logs/$RUN/stdout.log"
