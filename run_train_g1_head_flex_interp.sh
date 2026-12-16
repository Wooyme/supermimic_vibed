#!/usr/bin/env bash
# Launch Route-1 SuperMimic spherical-latent interpolation training (Latent Mixup + Differentiable AMP)
# for g1_head_flex (compatible 1:1 with FsmPrior and Holosoma 64-D spherical loaders).
#
# Usage:
#   # Stage-2 fine-tune from existing A4 checkpoint (recommended, ~20-30 min on remote GPU):
#   STAGE=finetune PROFILE=remote ./run_train_g1_head_flex_interp.sh g1_head_flex_interp_ft_v1
#
#   # Train from scratch (10000 iters):
#   STAGE=scratch PROFILE=remote ./run_train_g1_head_flex_interp.sh g1_head_flex_interp_v1
#
#   # Local 12 GB GPU profile:
#   STAGE=finetune PROFILE=local12g ./run_train_g1_head_flex_interp.sh g1_head_flex_interp_local
set -euo pipefail
cd "$(dirname "$0")"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}

RUN=${1:-g1_head_flex_interp_v1}
shift || true
[[ "$RUN" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid run name: $RUN"; exit 1; }

STAGE=${STAGE:-finetune}
PROFILE=${PROFILE:-remote}
INIT_CKPT=${INIT_CKPT:-logs/g1_head_flex_a4_k80_lim30_20261215/last.pt}

if [[ "$PROFILE" == "remote" ]]; then
  if [[ "$STAGE" == "finetune" ]]; then
    PROFILE_ARGS=(--num_envs 4096 --buffer_steps 1000 --wm_batch 2048 --pi_batch 4096 --iterations 5000 --ckpt_every 1000)
  else
    PROFILE_ARGS=(--num_envs 4096 --buffer_steps 1000 --wm_batch 2048 --pi_batch 4096 --iterations 10000 --ckpt_every 2000)
  fi
elif [[ "$PROFILE" == "local12g" ]]; then
  if [[ "$STAGE" == "finetune" ]]; then
    PROFILE_ARGS=(--num_envs 1024 --buffer_steps 1000 --wm_batch 512 --pi_batch 512 --iterations 6000 --ckpt_every 1000)
  else
    PROFILE_ARGS=(--num_envs 1024 --buffer_steps 1000 --wm_batch 512 --pi_batch 512 --iterations 20000 --ckpt_every 2000)
  fi
else
  echo "Unknown PROFILE=$PROFILE (expected 'remote' or 'local12g')"
  exit 1
fi

STAGE_ARGS=()
if [[ "$STAGE" == "finetune" ]]; then
  [[ -f "$INIT_CKPT" ]] || { echo "Missing INIT_CKPT: $INIT_CKPT"; exit 1; }
  STAGE_ARGS=(--init_from "$INIT_CKPT" --wm_only_iters 200 --amp_warmup_iters 200 --z_noise_warmup_iters 0 --lr 1e-4 --amp_lr 1e-4)
elif [[ "$STAGE" == "scratch" ]]; then
  STAGE_ARGS=(--wm_only_iters 500 --amp_warmup_iters 500 --z_noise_warmup_iters 2000 --lr 2e-4 --amp_lr 1e-4)
else
  echo "Unknown STAGE=$STAGE (expected 'finetune' or 'scratch')"
  exit 1
fi

ROUTE1_ARGS=(
  --robot g1_head_flex
  --z_dim 64
  --latent_mode sphere
  --heading_mode pelvis_y
  --decoupled_goal
  --z_noise_cos 0.03
  --z_noise_warmup_iters 2000
  --z_unif_weight 0.001
  --z_hold_choices 1,4
  --mix_frac 0.30
  --mix_mode_probs 0.4,0.4,0.2
  --sim_mix_frac 0.10
  --amp_weight 1.0
  --track_amp_weight 0.0
  --mix_alive_weight 0.5
  --mix_semantic_mode blend
  --mix_semantic_weight 0.5
  --mix_min_height 0.10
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
  shift
  .venv/bin/python -u supermimic/train.py --log_dir "$RUN_DIR" "$@"
  .venv/bin/python -u supermimic/evaluate.py --run_dir "$RUN_DIR" --ckpt "$RUN_DIR/last.pt" --record "$RUN_DIR/traj.npz"
  .venv/bin/python -u tools/eval_latent_probe.py --ckpt "$RUN_DIR/last.pt" --out "$RUN_DIR/probe_report.json" --record_interp "$RUN_DIR/interp_traj.npz" --suite all
' bash "logs/$RUN" "${ROUTE1_ARGS[@]}" "${STAGE_ARGS[@]}" "${PROFILE_ARGS[@]}" "$@" > "logs/$RUN/stdout.log" 2>&1 < /dev/null &

LAUNCH_PID=$!
echo "$LAUNCH_PID" > "logs/$RUN/launcher.pid"
nohup bash -c 'while kill -0 "$1" 2>/dev/null; do date -Iseconds; nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader; free -m; sleep 60; done' bash "$LAUNCH_PID" > "logs/$RUN/resources.log" 2>&1 < /dev/null &
echo "Started g1_head_flex Route-1 interp ($STAGE/$PROFILE) PID $LAUNCH_PID; log: logs/$RUN/stdout.log"
