#!/usr/bin/env bash
# Launch SuperMimic A4 decoupled spherical-latent base model training for g1_head_flex
# (1:1 aligned with BFM-Zero's g1_29dof_head_flex robot, hard-waist PD, and head-shell DR).
#
# Usage:
#   PROFILE=remote   ./run_train_g1_head_flex.sh g1_head_flex_a4_v1 [extra train.py args...]
#   PROFILE=local12g ./run_train_g1_head_flex.sh g1_head_flex_a4_local [extra train.py args...]
set -euo pipefail
cd "$(dirname "$0")"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}

RUN=${1:-g1_head_flex_a4_v1}
shift || true
[[ "$RUN" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid run name: $RUN"; exit 1; }

PROFILE=${PROFILE:-remote}
if [[ "$PROFILE" == "remote" ]]; then
  PROFILE_ARGS=(--num_envs 4096 --buffer_steps 1000 --wm_batch 2048 --pi_batch 4096 --iterations 10000 --ckpt_every 2000)
elif [[ "$PROFILE" == "local12g" ]]; then
  PROFILE_ARGS=(--num_envs 1024 --buffer_steps 1000 --wm_batch 512 --pi_batch 512 --iterations 20000 --ckpt_every 2000)
else
  echo "Unknown PROFILE=$PROFILE (expected 'remote' or 'local12g')"
  exit 1
fi

A4_ARGS=(
  --robot g1_head_flex
  --z_dim 64
  --latent_mode sphere
  --heading_mode pelvis_y
  --decoupled_goal
  --z_noise_cos 0.03
  --z_noise_warmup_iters 2000
  --z_unif_weight 0.001
  --z_hold_choices 1,4
)

mkdir -p "logs/$RUN"
.venv/bin/python tools/write_run_manifest.py "logs/$RUN" --robot g1_head_flex

nohup bash -c '
  set -euo pipefail
  RUN_DIR="$1"
  shift
  .venv/bin/python -u supermimic/train.py --log_dir "$RUN_DIR" "$@"
  .venv/bin/python -u supermimic/evaluate.py --run_dir "$RUN_DIR" --ckpt "$RUN_DIR/last.pt" --record "$RUN_DIR/traj.npz"
  .venv/bin/python -u tools/eval_latent_probe.py --ckpt "$RUN_DIR/last.pt" --out "$RUN_DIR/probe_report.json" --suite all
' bash "logs/$RUN" "${A4_ARGS[@]}" "${PROFILE_ARGS[@]}" "$@" > "logs/$RUN/stdout.log" 2>&1 < /dev/null &

LAUNCH_PID=$!
echo "$LAUNCH_PID" > "logs/$RUN/launcher.pid"
nohup bash -c 'while kill -0 "$1" 2>/dev/null; do date -Iseconds; nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader; free -m; sleep 60; done' bash "$LAUNCH_PID" > "logs/$RUN/resources.log" 2>&1 < /dev/null &
echo "Started g1_head_flex ($PROFILE) PID $LAUNCH_PID; log: logs/$RUN/stdout.log"
