#!/usr/bin/env bash
# Launch dedicated SLAL-only SuperMimic physics-cleaner training for g1_head_flex (k80_lim30).
#
# Uses closed-loop robot-relative goal tracking (decoupled_goal=False, z_hold=1, z_noise=0)
# with pelvis_y heading and nominal head-shell physics (--no_head_shell_dr) to maximize
# tracking fidelity and minimize XY/yaw drift when rolling out physics-cleaned SLAL motions.
#
# Usage:
#   ./run_train_g1_head_flex_slal.sh [run_name] [extra train.py args...]
set -euo pipefail
cd "$(dirname "$0")"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}

RUN=${1:-g1_head_flex_slal_cleaner_k80_lim30_20261215}
shift || true
[[ "$RUN" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid run name: $RUN"; exit 1; }

MOTION_FILE=${MOTION_FILE:-data/slal_g1_head_flex_50hz.pkl}
[[ -f "$MOTION_FILE" ]] || { echo "Missing motion file: $MOTION_FILE (run tools/build_slal_motion_lib.py first)"; exit 1; }

PROFILE=${PROFILE:-remote}
if [[ "$PROFILE" == "remote" ]]; then
  PROFILE_ARGS=(--num_envs 4096 --buffer_steps 1000 --wm_batch 2048 --pi_batch 4096 --iterations 10000 --ckpt_every 2000)
elif [[ "$PROFILE" == "local12g" ]]; then
  PROFILE_ARGS=(--num_envs 1024 --buffer_steps 1000 --wm_batch 512 --pi_batch 512 --iterations 20000 --ckpt_every 2000)
else
  echo "Unknown PROFILE=$PROFILE (expected 'remote' or 'local12g')"
  exit 1
fi

CLEANER_ARGS=(
  --robot g1_head_flex
  --motion_file "$MOTION_FILE"
  --z_dim 64
  --latent_mode sphere
  --heading_mode pelvis_y
  --z_hold_choices 1
  --no_head_shell_dr
  --amp bf16
)

mkdir -p "logs/$RUN"
.venv/bin/python tools/write_run_manifest.py "logs/$RUN" --robot g1_head_flex

nohup bash -c '
  set -euo pipefail
  RUN_DIR="$1"
  shift
  .venv/bin/python -u supermimic/train.py --log_dir "$RUN_DIR" "$@"
  .venv/bin/python -u supermimic/evaluate.py --run_dir "$RUN_DIR" --ckpt "$RUN_DIR/last.pt" --record "$RUN_DIR/traj.npz"
' bash "logs/$RUN" "${CLEANER_ARGS[@]}" "${PROFILE_ARGS[@]}" "$@" > "logs/$RUN/stdout.log" 2>&1 < /dev/null &

LAUNCH_PID=$!
echo "$LAUNCH_PID" > "logs/$RUN/launcher.pid"
nohup bash -c 'while kill -0 "$1" 2>/dev/null; do date -Iseconds; nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader; free -m; sleep 60; done' bash "$LAUNCH_PID" > "logs/$RUN/resources.log" 2>&1 < /dev/null &
echo "Started g1_head_flex SLAL cleaner ($PROFILE) PID $LAUNCH_PID; log: logs/$RUN/stdout.log"
