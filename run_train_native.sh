#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}
RUN=${1:-h180_main}
shift || true
[[ "$RUN" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid run name'; exit 1; }
mkdir -p "logs/$RUN"
 .venv/bin/python tools/write_run_manifest.py "logs/$RUN"
nohup bash -c 'set -e; .venv/bin/python -u supermimic/train.py --robot h180 --motion_file data/lafan_h180_10s-clipped.pkl --num_envs 1024 --buffer_steps 1000 --wm_batch 512 --pi_batch 512 --max_train_seconds 7200 --log_dir "$1" "${@:2}"; .venv/bin/python -u supermimic/evaluate.py --run_dir "$1" --ckpt "$1/last.pt"' bash "logs/$RUN" "$@" > "logs/$RUN/stdout.log" 2>&1 < /dev/null &
LAUNCH_PID=$!
echo "$LAUNCH_PID" > "logs/$RUN/launcher.pid"
nohup bash -c 'while kill -0 "$1" 2>/dev/null; do date -Iseconds; nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader; free -m; sleep 60; done' bash "$LAUNCH_PID" > "logs/$RUN/resources.log" 2>&1 < /dev/null &
echo "Started PID $LAUNCH_PID; log: logs/$RUN/stdout.log"
