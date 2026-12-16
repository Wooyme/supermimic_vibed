#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
UV=${UV:-$HOME/.local/bin/uv}
[ -d IsaacLab ] || git clone https://github.com/isaac-sim/IsaacLab.git IsaacLab
git -C IsaacLab checkout 46d6cc3d7b115906fad12efd372fbf69f4e3d3ed
UV_PROJECT_ENVIRONMENT="$PWD/.venv" "$UV" sync --project IsaacLab --frozen --extra importers --extra test
"$UV" pip install --python .venv/bin/python joblib
