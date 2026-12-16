"""Record the inputs and native runtime for a reproducible training run."""
import argparse
import hashlib
import importlib.metadata as meta
import json
import platform
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--robot", choices=["h180", "g1", "g1_head_flex"], default="h180")
args = ap.parse_args()

out = args.out
out.mkdir(parents=True, exist_ok=True)

if args.robot == "h180":
    files = [
        root / "data/lafan_h180_10s-clipped.pkl",
        root / "data/h180_description/h180_29dof.xml",
        root / "supermimic/configs/h180.json",
    ]
    files += sorted((root / "data/h180_description/meshes_lowpoly").glob("*"))
elif args.robot == "g1_head_flex":
    files = [
        root / "data/g1_head_flex_description/g1_29dof_head_flex.xml",
        root / "data/g1_head_flex_usd/g1_29dof_head_flex/g1_29dof_head_flex.usda",
        root / "supermimic/configs/g1_head_flex.json",
    ]
    files += sorted((root / "data/g1_head_flex_description/meshes").glob("*"))
else:
    files = [
        root / "data/g1_description/g1_29dof.xml",
        root / "data/g1_usd/g1_29dof/g1_29dof.usda",
    ]

files = [p for p in files if p.is_file()]
packages = {x: meta.version(x) for x in ["torch", "warp-lang", "mujoco", "mujoco-warp", "newton", "joblib"]}
record = {
    "robot": args.robot,
    "python": sys.version,
    "platform": platform.platform(),
    "packages": packages,
    "sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    "isaaclab_commit": subprocess.check_output(["git", "-C", str(root / "IsaacLab"), "rev-parse", "HEAD"], text=True).strip(),
    "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], text=True),
}
(out / "run_manifest.json").write_text(json.dumps(record, indent=2) + "\n")
