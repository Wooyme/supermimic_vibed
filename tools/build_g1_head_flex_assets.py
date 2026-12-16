"""Build g1_head_flex MJCF, meshes, and robot config JSON aligned 1:1 with BFM-Zero's g1_29dof_head_flex.

Reads BFM-Zero's head_shell.json, head_flex.json, head_flex_manifest.json,
g1_29dof_hard_waist.yaml, and domain_rand.yaml, overlays the passive flexible capsule head
onto supermimic_vibed's g1_29dof.xml (rev_1_0 base, exact match to BFM-Zero's training USD),
and verifies total mass and inertial parity against BFM-Zero's manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from supermimic.head_shell import CapsuleShell, validate_shell_ranges
from supermimic.robot import G1_JOINT_NAMES

CONNECTOR = "head_flex_link"
SHELL_LINK = "head_shell_link"
PITCH_JOINT = "head_flex_pitch_joint"
ROLL_JOINT = "head_flex_roll_joint"


def _vec(values) -> str:
    return " ".join(f"{float(v):.12g}" for v in values)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_assets(bfm_zero: Path, *, copy_pkl: bool = False) -> dict:
    bfm_zero = bfm_zero.expanduser().resolve()
    g1_assets = bfm_zero / "humanoidverse" / "data" / "robots" / "g1"
    shell_spec_path = g1_assets / "head_shell.json"
    flex_spec_path = g1_assets / "head_flex.json"
    bfm_manifest_path = g1_assets / "head_flex_manifest.json"
    robot_yaml_path = bfm_zero / "humanoidverse" / "config" / "robot" / "g1" / "g1_29dof_hard_waist.yaml"
    dr_yaml_path = bfm_zero / "humanoidverse" / "config" / "domain_rand" / "domain_rand.yaml"

    for p in (shell_spec_path, flex_spec_path, bfm_manifest_path, robot_yaml_path, dr_yaml_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing BFM-Zero source file: {p}")

    shell_spec = json.loads(shell_spec_path.read_text())
    flex_spec = json.loads(flex_spec_path.read_text())
    bfm_manifest = json.loads(bfm_manifest_path.read_text())
    robot_cfg = yaml.safe_load(robot_yaml_path.read_text())["robot"]
    dr_cfg = yaml.safe_load(dr_yaml_path.read_text())["domain_rand"]

    shell = CapsuleShell(**{k: shell_spec[k] for k in ("height", "radius", "thickness", "mass")})
    head_shell_range = dr_cfg["head_shell_range"]
    validate_shell_ranges(head_shell_range)

    pivot = np.asarray(bfm_manifest["pivot_usd_torso"], dtype=float)
    com_in_link = np.asarray(bfm_manifest["shell_com_in_link"], dtype=float)
    expected_inertia = np.asarray(bfm_manifest["shell_inertia_at_com"], dtype=float)
    if not np.allclose(shell.inertia, expected_inertia, rtol=1e-6, atol=1e-9):
        raise ValueError(f"CapsuleShell inertia mismatch vs BFM-Zero manifest:\n{shell.inertia}\nvs\n{expected_inertia}")

    src_xml = REPO / "data" / "g1_description" / "g1_29dof.xml"
    src_meshes = REPO / "data" / "g1_description" / "meshes"
    if not src_xml.is_file() or not src_meshes.is_dir():
        raise FileNotFoundError(f"Missing base G1 MJCF/meshes in {src_xml.parent}")

    dst_desc = REPO / "data" / "g1_head_flex_description"
    dst_desc.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_meshes, dst_desc / "meshes", dirs_exist_ok=True)

    # Build g1_29dof_head_flex.xml from g1_29dof.xml (rev_1_0 base, exact match to BFM-Zero USD).
    tree = ET.parse(src_xml)
    root = tree.getroot()
    root.set("model", "g1_29dof_head_flex")

    torso = next(b for b in root.iter("body") if b.get("name") == "torso_link")
    head_body = next((b for b in torso.findall("body") if b.get("name") == "head_link"), None)
    if head_body is None:
        raise ValueError("Expected fixed child body 'head_link' inside 'torso_link'")
    # Remove old head visual and collision geoms, keeping head_link <inertial> so torso mass stays 7.817 kg.
    for geom in list(head_body.findall("geom")):
        head_body.remove(geom)

    joint_attrs = {
        "type": "hinge",
        "pos": "0 0 0",
        "stiffness": f"{flex_spec['stiffness']:.9g}",
        "damping": f"{flex_spec['damping']:.9g}",
    }
    if flex_spec.get("limit_deg") is not None:
        limit_rad = math.radians(float(flex_spec["limit_deg"]))
        joint_attrs["limited"] = "true"
        joint_attrs["range"] = f"{-limit_rad:.12g} {limit_rad:.12g}"
    connector = ET.SubElement(torso, "body", name=CONNECTOR, pos=_vec(pivot))
    ET.SubElement(
        connector,
        "inertial",
        pos="0 0 0",
        mass=f"{flex_spec['connector_mass']:.9g}",
        diaginertia=_vec([flex_spec["connector_inertia"]] * 3),
    )
    ET.SubElement(connector, "joint", name=PITCH_JOINT, axis="0 1 0", **joint_attrs)

    shell_body = ET.SubElement(connector, "body", name=SHELL_LINK, pos="0 0 0")
    ET.SubElement(
        shell_body,
        "inertial",
        pos=_vec(com_in_link),
        mass=f"{shell.mass:.9g}",
        diaginertia=_vec(np.diag(shell.inertia)),
    )
    ET.SubElement(shell_body, "joint", name=ROLL_JOINT, axis="1 0 0", **joint_attrs)
    ET.SubElement(
        shell_body,
        "geom",
        name="head_shell",
        type="capsule",
        pos=_vec(com_in_link),
        size=_vec([shell.radius, shell.half_length]),
        density="0",
        rgba="0.25 0.35 0.55 1",
    )

    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    ET.SubElement(contact, "exclude", body1="torso_link", body2=SHELL_LINK)

    ET.indent(tree, space="  ")
    header = "<!-- Generated by tools/build_g1_head_flex_assets.py from g1_29dof.xml + BFM-Zero head_flex spec. -->\n"
    dst_xml = dst_desc / "g1_29dof_head_flex.xml"
    dst_xml.write_text(header + ET.tostring(root, encoding="unicode") + "\n")

    # Verify with MuJoCo compilation and check mass & passive joint ordering.
    m = mujoco.MjModel.from_xml_path(str(dst_xml))
    jnames = [m.joint(i).name for i in range(1, m.njnt)]
    expected_joints = list(G1_JOINT_NAMES) + [PITCH_JOINT, ROLL_JOINT]
    if jnames != expected_joints:
        raise RuntimeError(f"Unexpected joint ordering: {jnames} != {expected_joints}")
    total_mass = float(m.body_mass.sum())
    expected_mass = float(bfm_manifest["rigid_body_mass_after"])
    # g1_29dof.xml has 2x 0.001 kg massless visual links (pelvis_contour_link, logo_link) = 0.002 kg.
    # Let's verify exact delta vs base g1_29dof.xml is shell.mass + connector_mass.
    m_base = mujoco.MjModel.from_xml_path(str(src_xml))
    added_mass = total_mass - float(m_base.body_mass.sum())
    expected_added = float(shell.mass + flex_spec["connector_mass"])
    if not math.isclose(added_mass, expected_added, rel_tol=0.0, abs_tol=1e-6):
        raise RuntimeError(f"Added mass mismatch: {added_mass} vs {expected_added}")
    if abs(total_mass - expected_mass) > 5e-3:
        raise RuntimeError(f"Total mass {total_mass:.6f} diverges from BFM-Zero manifest {expected_mass:.6f}")

    # Verify head shell world center at zero pose matches BFM-Zero USD.
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    torso_z = float(d.xpos[m.body("torso_link").id, 2])
    shell_geom_pos = d.geom_xpos[m.geom("head_shell").id]
    shell_rel_z = float(shell_geom_pos[2] - torso_z)
    expected_rel_z = float(pivot[2] + com_in_link[2])
    if not math.isclose(shell_rel_z, expected_rel_z, abs_tol=1e-6):
        raise RuntimeError(f"Head shell Z relative to torso mismatch: {shell_rel_z} vs {expected_rel_z}")

    # Write supermimic/configs/g1_head_flex.json matching BFM-Zero g1_29dof_hard_waist.yaml.
    if list(robot_cfg["dof_names"]) != list(G1_JOINT_NAMES):
        raise ValueError("BFM-Zero g1_29dof_hard_waist.yaml dof_names do not match G1_JOINT_NAMES")
    cfg_out = {
        "dof_names": list(robot_cfg["dof_names"]),
        "passive_joints": [PITCH_JOINT, ROLL_JOINT],
        "passive_bodies": [CONNECTOR, SHELL_LINK],
        "dof_vel_limit_list": [float(v) for v in robot_cfg["dof_vel_limit_list"]],
        "dof_effort_limit_list": [float(v) for v in robot_cfg["dof_effort_limit_list"]],
        "dof_armature_list": [float(v) for v in robot_cfg["dof_armature_list"]],
        "dof_joint_friction_list": [float(v) for v in robot_cfg["dof_joint_friction_list"]],
        "init_state": {
            "pos": [float(v) for v in robot_cfg["init_state"]["pos"]],
            "rot": [float(v) for v in robot_cfg["init_state"]["rot"]],
            "lin_vel": [float(v) for v in robot_cfg["init_state"]["lin_vel"]],
            "ang_vel": [float(v) for v in robot_cfg["init_state"]["ang_vel"]],
            "default_joint_angles": {k: float(v) for k, v in robot_cfg["init_state"]["default_joint_angles"].items()},
        },
        "control": {
            "control_type": str(robot_cfg["control"]["control_type"]),
            "stiffness": {k: float(v) for k, v in robot_cfg["control"]["stiffness"].items()},
            "damping": {k: float(v) for k, v in robot_cfg["control"]["damping"].items()},
            "action_scale": float(robot_cfg["control"]["action_scale"]),
            "action_clip_value": float(robot_cfg["control"]["action_clip_value"]),
            "action_rescale": bool(robot_cfg["control"]["action_rescale"]),
            "clip_torques": bool(robot_cfg["control"]["clip_torques"]),
        },
        "head_shell": {
            "height": float(shell_spec["height"]),
            "radius": float(shell_spec["radius"]),
            "thickness": float(shell_spec["thickness"]),
            "mass": float(shell_spec["mass"]),
            "com_in_link": [float(v) for v in com_in_link],
            "pivot_in_torso": [float(v) for v in pivot],
            "inertia_diag": [float(v) for v in np.diag(shell.inertia)],
        },
        "head_flex": {
            "pivot_above_shell_bottom": float(flex_spec["pivot_above_shell_bottom"]),
            "connector_mass": float(flex_spec["connector_mass"]),
            "connector_inertia": float(flex_spec["connector_inertia"]),
            "stiffness": float(flex_spec["stiffness"]),
            "damping": float(flex_spec["damping"]),
            "limit_deg": float(flex_spec["limit_deg"]) if flex_spec.get("limit_deg") is not None else None,
            "natural_frequency_hz": float(bfm_manifest["flex_dynamics"]["natural_frequency_hz"]),
            "damping_ratio": float(bfm_manifest["flex_dynamics"]["damping_ratio"]),
        },
        "head_shell_range": {k: [float(v[0]), float(v[1])] for k, v in head_shell_range.items()},
        "provenance": {
            "bfm_head_flex_manifest_sha256": _sha256(bfm_manifest_path),
            "bfm_head_shell_json_sha256": _sha256(shell_spec_path),
            "bfm_head_flex_json_sha256": _sha256(flex_spec_path),
            "bfm_hard_waist_yaml_sha256": _sha256(robot_yaml_path),
            "base_mjcf_sha256": _sha256(src_xml),
            "generated_mjcf_sha256": _sha256(dst_xml),
            "total_mass_kg": total_mass,
            "bfm_manifest_mass_kg": expected_mass,
        },
    }
    cfg_path = REPO / "supermimic" / "configs" / "g1_head_flex.json"
    cfg_path.write_text(json.dumps(cfg_out, indent=2) + "\n")

    if copy_pkl:
        src_pkl = bfm_zero / "humanoidverse" / "data" / "lafan_29dof_10s-clipped.pkl"
        if not src_pkl.is_file():
            raise FileNotFoundError(f"Missing PKL: {src_pkl}")
        shutil.copy2(src_pkl, REPO / "data" / "lafan_29dof_10s-clipped.pkl")

    return {
        "mjcf": str(dst_xml),
        "config": str(cfg_path),
        "total_mass_kg": total_mass,
        "bfm_manifest_mass_kg": expected_mass,
        "added_mass_kg": added_mass,
        "natural_frequency_hz": cfg_out["head_flex"]["natural_frequency_hz"],
        "damping_ratio": cfg_out["head_flex"]["damping_ratio"],
        "bfm_head_flex_manifest_sha256": cfg_out["provenance"]["bfm_head_flex_manifest_sha256"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bfm_zero", type=Path, nargs="?", default=REPO.parent.parent / "BFM-Zero")
    p.add_argument("--copy_pkl", action="store_true", help="Also copy BFM-Zero's lafan_29dof_10s-clipped.pkl into data/")
    args = p.parse_args()
    summary = build_assets(args.bfm_zero, copy_pkl=args.copy_pkl)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
