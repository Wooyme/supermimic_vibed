"""Unitree G1 (29 DoF) articulation, following BeyondMimic's actuator model.

The URDF is the one the LAFAN1 motions were retargeted to (g1_29dof_rev_1_0). Joint drives are
implicit PD with a 10 Hz natural frequency and damping ratio 2 on the reflected motor armature, and
the action scale is 0.25 * effort_limit / stiffness, as in BeyondMimic.
"""

from __future__ import annotations

import json
import os
import re

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
URDF_PATH = os.path.join(DATA_DIR, "g1_description", "g1_29dof_rev_1_0.urdf")
MJCF_PATH = os.path.join(DATA_DIR, "g1_description", "g1_29dof.xml")
USD_DIR = os.path.join(DATA_DIR, "g1_usd")
USD_PATH = os.path.join(USD_DIR, "g1_29dof", "g1_29dof.usda")

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz
DAMPING_RATIO = 2.0


def _kp(arm):
    return arm * NATURAL_FREQ**2


def _kd(arm):
    return 2.0 * DAMPING_RATIO * arm * NATURAL_FREQ


# Joint order of the LAFAN1 retarget CSVs (Unitree SDK order).
G1_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]  # fmt: skip

# BeyondMimic's tracked bodies; the anchor/root is the pelvis.
TRACKED_BODIES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]  # fmt: skip

# Per-joint (effort limit, velocity limit, armature) by motor type.
_M5020 = (25.0, 37.0, ARMATURE_5020)
_M4010 = (5.0, 22.0, ARMATURE_4010)
JOINT_MOTORS = {
    "hip_pitch": (88.0, 32.0, ARMATURE_7520_14),
    "hip_roll": (139.0, 20.0, ARMATURE_7520_22),
    "hip_yaw": (88.0, 32.0, ARMATURE_7520_14),
    "knee": (139.0, 20.0, ARMATURE_7520_22),
    "ankle_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "ankle_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_yaw": (88.0, 32.0, ARMATURE_7520_14),
    "waist_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "shoulder_pitch": _M5020,
    "shoulder_roll": _M5020,
    "shoulder_yaw": _M5020,
    "elbow": _M5020,
    "wrist_roll": _M5020,
    "wrist_pitch": _M4010,
    "wrist_yaw": _M4010,
}


def motor_of(joint_name: str) -> tuple[float, float, float]:
    key = joint_name.replace("left_", "").replace("right_", "").replace("_joint", "")
    return JOINT_MOTORS[key]


def action_scale(joint_name: str) -> float:
    effort, _, arm = motor_of(joint_name)
    return 0.25 * effort / _kp(arm)


DEFAULT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}


ROBOT_CHOICES = ("g1", "h180", "g1_head_flex")


def default_joint_pos_list(robot: str = "g1") -> list[float]:
    if robot == "h180":
        return [H180_DATA["init_state"]["default_joint_angles"][n] for n in G1_JOINT_NAMES]
    if robot == "g1_head_flex":
        data = _get_g1_head_flex_data()
        return [data["init_state"]["default_joint_angles"][n] for n in G1_JOINT_NAMES]

    out = []
    for name in G1_JOINT_NAMES:
        val = 0.0
        for pat, v in DEFAULT_JOINT_POS.items():
            if re.fullmatch(pat, name):
                val = v
        out.append(val)
    return out


def _actuators():
    from isaaclab.actuators import ImplicitActuatorCfg

    acts = {}
    for name in G1_JOINT_NAMES:
        effort, vel, arm = motor_of(name)
        acts[name.replace("_joint", "")] = ImplicitActuatorCfg(
            joint_names_expr=[name],
            effort_limit_sim=effort,
            velocity_limit_sim=vel,
            stiffness=_kp(arm),
            damping=_kd(arm),
            armature=arm,
        )
    return acts


_G1_CFG_CACHE = None


def _get_g1_cfg():
    global _G1_CFG_CACHE
    if _G1_CFG_CACHE is None:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import ArticulationCfg

        _G1_CFG_CACHE = ArticulationCfg(
            # USD generated by tools/urdf_to_mjcf.py + tools/mjcf_to_usd.py (the kit-less importers cannot
            # register PhysxSchema inside a running Isaac Lab process, so conversion is a separate step).
            spawn=sim_utils.UsdFileCfg(
                usd_path=USD_PATH,
                variants={"Physics": "mujoco"},
                activate_contact_sensors=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, linear_damping=0.0, angular_damping=0.0),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.76), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}),
            soft_joint_pos_limit_factor=0.9,
            actuators=_actuators(),
        )
    return _G1_CFG_CACHE


def __getattr__(name: str):
    if name == "G1_CFG":
        return _get_g1_cfg()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# H180 parameters copied from BFM-Zero's h180_29dof.yaml. Armatures/gains are
# estimates in that source; keep them explicit for reproducibility.
with open(os.path.join(os.path.dirname(__file__), "configs", "h180.json")) as _f:
    H180_DATA = json.load(_f)

_G1_HEAD_FLEX_DATA_CACHE = None


def _get_g1_head_flex_data() -> dict:
    global _G1_HEAD_FLEX_DATA_CACHE
    if _G1_HEAD_FLEX_DATA_CACHE is None:
        cfg_path = os.path.join(os.path.dirname(__file__), "configs", "g1_head_flex.json")
        with open(cfg_path) as f:
            _G1_HEAD_FLEX_DATA_CACHE = json.load(f)
    return _G1_HEAD_FLEX_DATA_CACHE


def g1_head_flex_config() -> dict:
    return _get_g1_head_flex_data()


def passive_joint_names(robot: str = "g1") -> list[str]:
    if robot == "g1_head_flex":
        return list(_get_g1_head_flex_data()["passive_joints"])
    return []


def passive_body_names(robot: str = "g1") -> list[str]:
    if robot == "g1_head_flex":
        return list(_get_g1_head_flex_data()["passive_bodies"])
    return []


def has_head_shell_dr(robot: str = "g1") -> bool:
    return robot == "g1_head_flex"


def robot_state_dim(robot: str = "g1") -> int:
    return 13 + 2 * (len(G1_JOINT_NAMES) + len(passive_joint_names(robot)))


def robot_xi_dim(robot: str = "g1") -> int:
    from .head_shell import HEAD_SHELL_DR_DIM

    return 33 + (HEAD_SHELL_DR_DIM if has_head_shell_dr(robot) else 0)


def mjcf_path(robot="g1"):
    if robot == "g1":
        return MJCF_PATH
    if robot == "h180":
        return os.path.join(DATA_DIR, "h180_description", "h180_29dof.xml")
    if robot == "g1_head_flex":
        return os.path.join(DATA_DIR, "g1_head_flex_description", "g1_29dof_head_flex.xml")
    raise ValueError(f"Unknown robot: {robot}")


def robot_action_scale(name, robot="g1"):
    if robot == "g1":
        return action_scale(name)
    if robot == "h180":
        data = H180_DATA
    elif robot == "g1_head_flex":
        data = _get_g1_head_flex_data()
    else:
        raise ValueError(f"Unknown robot: {robot}")
    i = G1_JOINT_NAMES.index(name)
    key = name.replace("left_", "").replace("right_", "").removesuffix("_joint")
    return float(data["control"]["action_scale"]) * data["dof_effort_limit_list"][i] / data["control"]["stiffness"][key]


def robot_pd_params(robot: str = "g1") -> tuple[list[float], list[float], list[float]]:
    """Return per-joint ``(stiffness, damping, effort_limit)`` in ``G1_JOINT_NAMES`` order.

    Matches :func:`articulation_config` 1:1 so analytic PD torque regularization in :mod:`supermimic.mdp`
    uses the exact actuator gains and effort limits simulated in MuJoCo-Warp.
    """
    if robot == "g1":
        kp, kd, eff = [], [], []
        for name in G1_JOINT_NAMES:
            effort, _, arm = motor_of(name)
            kp.append(float(_kp(arm)))
            kd.append(float(_kd(arm)))
            eff.append(float(effort))
        return kp, kd, eff
    if robot == "h180":
        data = H180_DATA
    elif robot == "g1_head_flex":
        data = _get_g1_head_flex_data()
    else:
        raise ValueError(f"Unknown robot: {robot}")
    kp, kd, eff = [], [], []
    for i, name in enumerate(G1_JOINT_NAMES):
        key = name.replace("left_", "").replace("right_", "").removesuffix("_joint")
        kp.append(float(data["control"]["stiffness"][key]))
        kd.append(float(data["control"]["damping"][key]))
        eff.append(float(data["dof_effort_limit_list"][i]))
    return kp, kd, eff


_TOTAL_MASS_CACHE: dict[str, float] = {}


def robot_total_mass_kg(robot: str = "g1") -> float:
    """Return total robot mass in kg (used to normalize ground reaction forces in bodyweight units)."""
    cached = _TOTAL_MASS_CACHE.get(robot)
    if cached is not None:
        return cached
    if robot == "g1_head_flex":
        prov = _get_g1_head_flex_data().get("provenance", {})
        if "total_mass_kg" in prov:
            mass = float(prov["total_mass_kg"])
            _TOTAL_MASS_CACHE[robot] = mass
            return mass
    import mujoco

    m = mujoco.MjModel.from_xml_path(mjcf_path(robot))
    mass = float(m.body_mass.sum())
    _TOTAL_MASS_CACHE[robot] = mass
    return mass


def articulation_config(robot="g1"):
    g1_cfg = _get_g1_cfg()
    if robot == "g1":
        return g1_cfg
    if robot not in ("h180", "g1_head_flex"):
        raise ValueError(robot)
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    data = H180_DATA if robot == "h180" else _get_g1_head_flex_data()
    acts = {}
    for i, name in enumerate(G1_JOINT_NAMES):
        key = name.replace("left_", "").replace("right_", "").removesuffix("_joint")
        acts[name] = ImplicitActuatorCfg(
            joint_names_expr=[name],
            effort_limit_sim=data["dof_effort_limit_list"][i],
            velocity_limit_sim=data["dof_vel_limit_list"][i],
            stiffness=data["control"]["stiffness"][key],
            damping=data["control"]["damping"][key],
            armature=data["dof_armature_list"][i],
            friction=data["dof_joint_friction_list"][i],
        )
    joint_pos = dict(data["init_state"]["default_joint_angles"])
    if robot == "g1_head_flex":
        flex = data["head_flex"]
        for pname in data["passive_joints"]:
            acts[pname] = ImplicitActuatorCfg(
                joint_names_expr=[pname],
                effort_limit_sim=1e6,
                velocity_limit_sim=1e6,
                stiffness=float(flex["stiffness"]),
                damping=float(flex["damping"]),
                armature=0.0,
                friction=0.0,
            )
            joint_pos[pname] = 0.0
    cfg = g1_cfg.copy()
    cfg.spawn = g1_cfg.spawn.copy()
    if robot == "h180":
        cfg.spawn.usd_path = os.path.join(DATA_DIR, "h180_usd", "h180_29dof", "h180_29dof.usda")
    else:
        cfg.spawn.usd_path = os.path.join(DATA_DIR, "g1_head_flex_usd", "g1_29dof_head_flex", "g1_29dof_head_flex.usda")
    pos = tuple(float(v) for v in data["init_state"]["pos"])
    cfg.init_state = ArticulationCfg.InitialStateCfg(pos=pos, joint_pos=joint_pos, joint_vel={".*": 0.0})
    cfg.actuators = acts
    return cfg
