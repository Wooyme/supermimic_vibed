"""Convert a robot MJCF to USD with the standalone Isaac Sim MJCF importer (no Kit)."""
import argparse
import os
import tempfile
import xml.etree.ElementTree as ET

from pxr import Plug

here = os.path.dirname(os.path.abspath(__file__))
import isaacsim.asset.importer.utils.impl as _iu

Plug.Registry().RegisterPlugins(os.path.join(os.path.dirname(_iu.__file__), "schemas"))
from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig

PASSIVE_FLEX_JOINTS = {"head_flex_pitch_joint", "head_flex_roll_joint"}


def _prepare_usd_mjcf(src: str, strip_passive_gains: bool) -> tuple[str, str | None]:
    """Optionally write a sibling temp MJCF with passive joint stiffness/damping zeroed.

    In Newton/MJWarp, passive flex joints are actuated by ImplicitActuatorCfg(target=0) so
    stiffness/damping can be randomized per env through IsaacLab's public API. Zeroing the
    native MJCF spring-damper attributes before USD import prevents double-counting.
    """
    if not strip_passive_gains:
        return src, None
    tree = ET.parse(src)
    root = tree.getroot()
    for jnt in root.iter("joint"):
        if jnt.get("name") in PASSIVE_FLEX_JOINTS:
            jnt.set("stiffness", "0")
            jnt.set("damping", "0")
    stem = os.path.splitext(os.path.basename(src))[0]
    tmp_dir = tempfile.mkdtemp(prefix=f".{stem}_usd_", dir=os.path.dirname(src))
    # Keep identical basename so MJCFImporter names the output folder/USD g1_29dof_head_flex.usda.
    # Fix meshdir to point back to parent directory where meshes/ lives.
    comp = root.find("compiler")
    if comp is not None and comp.get("meshdir") in ("./", ".", ""):
        comp.set("meshdir", "../")
    tmp_xml = os.path.join(tmp_dir, os.path.basename(src))
    tree.write(tmp_xml, encoding="unicode")
    return tmp_xml, tmp_dir


ap = argparse.ArgumentParser()
ap.add_argument("--robot", choices=["g1", "h180", "g1_head_flex"], default="g1")
a = ap.parse_args()
strip_passive = False
if a.robot == "g1":
    src = os.path.join(here, "..", "data", "g1_description", "g1_29dof.xml")
    dst = os.path.join(here, "..", "data", "g1_usd")
elif a.robot == "h180":
    src = os.path.join(here, "..", "data", "h180_description", "h180_29dof.xml")
    dst = os.path.join(here, "..", "data", "h180_usd")
else:
    src = os.path.join(here, "..", "data", "g1_head_flex_description", "g1_29dof_head_flex.xml")
    dst = os.path.join(here, "..", "data", "g1_head_flex_usd")
    strip_passive = True

import shutil
src_for_import, tmp_dir = _prepare_usd_mjcf(os.path.normpath(src), strip_passive)
try:
    cfg = MJCFImporterConfig(mjcf_path=os.path.normpath(src_for_import), usd_path=os.path.normpath(dst))
    print(MJCFImporter(cfg).import_mjcf())
finally:
    if tmp_dir is not None:
        shutil.rmtree(tmp_dir, ignore_errors=True)
