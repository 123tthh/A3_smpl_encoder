"""Compare named 29-DoF kinematics. Does not certify torque or hardware safety."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
from math import dist

BASE = Path(__file__).resolve().parents[1] / "third_party"
ASSETS = BASE / "sonic_for_a3/gear_sonic/data/assets/robot_description"
HEAD = {"head_yaw_joint", "head_pitch_joint"}


def vec(s):
    return tuple(map(float, s.split()))


def joints(path):
    tree = ET.parse(path)
    if path.suffix == ".urdf":
        return {j.get("name"): (vec(j.find("axis").get("xyz")), vec(j.find("origin").get("xyz")),
                                (float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))))
                for j in tree.findall(".//joint") if j.get("type") == "revolute" and j.get("name") not in HEAD}
    return {j.get("name"): (vec(j.get("axis")), vec(body.get("pos", "0 0 0")), vec(j.get("range")))
            for body in tree.findall(".//worldbody//body") for j in body.findall("joint")
            if j.get("type") != "free" and j.get("name") not in HEAD and j.get("range")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extra", nargs="*", type=Path)
    base = joints(ASSETS / "mjcf/a3_motion_skeleton.xml")
    for path in [BASE / "soma-retargeter/soma_retargeter/assets/robotics/agibot/a3/desc/agibot-a3t3.urdf",
                 ASSETS / "urdf/a3/a3_089_rigid_foot.urdf", *parser.parse_args().extra]:
        target = joints(path)
        print(path.name, f"matching names {len(base.keys() & target.keys())}/{len(base)}",
              "missing", sorted(base.keys() - target.keys()))
        for i, field in enumerate(("axis", "offset", "range")):
            delta = {key: dist(base[key][i], target[key][i]) for key in base.keys() & target.keys()}
            print(field, "max L2", max(delta.values(), default=None),
                  "differ > 1e-4", sorted(k for k in delta if delta[k] > 0.0001))
