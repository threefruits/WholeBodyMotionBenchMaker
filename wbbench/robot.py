"""Autolife v2.2 kinematics in the generated VAMP model's order."""

import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import _vamp

DESCRIPTION = Path(__file__).resolve().parents[1] / "assets" / "autolife_description"
if os.getenv("AUTOLIFE_SIM"):
    DESCRIPTION = Path(os.environ["AUTOLIFE_SIM"]).resolve() / "src/autolife/autolife_description"
URDF = DESCRIPTION / "urdf/robot_v2_2.urdf"
TREE = ET.parse(URDF)
JOINTS = {j.get("name"): j for j in TREE.findall("joint")}
NAMES = [f"Joint_Ground_Vehicle_{c}" for c in "XYZ"] + _vamp.names[3:]
LOW, HIGH = [
    np.array([float(JOINTS[n].find("limit").get(k)) for n in NAMES]) for k in ("lower", "upper")
]
LOW = np.maximum(LOW, _vamp.lower)
HIGH = np.minimum(HIGH, np.add(_vamp.lower, _vamp.span))
# Command speed limits from autolife_motion/model.py in VAMP order.
SPEED = np.r_[0.9, 0.5, 1.6, np.deg2rad([40, 80, 40, 80] + [140] * 7 + [80] * 3 + [140] * 7)]
REST = np.zeros(24)
REST[[7, 10, 17, 20]] = [0.32, 1.45, -0.32, -1.45]
# Grasp center expressed in Link_Left_Wrist_Lower_to_Gripper.
TCP = np.array([0.215, -0.011, -0.03035])


def bounds(mobile):
    lo, hi = LOW.copy(), HIGH.copy()
    lo[:3], hi[:3] = ([-0.6, -1.0, -1.0], [0.28, 1.0, 1.0]) if mobile else (0, 0)
    lo[3:7], hi[3:7] = [0, 0, 0, -1.3], [1.01, 2.02, 1.46, 1.3]
    lo[14:17], hi[14:17] = -0.25, 0.25
    return lo, hi


def _chain():
    by_child = {j.find("child").get("link"): j for j in JOINTS.values()}
    link = "Link_Left_Wrist_Lower_to_Gripper"
    chain = []
    while link in by_child:
        j = by_child[link]
        link = j.find("parent").get("link")
        t = np.eye(4)
        origin = j.find("origin")
        t[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        t[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy"), sep=" ")
        ).as_matrix()
        if j.get("type") == "fixed":
            chain.append((t, None, None))
        else:
            i = NAMES.index(j.get("name"))
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            chain.append((t, i, axis))
    return chain[::-1]


CHAIN = _chain()


def fk(q):
    """World position and orientation of the hand for one q or an (N,24) array."""
    q = np.asarray(q)
    transform = np.eye(4)
    for origin, i, axis in CHAIN:
        transform = transform @ origin
        if i is None:
            continue
        joint = np.broadcast_to(np.eye(4), (*q.shape[:-1], 4, 4)).copy()
        v = q[..., i, None] * axis
        if i < 2:
            joint[..., :3, 3] = v
        else:
            joint[..., :3, :3] = Rotation.from_rotvec(v).as_matrix()
        transform = transform @ joint
    rot = transform[..., :3, :3]
    return transform[..., :3, 3] + rot @ TCP, rot


def ik(target, base_y, crouch=None):
    """Bounded whole-body IK, with a horizontal grasp and a tucked free arm."""
    q = REST.copy()
    q[1] = base_y
    q[17], q[18], q[20] = -0.55, 0.12, -2.15
    indices = [3, 5, 6, *range(7, 14)]
    lo, hi = (v[indices] for v in bounds(True))
    hi[1] = 0.45
    height = target[2]
    ankle = np.clip(1.65 - 1.25 * height, 0.05, 1.0) if crouch is None else crouch
    pref = np.array([ankle, 0.12, 0, -0.35, -0.2, 0, 1.45, 0, 0, 0])
    weights = np.array([1.6, 1.6, 0.7, 0.45, 0.8, 0.5, 0.6, 0.45, 0.55, 0.55])

    def residual(x):
        q[indices] = x
        q[4] = 2 * q[3]
        q[5] += q[3]
        p, r = fk(q)
        return np.r_[
            150 * (p - target),
            18 * (r[:, 0] - [1, 0, 0]),
            8 * (r[:, 2] - [0, 1, 0]),
            weights * (x - pref),
        ]

    fit = least_squares(residual, pref, bounds=(lo, hi), max_nfev=100)
    err = residual(fit.x)
    if np.linalg.norm(err[:3]) / 150 > 0.003 or np.linalg.norm(err[3:6]) / 18 > 0.05:
        raise ValueError(f"IK failed at {target}, residual {err[:6]}")
    return q.copy()


def carry_chain():
    """Pack the fixed vehicle transform into the next joint origin for native FK."""
    fixed = np.eye(4)
    origins, signs = [], []
    for origin, i, axis in CHAIN:
        fixed = fixed @ origin
        if i is None:
            continue
        if i < 2:
            if not np.allclose(fixed, np.eye(4)) or not np.array_equal(axis, np.eye(3)[i]):
                raise ValueError("unexpected planar base")
        else:
            if i != len(signs) + 2 or abs(axis[2]) != 1:
                raise ValueError("unexpected arm chain")
            origins.append(fixed[:3])
            signs.append(axis[2])
        fixed = np.eye(4)
    return np.array(origins), np.array(signs)


ORIGINS, SIGNS = carry_chain()


def configure_carry(world, tilt_deg, radius):
    if tilt_deg:
        world.carry(ORIGINS, SIGNS, TCP, np.deg2rad(tilt_deg), radius)
    else:
        world.unload()
