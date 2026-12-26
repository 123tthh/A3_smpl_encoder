"""Visual-only reference skeleton. These geoms never enter the physics model."""

import mujoco as mj
import numpy as np

from .pico import root

PARENT = [
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
    20,
    21,
]
LEFT = {1, 4, 7, 10, 13, 16, 18, 20, 22}
RIGHT = {2, 5, 8, 11, 14, 17, 19, 21, 23}
TEAL = np.array([0.16, 0.84, 0.82, 1.0], np.float32)
GOLD = np.array([1.0, 0.57, 0.17, 1.0], np.float32)
WHITE = np.array([0.85, 0.93, 1.0, 1.0], np.float32)


def offset(cam):
    a = np.deg2rad(cam.azimuth)
    return 1.66 * np.array([np.sin(a), -np.cos(a)])


def follow(cam, d, solo):
    target = d.qpos[:2] if solo else d.qpos[:2] - offset(cam) * 0.5
    cam.lookat[:2] += 0.1 * (target - cam.lookat[:2])


def skeleton(scene, cam, d, row):
    if row is None:
        return
    j = row[:72].reshape(24, 3)
    xyz = root(row[72:76]).apply(j - j[0])
    xyz[:, :2] += d.qpos[:2] - offset(cam)
    xyz[:, 2] += 0.055 - np.min(xyz[[7, 8, 10, 11], 2])
    for i, parent in enumerate(PARENT):
        color = TEAL if i in LEFT else GOLD if i in RIGHT else WHITE
        g = scene.geoms[scene.ngeom]
        radius = 0.092 if i == 15 else 0.033
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_SPHERE,
            np.full(3, radius),
            xyz[i],
            np.eye(3).ravel(),
            color,
        )
        g.emission = 0.24
        scene.ngeom += 1
        if parent >= 0:
            g = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                g,
                mj.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3),
                np.zeros(3),
                np.eye(3).ravel(),
                color,
            )
            mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.019, xyz[parent], xyz[i])
            g.emission = 0.16
            scene.ngeom += 1


def labels(solo):
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

    def text(s, x, y, color, size):
        return f"drawtext=fontfile={font}:text='{s}':fontcolor={color}:fontsize={size}:x={x}:y={y}"

    layers = [
        "drawbox=x=0:y=0:w=iw:h=64:color=0x0a1523@0.84:t=fill",
        text("A3 ULTRA    /    089", 535 if not solo else 36, 13, "white", 18),
        text(
            "ONNX   32 000     •     MUJOCO   50 Hz",
            535 if not solo else 36,
            38,
            "0xb5cbe0",
            13,
        ),
    ]
    if not solo:
        layers += [
            text("SMPL    /    REPLAY", 60, 13, "white", 18),
            text("LEFT", 60, 38, "0x53e7d9", 13),
            text("RIGHT", 123, 38, "0xffb365", 13),
        ]
    return ",".join(layers)
