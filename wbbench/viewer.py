"""Kinematic PyBullet playback. Use DIRECT for a headless preview."""

import time
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import pybullet as pb
from PIL import Image

from . import point_view
from .dynamic import PAYLOAD_RADIUS, TICK, person, swept_cloud
from .robot import NAMES, TREE, URDF, fk
from .suite import tasks


def _write_finish_mesh(dae, obj):
    """Keep Autolife's per-corner UVs and normals through PyBullet's OBJ reader."""
    root = ET.parse(dae)
    mesh = root.find(".//{*}mesh")
    triangles = mesh.find("{*}triangles")
    layout = {n.get("semantic"): int(n.get("offset")) for n in triangles.findall("{*}input")}
    if set(layout) != {"VERTEX", "NORMAL", "TEXCOORD"}:
        raise ValueError(f"Unexpected Autolife triangle layout in {dae}")
    corners = np.fromstring(triangles.findtext("{*}p"), sep=" ", dtype=int).reshape(-1, 3)
    with obj.open("w") as f:
        for key, tag, size in [("p", "v", 3), ("uv", "vt", 2), ("n", "vn", 3)]:
            values = mesh.findtext(f"{{*}}source[@id='{key}']/{{*}}float_array")
            source = np.fromstring(values, sep=" ").reshape(-1, size)
            np.savetxt(f, source, fmt=tag + " %.9g" * size)
        order = [layout[k] for k in ("VERTEX", "TEXCOORD", "NORMAL")]
        np.savetxt(f, corners[:, order].reshape(-1, 9) + 1, fmt="f" + " %d/%d/%d" * 3)
    texture = dae.parent / root.findtext(".//{*}image/{*}init_from")
    if not texture.is_file():
        raise FileNotFoundError(f"Missing Autolife texture {texture}")
    return texture


def load_robot():
    tree = deepcopy(TREE)
    for link in tree.findall("link"):
        # PyBullet otherwise aliases all of the URDF's unnamed STL materials.
        for material in link.findall("visual/material"):
            if not material.get("name"):
                material.set("name", link.get("name"))
        for node in link.findall("collision"):
            link.remove(node)
        if link.find("inertial") is None:
            link.append(
                ET.fromstring(
                    '<inertial><mass value="0"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>'
                )
            )
    textures = {}
    with TemporaryDirectory() as d:
        for link in tree.findall("link"):
            for node in link.findall("visual/geometry/mesh"):
                mesh = Path(
                    node.get("filename").replace(
                        "package://autolife_description", str(URDF.parents[1])
                    )
                )
                if mesh.suffix.lower() == ".dae":
                    obj = Path(d) / mesh.with_suffix(".obj").name
                    textures[link.get("name")] = _write_finish_mesh(mesh, obj)
                    mesh = obj
                node.set("filename", str(mesh))
        model = Path(d) / "robot.urdf"
        tree.write(model)
        robot = pb.loadURDF(str(model), useFixedBase=True)
    texture_ids = {path: pb.loadTexture(str(path)) for path in set(textures.values())}
    indices = {}
    for i in range(pb.getNumJoints(robot)):
        joint = pb.getJointInfo(robot, i)
        indices[joint[1].decode()] = i
        link_name = joint[12].decode()
        if link_name in textures:
            pb.changeVisualShape(
                robot,
                i,
                rgbaColor=(1, 1, 1, 1),
                textureUniqueId=texture_ids[textures[link_name]],
                specularColor=(0.18, 0.18, 0.18),
            )

    def pose(q):
        for name, v in zip(NAMES, q):
            pb.resetJointState(robot, indices[name], v)

    return robot, pose


def shape(kind, pos, color, **params):
    visual = pb.createVisualShape(kind, rgbaColor=(*color, 1.0), **params)
    return pb.createMultiBody(baseVisualShapeIndex=visual, basePosition=pos)


def place(body, pos, quat=(0, 0, 0, 1)):
    pb.resetBasePositionAndOrientation(body, pos, quat)


def human(mobile, profile):
    # Kinematic capsule skeleton following the same joints as the human scans.
    links, _ = person(0, mobile, profile)
    groups = []
    for i, (a, b, r) in enumerate(links):
        color = (0.16, 0.52, 0.61) if i < 5 else (0.12, 0.21, 0.32)
        if i == 1:
            color = (0.82, 0.56, 0.39)
        n = 9 if i in (2, 3) else 1
        length = 0.10 if n > 1 else np.linalg.norm(np.subtract(b, a))
        ends = [shape(pb.GEOM_SPHERE, a, color, radius=r) for _ in range(max(2, n))]
        shaft = shape(pb.GEOM_CYLINDER, a, color, radius=r, length=length) if n == 1 else None
        groups.append((ends, shaft))
    item = shape(pb.GEOM_SPHERE, [0, 0, 0], (0.84, 0.24, 0.32), radius=0.045)

    def move(t):
        links, hand = person(t, mobile, profile)
        for (ends, shaft), (a, b, _) in zip(groups, links):
            delta = np.subtract(b, a)
            quat = np.r_[np.cross([0, 0, 1], delta), np.linalg.norm(delta) + delta[2]]
            if np.linalg.norm(quat) < 1e-9:
                quat = np.array([1, 0, 0, 0])
            for body, pos in zip(ends, np.linspace(a, b, len(ends))):
                place(body, pos)
            if shaft is not None:
                place(shaft, a + delta * 0.5, quat / np.linalg.norm(quat))
        place(item, hand + [0.03, 0, -0.04])

    return move


def play(path, save=None, cloud=True, opacity=0.65):
    with np.load(path) as data:
        ts, q, arrivals = data["t"], data["q"], data["arrivals"]
        suite = "hard" if str(data["case"]).startswith("hard-") else "baseline"
        task = next(x for x in tasks(suite) if x.name == str(data["case"]))
        profile = task.variant + 1 if task.tilt_deg else 0
        dynamic = bool(data["dynamic"])
    if pb.connect(pb.DIRECT if save else pb.GUI) < 0:
        raise RuntimeError("No display. Use --save frame.png")
    try:
        if not save:
            pb.configureDebugVisualizer(pb.COV_ENABLE_RENDERING, 0)
        pb.configureDebugVisualizer(pb.COV_ENABLE_GUI, 0)
        pb.resetDebugVisualizerCamera(
            2.55, 50 if dynamic else -147, -22 if dynamic else -16, [0.3, 0.26, 0.94]
        )
        _, pose = load_robot()
        shape(pb.GEOM_BOX, [0, 0, -0.03], (0.83, 0.87, 0.91), halfExtents=[8, 8, 0.025])
        groups = point_view.scene_points(task) if cloud else []
        if cloud:
            if not save:
                pb.configureDebugVisualizer(pb.COV_ENABLE_SHADOWS, 0)
                point_view.gui_scene(groups, opacity)
        else:
            for box in task.boxes:
                a, b = np.array(box.low), np.array(box.high)
                color = (
                    (0.74, 0.56, 0.35)
                    if box.name in ("worktop", "shelf", "tray", "riser")
                    else (0.38, 0.48, 0.56)
                )
                if box.name in ("bin", "crate", "carton", "stock", "espresso machine"):
                    color = (0.75, 0.32, 0.17)
                shape(pb.GEOM_BOX, (a + b) / 2, color, halfExtents=(b - a) / 2)
        for target, color in zip(task.targets, [(0.07, 0.75, 0.52), (0.94, 0.38, 0.12)]):
            shape(pb.GEOM_SPHERE, target, color, radius=0.022)
        if dynamic or task.tilt_deg:
            radius = task.payload_radius or PAYLOAD_RADIUS
            item = shape(pb.GEOM_SPHERE, task.targets[0], (1.0, 0.72, 0.05), radius=radius)
            if task.tilt_deg:
                rim = shape(pb.GEOM_SPHERE, task.targets[0], (1.0, 0.42, 0.02), radius=radius)
        last_tick = None
        worker_group = []
        if dynamic:
            if not cloud:
                worker = human(task.mobile, profile)
            elif not save:
                update_worker = point_view.gui_worker(opacity)
        else:
            samples = np.linspace(0, ts[-1], 42)
            xyz, _ = fk(np.array([np.interp(samples, ts, col) for col in q.T]).T)
            for v in xyz:
                shape(pb.GEOM_SPHERE, v, (0.06, 0.71, 0.73), radius=0.009)

        def frame(t):
            nonlocal last_tick
            state = np.array([np.interp(t, ts, col) for col in q.T])
            pose(state)
            if dynamic or task.tilt_deg:
                leg = np.searchsorted(arrivals, t, side="right")
                p, rot = fk(state)
                up = -rot[:, 1]
                if dynamic and (leg % 2 or t >= ts[-1] and leg == len(arrivals) > 0):
                    p, up = task.targets[1], np.array([0.0, 0.0, 1.0])
                place(item, p)
                if task.tilt_deg:
                    place(rim, p + radius * up)
            if dynamic and cloud:
                tick = point_view.worker_tick(t, ts[-1])
                if tick != last_tick:
                    last_tick = tick
                    points = swept_cloud(tick * TICK, task.mobile, profile)
                    if save:
                        worker_group[:] = [
                            (points, point_view.WORKER_COLOR, point_view.WORKER_RADIUS)
                        ]
                    else:
                        update_worker(points)
            elif dynamic:
                worker(t)

        if save:
            # Supersample the small logos and edges before GIF quantization.
            width, height = 1920, 1280
            # Keep the table withdrawal and the shelf openings in view.
            eye, target = {
                "table": ([1.95, -2.35, 2.10], [0.20, 0.13, 0.76]),
                "market": ([-0.32, 3.10, 1.65], [0.40, 0.20, 0.92]),
                "cowork": ([2.22, -1.48, 2.30], [0.28, 0.28, 0.92]),
            }.get(task.scene, ([-1.10, 3.18, 1.94], [0.28, 0.28, 0.92]))
            view = pb.computeViewMatrix(eye, target, [0, 0, 1])
            proj = pb.computeProjectionMatrixFOV(42, 1.5, 0.05, 20.0)

            def render(t):
                frame(t)
                _, _, pixels, depth, _ = pb.getCameraImage(
                    width,
                    height,
                    view,
                    proj,
                    renderer=pb.ER_TINY_RENDERER,
                    lightDirection=[3, -2, 5] if eye[0] > 0 else [-2, 3, 5],
                    lightAmbientCoeff=0.58,
                    lightDiffuseCoeff=0.45,
                    lightSpecularCoeff=0.14,
                    shadow=1,
                )
                rgb = np.asarray(pixels).reshape(height, width, 4)[:, :, :3].copy()
                if cloud:
                    point_view.overlay(
                        rgb,
                        np.asarray(depth).reshape(height, width),
                        view,
                        proj,
                        groups + worker_group,
                        opacity,
                    )
                size = (960, 640) if save.suffix == ".gif" else (1440, 960)
                return Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS)

            if save.suffix == ".gif":
                frames = [render(t) for t in np.arange(0, ts[-1], 0.08)]
                frames.append(render(ts[-1]))
                if cloud:
                    # Share a palette across the clip, including colours hidden
                    # in the first frame, such as a payload inside a cabinet.
                    samples = np.linspace(0, len(frames) - 1, min(10, len(frames)), dtype=int)
                    swatches = np.vstack([np.asarray(frames[i])[::3, ::3] for i in samples])
                    palette = Image.fromarray(swatches).quantize(colors=256)
                    frames = [
                        im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames
                    ]
                frames[0].save(save, save_all=True, append_images=frames[1:], duration=80, loop=0)
            else:
                render(ts[-1] * 0.5).save(save)
        else:
            frame(0)
            pb.configureDebugVisualizer(pb.COV_ENABLE_RENDERING, 1)
            start = time.monotonic()
            while pb.isConnected():
                frame(min(ts[-1], (time.monotonic() - start) % (ts[-1] + 1)))
                time.sleep(1 / 60)
    finally:
        if pb.isConnected():
            pb.disconnect()
