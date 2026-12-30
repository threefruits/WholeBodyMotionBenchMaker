"""Translucent scan markers for PyBullet GUI and TinyRenderer exports."""

import numpy as np
import pybullet as pb

from .dynamic import TICK

# Marker sizes are visual only, in metres. The planner inflates points separately.
SCENE_RADIUS = 0.009
WORKER_RADIUS = 0.022
WORKER_COLOR = (0.88, 0.12, 0.23)


def scene_points(task):
    """Group the exact Box.points() samples used by Task.cloud() by material."""
    groups = {}
    for box in task.boxes:
        color = (0.12, 0.32, 0.51)
        if box.name in ("worktop", "shelf", "tray", "riser", "counter"):
            color = (0.01, 0.49, 0.54)
        if box.name in ("bin", "crate", "carton", "stock", "espresso machine", "divider"):
            color = (0.92, 0.37, 0.06)
        groups.setdefault(color, []).append(box.points())
    return [(np.vstack(points), color, SCENE_RADIUS) for color, points in groups.items()]


def worker_tick(t, end):
    # Show the same five-scan union that the planner received for this tick.
    return min(int(t / TICK + 1e-8), max(0, round(end / TICK) - 1))


def gui_scene(groups, opacity):
    # PyBullet debug points accept RGB only. Batch tiny octahedra into RGBA
    # visual meshes to avoid creating one physics body per furniture sample.
    offsets = np.vstack((np.eye(3), -np.eye(3)))
    faces = np.array(
        [
            [0, 1, 2],
            [1, 3, 2],
            [3, 4, 2],
            [4, 0, 2],
            [1, 0, 5],
            [3, 1, 5],
            [4, 3, 5],
            [0, 4, 5],
        ]
    )
    for pts, color, radius in groups:
        for i in range(0, len(pts), 1024):
            batch = pts[i : i + 1024]
            vertices = batch[:, None, :] + offsets * radius
            indices = faces + np.arange(len(batch))[:, None, None] * 6
            visual = pb.createVisualShape(
                pb.GEOM_MESH,
                vertices=vertices.reshape(-1, 3),
                indices=indices.ravel(),
                rgbaColor=(*color, opacity),
            )
            pb.createMultiBody(baseVisualShapeIndex=visual)


def gui_worker(opacity):
    marker = pb.createVisualShape(
        pb.GEOM_SPHERE, radius=WORKER_RADIUS, rgbaColor=(*WORKER_COLOR, opacity)
    )
    bodies = []

    def update(points):
        for i, p in enumerate(points):
            if i == len(bodies):
                bodies.append(pb.createMultiBody(baseVisualShapeIndex=marker, basePosition=p))
            else:
                pb.resetBasePositionAndOrientation(bodies[i], p, [0, 0, 0, 1])
        while len(bodies) > len(points):
            pb.removeBody(bodies.pop())

    return update


def overlay(rgb, depth, view, projection, groups, opacity):
    """Project scan centres and blend the nearest visible dot at each pixel.

    TinyRenderer ignores material alpha. Depth testing against its OpenGL
    depth buffer keeps points behind the robot out of the foreground.
    """
    h, w = depth.shape
    proj = np.reshape(projection, (4, 4), order="F")
    matrix = proj @ np.reshape(view, (4, 4), order="F")
    layers = []
    for points, color, radius in groups:
        clip = points @ matrix[:, :3].T + matrix[:, 3]
        clip = clip[np.all(np.abs(clip[:, :3]) < clip[:, 3:4], axis=1)]
        if not len(clip):
            continue
        x, y, z = (clip[:, :3] / clip[:, 3:4]).T
        xy = np.column_stack(((1 + x) * w / 2, (1 - y) * h / 2))
        size = np.clip(radius * proj[1, 1] * h / (2 * clip[:, 3]), 1.1, max(6, h / 80))
        r = int(np.ceil(size.max()))
        delta = np.mgrid[-r : r + 1, -r : r + 1].reshape(2, -1).T
        pixels = np.floor(xy).astype(int)[:, None, :] + delta
        coverage = size[:, None] + 0.5 - np.linalg.norm(pixels + 0.5 - xy[:, None, :], axis=2)
        i, j = np.where(coverage > 0)
        u, v = pixels[i, j].T
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        layers.append(
            (
                v[inside] * w + u[inside],
                (z[i[inside]] + 1) / 2,
                np.minimum(1, coverage[i, j][inside]),
                np.tile(color, (inside.sum(), 1)),
            )
        )
    if not layers:
        return
    pixel, distance, alpha, color = map(np.concatenate, zip(*layers))
    # Use the nearest fully covered dot before antialiased edges. Repeated
    # samples of the same surface should never become opaque.
    visible = np.flatnonzero(distance < depth.flat[pixel])
    if not len(visible):
        return
    order = visible[np.lexsort((distance[visible], -alpha[visible], pixel[visible]))]
    idx = order[np.r_[True, np.diff(pixel[order]) != 0]]
    v, u = divmod(pixel[idx], w)
    a = opacity * alpha[idx, None]
    rgb[v, u] = (1 - a) * rgb[v, u] + a * 255 * color[idx]
