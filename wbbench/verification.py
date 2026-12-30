"""Dense payload verification independent of the native SIMD model."""

import itertools

import numpy as np

from .robot import fk
from .scenes import RADIUS


def check_payload(task, path, scene, human=None, human_radius=0):
    # Oversample relative to the resolution-96 native path validator.
    samples = [path[:1]]
    for a, b in itertools.pairwise(path):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) * 192)))
        samples.append(np.linspace(a, b, n + 1)[1:])
    p, r = fk(np.vstack(samples))
    axis = -r[:, :, 1]
    tilt = np.degrees(np.arccos(np.clip(axis[:, 2], -1, 1))).max()
    if tilt > task.tilt_deg + 0.001:
        raise ValueError(f"payload tilt {tilt:.4f} exceeds {task.tilt_deg} degrees")
    centers = np.vstack((p, p + axis * task.payload_radius))
    for tree, radius in [(scene, RADIUS), (human, human_radius)]:
        if tree is not None and tree.query(centers)[0].min() < task.payload_radius + radius:
            raise ValueError("payload intersects cloud")
