"""All dimensions are metres. Box geometry is used to synthesize obstacle scans."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .robot import ik

SPACING = 0.042
RADIUS = 0.031


@dataclass(frozen=True)
class Box:
    name: str
    low: tuple
    high: tuple

    def points(self):
        axes = [
            np.linspace(a, b, int(np.ceil((b - a) / SPACING)) + 1, dtype=np.float32)
            for a, b in zip(self.low, self.high)
        ]
        # Grid the six faces, emitting shared edges only once.
        faces = []
        for i in range(3):
            face = [v[1:-1] if k < i else v for k, v in enumerate(axes)]
            for end in (0, -1):
                face[i] = axes[i][[end]]
                faces.append(np.stack(np.meshgrid(*face, indexing="ij"), axis=-1).reshape(-1, 3))
        return np.vstack(faces)


@dataclass
class Task:
    scene: str
    mobile: bool
    variant: int
    boxes: list[Box]
    targets: list
    q: np.ndarray
    tilt_deg: float = 0
    payload_radius: float = 0

    @property
    def name(self):
        mode = "mobile" if self.mobile else "fixed"
        prefix = "hard-" if self.tilt_deg else ""
        return f"{prefix}{self.scene}-{mode}-{self.variant:02d}"

    def cloud(self):
        return np.concatenate([box.points() for box in self.boxes])


SCENES = ("table", "cabinet", "market", "cafe", "cowork")


def make(scene, mobile, variant=0):
    shift = 0.50 if mobile else 0.0
    # Different reach depths, lateral offsets and shelf heights on a fixed grid.
    depth, offset, lift = list(product((0.0, 0.045), (0.0, -0.08, 0.08), (0.0, 0.065)))[variant]
    y0, y1 = 0.10 - shift + offset, 0.39 + shift + offset
    boxes = []

    def add(name, x0, x1, y0, y1, z0, z1):
        boxes.append(Box(name, (x0, y0, z0), (x1, y1, z1)))

    if scene == "table":
        add("worktop", 0.52, 1.12, -0.77, 1.28, 0.71, 0.77)
        for x, y in product((0.56, 1.01), (-0.72, 1.15)):
            add("leg", x, x + 0.065, y, y + 0.065, 0.0, 0.71)
        add("bin", 0.61, 0.92, 0.04 - shift, 0.43 - shift, 0.0, 0.20)
        add("carton", 0.70, 0.98, -0.14, 0.10, 0.77, 1.19)
        start, goal = (0.67 + depth, y0 + 0.17, 0.475 + lift), (0.68, y1, 0.955)
    elif scene in ("cabinet", "market"):
        cabinet = scene == "cabinet"
        levels = (0.49, 1.04, 1.43, 1.93) if cabinet else (0.36, 0.77, 1.12, 1.58, 1.96)
        add("back", 1.0, 1.04, -0.85, 1.35, 0.0, 2.0)
        for y in (-0.85, 1.31):
            add("panel", 0.54, 1.0, y, y + 0.04, 0.0, 2.0)
        for z in levels:
            add("shelf", 0.54, 1.0, -0.85, 1.35, z - 0.045, z)
        if not cabinet:
            for y in (-0.72, 0.59 - shift, 1.12):
                add("stock", 0.66, 0.95, y, y + 0.13, 0.36, 0.66)
            add("stock", 0.55, 0.86, -0.26, 0.05, 1.12, 1.46)
        start, goal = (0.69 + depth, y0, levels[0] + 0.185 + lift), (0.665, y1, levels[2] + 0.175)
    elif scene in ("cafe", "cowork"):
        add("counter", 0.54, 1.12, -1.45, 1.65, 0.0, 0.765)
        add("rear counter", -1.55, -1.02, -1.45, 1.65, 0.0, 0.94)
        if scene == "cafe":
            add("espresso machine", 0.55, 0.94, 0.20, 0.29, 0.765, 1.30)
            add(
                "riser",
                0.58,
                0.92,
                0.51 + shift - 0.13 + offset,
                0.51 + shift + 0.13 + offset,
                0.765,
                1.025,
            )
            if mobile:
                add("crate", 0.18, 0.43, -0.072, 0.072, 0.0, 0.30)
            else:
                add("crate", -0.08, 0.19, -0.63, -0.41, 0.0, 0.3)
            start, goal = (
                (0.66 + depth, -0.12 - shift + offset, 0.96 + lift),
                (0.68, 0.51 + shift + offset, 1.22),
            )
        else:
            if variant >= 6:
                y0 -= 0.14
                add("divider", 0.57, 0.92, 0.18 + offset, 0.24 + offset, 0.765, 1.17)
            add("tray", 0.57, 0.95, y1 - 0.13, y1 + 0.13, 0.765, 0.93)
            start, goal = (0.65 + depth, y0, 0.94 + lift), (0.67, y1, 1.10)
    else:
        raise ValueError(scene)
    targets = [start, goal]
    configs = np.stack([ik(start, -shift), ik(goal, shift)])
    return Task(scene, mobile, variant, boxes, targets, configs)
