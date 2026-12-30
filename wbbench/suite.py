"""Generate and freeze the IK solutions, separately from timed experiments."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import _vamp
from .robot import NAMES, URDF, bounds, fk
from .scenes import RADIUS, SCENES, Box, Task, make

MANIFEST = Path(__file__).with_name("cases.json")


def check_path(path, mobile):
    q = np.asarray(path)
    lo, hi = bounds(mobile)
    tol = 2e-5
    tilt = q[:, 3] - q[:, 4] + q[:, 5]
    return bool(
        np.all((q >= lo - tol) & (q <= hi + tol))
        and np.all(np.abs(q[:, 4] - 2 * q[:, 3]) < tol)
        and np.all((tilt >= -tol) & (tilt <= 0.45 + tol))
        and (mobile or np.all(q[:, :3] == 0))
    )


def check_task(task, world):
    p, r = fk(task.q)
    if not (
        check_path(task.q, task.mobile)
        and np.all(np.linalg.norm(p - task.targets, axis=1) < 0.003)
        and np.all(r[:, 0, 0] > 0.998)
        and all(world.edge(q, q) for q in task.q)
    ):
        raise ValueError(f"{task.name} has invalid IK or a colliding endpoint")


def generate():
    from dataclasses import asdict

    records = []
    for scene in SCENES:
        for mobile in (False, True):
            for variant in range(12):
                task = make(scene, mobile, variant)
                task.q = task.q.round(8)
                cloud = task.cloud()
                world = _vamp.World()
                world.cloud(cloud, RADIUS, False)
                check_task(task, world)
                records.append(
                    {
                        **asdict(task),
                        "q": task.q.tolist(),
                        "cloud_sha256": hashlib.sha256(cloud).hexdigest(),
                    }
                )
            print(f"validated {scene} {'mobile' if mobile else 'fixed'}", flush=True)
    manifest = {
        "version": 1,
        "joints": NAMES,
        "urdf_sha256": hashlib.sha256(URDF.read_bytes()).hexdigest(),
        "radius": RADIUS,
        "tasks": records,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


def baseline_tasks():
    data = json.loads(MANIFEST.read_text())
    if (
        data["joints"] != NAMES
        or data["urdf_sha256"] != hashlib.sha256(URDF.read_bytes()).hexdigest()
        or data["radius"] != RADIUS
    ):
        raise ValueError("Robot or point radius differs from the frozen suite")
    for record in data["tasks"]:
        record["boxes"] = [Box(**b) for b in record["boxes"]]
        record["q"] = np.array(record["q"])
        digest = record.pop("cloud_sha256")
        task = Task(**record)
        if hashlib.sha256(task.cloud()).hexdigest() != digest:
            raise ValueError(f"{task.name} cloud changed")
        yield task


def tasks(suite="baseline"):
    if suite == "baseline":
        yield from baseline_tasks()
    elif suite == "hard":
        from .hard import challenges

        yield from challenges(baseline_tasks())
    else:
        raise ValueError(suite)


if __name__ == "__main__":
    generate()
