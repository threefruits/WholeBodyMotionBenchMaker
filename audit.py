"""Check saved hard-suite trajectories with VAMP and independent URDF payload FK."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from wbbench.dynamic import HUMAN_RADIUS, TICK, swept_cloud
from wbbench.planner import duration, prepare, valid
from wbbench.robot import configure_carry
from wbbench.suite import tasks
from wbbench.verification import check_payload


def check_record(task, world, scene, file):
    with np.load(file) as data:
        q, t, dynamic = data["q"], data["t"], bool(data["dynamic"])
    if (
        t.shape != (len(q),)
        or t[0] != 0
        or not np.isfinite(t).all()
        or not np.array_equal(q[0], task.q[0])
        or np.any(np.diff(t) <= 0)
        or np.any(duration(q) > np.diff(t) + 1e-8)
    ):
        raise ValueError("invalid start or timing")
    if not dynamic:
        if not np.array_equal(q[-1], task.q[1]) or not valid(world, q, task.mobile):
            raise ValueError("invalid static path")
        check_payload(task, q, scene, None)
        return 0
    checked = legs = 0
    events = json.loads(file.with_suffix(".json").read_text())
    for e in events:
        if e["tick"] != checked or e["leg"] != legs or e["carrying"] != (legs % 2 == 0):
            raise ValueError("inconsistent tick or transfer sequence")
        start = e["tick"] * TICK
        cloud = swept_cloud(start, task.mobile, task.variant + 1)
        world.cloud(cloud, HUMAN_RADIUS, True)
        configure_carry(world, task.tilt_deg if e["carrying"] else 0, task.payload_radius)
        if e["action"] == "blocked":
            if e is not events[-1] or world.edge(q[-1], q[-1]):
                raise ValueError("incorrect conflict stop")
            break
        keep = (t >= start - 1e-8) & (t <= start + TICK + 1e-8)
        segment = q[keep]
        if (
            len(segment) < 2
            or abs(t[keep][0] - start) > 1e-8
            or abs(t[keep][-1] - start - TICK) > 1e-8
            or not valid(world, segment, task.mobile)
        ):
            raise ValueError(f"invalid robot motion in tick {e['tick']}")
        if (e["late"] or e["action"] == "hold") and not np.all(segment == segment[0]):
            raise ValueError("moved during a hold or late response")
        if "arrival_s" in e:
            if not np.array_equal(segment[-1], task.q[1 - legs % 2]):
                raise ValueError("incorrect arrival pose")
            legs += 1
        if e["carrying"]:
            check_payload(task, segment, scene, cKDTree(cloud), HUMAN_RADIUS)
        checked += 1
    if abs(t[-1] - checked * TICK) > 1e-8:
        raise ValueError("trajectory and log end at different times")
    return checked


def audit(folder):
    catalog = {t.name: t for t in tasks("hard")}
    count = ticks = 0
    current = None
    for line in (folder / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["artifact"] is None:
            continue
        task = catalog[row["case"]]
        if task is not current:
            world, _ = prepare(task)
            scene = cKDTree(task.cloud())
            current = task
        file = folder / row["artifact"]
        try:
            ticks += check_record(task, world, scene, file)
        except ValueError as exc:
            raise ValueError(f"{file} {exc}") from exc
        count += 1
    print(f"{folder} passed {count} trajectory checks and {ticks} executed tick checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for directory in parser.parse_args().folders:
        audit(directory)
