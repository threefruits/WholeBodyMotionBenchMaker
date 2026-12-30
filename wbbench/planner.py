"""Separable native search, shortcutting, validation and workload measurements."""

import itertools
from time import perf_counter_ns as now

import numpy as np

from . import _vamp
from .robot import REST, SPEED, bounds, configure_carry, fk
from .scenes import RADIUS
from .suite import check_path, check_task
from .verification import check_payload


def prepare(task):
    world = _vamp.World()
    points = task.cloud()
    start = now()
    world.cloud(points, RADIUS, False)
    setup = now() - start
    configure_carry(world, task.tilt_deg, task.payload_radius)
    check_task(task, world)
    direct = world.edge(*task.q)
    if task.tilt_deg and direct:
        raise ValueError(f"{task.name} allows direct interpolation")
    return world, {
        "static_points": len(points),
        "static_index_ns": setup,
        "direct_valid": direct,
        "tilt_limit_deg": task.tilt_deg,
        "payload_radius_m": task.payload_radius,
    }


def duration(path):
    """Segment durations at the benchmark's per-coordinate speed caps."""
    return np.max(np.abs(np.diff(path, axis=0)) / SPEED, axis=1)


def score(path):
    # Trapezoid integration of a nonnegative posture penalty along each segment.
    dt = duration(path)
    lean = path[:, 5] - path[:, 3]
    free_arm = np.linalg.norm(path[:, 17:] - REST[17:], axis=1)
    cost = (
        1
        + 0.35 * (lean / 0.45) ** 2
        + 0.12 * free_arm
        + 0.2 * np.linalg.norm(path[:, 14:17], axis=1)
    )
    return float(dt @ ((cost[:-1] + cost[1:]) * 0.5))


def metrics(path, carrying_edges=None):
    # Sample FK inside edges, where tool tilt can exceed both endpoint values.
    samples = [path[:1]]
    loaded = [True]
    for i, (a, b) in enumerate(itertools.pairwise(path)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) * 48)))
        if carrying_edges is not None:
            if carrying_edges[i]:
                loaded[-1] = True
            loaded.extend([carrying_edges[i]] * n)
        samples.append(np.linspace(a, b, n + 1)[1:])
    p, r = fk(np.vstack(samples))

    up = -r[:, 2, 1] if carrying_edges is None else -r[loaded, 2, 1]

    def length(data):
        return float(np.linalg.norm(np.diff(data, axis=0), axis=1).sum())

    return {
        "waypoints": len(path),
        "joint_length_rad": length(path[:, 2:]),
        "base_length_m": length(path[:, :2]),
        "tcp_length_m": length(p),
        "peak_tool_tilt_rad": float(np.arcsin(np.clip(abs(r[:, 2, 0]), 0, 1)).max()),
        "peak_payload_tilt_deg": float(np.degrees(np.arccos(np.clip(up, -1, 1))).max()),
        "motion_s": float(duration(path).sum()),
        "cost": score(path),
    }


def valid(world, path, mobile):
    return (
        check_path(path, mobile)
        and world.edge(path[0], path[0])
        and all(world.edge(a, b) for a, b in itertools.pairwise(path))
    )


def shortcut(world, path):
    """Farthest visible successor followed by deterministic corner cuts."""
    i = 0
    out = [path[0]]
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not world.edge(path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    path = np.array(out)
    if len(path) > 2:
        for i in range(1, len(path) - 1):
            a, b, c = path[i - 1 : i + 2]
            for fraction in (1.0, 0.75, 0.5, 0.25):
                mid = b + fraction * ((a + c) * 0.5 - b)
                if (
                    world.edge(a, mid)
                    and world.edge(mid, c)
                    and score(np.array([a, mid, c])) <= score(path[i - 1 : i + 2])
                ):
                    path[i] = mid
                    break
    return path


def plan(world, start, goal, mobile, seed, budget, *, payload_check=None):
    begin = now()
    info = {"seed": seed, "solve_ns": 0, "simd_batches": 0, "iterations": 0, "tree_sizes": []}
    path = None
    info["carry_rejections"] = 0
    if not world.edge(start, start):
        status = "start_blocked"
    elif not world.edge(goal, goal):
        status = "goal_blocked"
    else:
        result = world.solve(start, goal, *bounds(mobile), seed, budget)
        raw = result.pop("path")
        info.update(result)
        status = "exhausted"
        if raw:
            raw = np.array(raw)
            status = "invalid_path"
            if np.allclose(raw[[0, -1]], [start, goal], atol=1e-5, rtol=0):
                raw[0], raw[-1] = start, goal
                candidate = shortcut(world, raw)
                for choice in sorted((candidate, raw), key=score):
                    if not valid(world, choice, mobile):
                        continue
                    # A shortcut can graze an obstacle between native samples.
                    # Keep the raw path as a fallback for precision transfers.
                    if payload_check is not None:
                        task, scene = payload_check
                        try:
                            check_payload(task, choice, scene)
                        except ValueError as error:
                            info["payload_rejection"] = str(error)
                            continue
                    path = choice
                    status = "solved"
                    break
    info.update(status=status, plan_ns=now() - begin)
    return path, info
