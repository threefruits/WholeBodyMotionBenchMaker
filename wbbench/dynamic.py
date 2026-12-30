"""Closed-loop geometric benchmark with scripted human motion and a deadline gate."""

import itertools
from time import perf_counter_ns as now

import numpy as np
from scipy.spatial import cKDTree

from .planner import duration, metrics, plan, prepare, score, valid
from .robot import configure_carry, fk
from .scenes import RADIUS

TICK = 0.1
HUMAN_RADIUS = 0.078
PAYLOAD_RADIUS = 0.035


def person(t, mobile, profile=0):
    """Worker steps alongside the robot and transfers an item between two bins."""
    u = (t + 0.4) % 5
    shift = 0.5 if mobile else 0.0
    phase = (1 - np.cos(2 * np.pi * u / 5)) / 2
    y = shift + 0.89 + 0.32 * phase
    hand = np.array(
        [0.62, shift + 0.39 + 0.68 * phase, 1.11 + 0.18 * np.sin(2 * np.pi * u / 5) ** 2]
    )
    if profile:
        # Alternate a near-side pickup and a cross-body sweep through the
        # robot's withdrawal corridor. Step closer on the longer reach.
        period = (4.6, 3.8, 4.2, 3.6)[profile - 1]
        angle = 2 * np.pi * (t + (0.55, 0.55, 1.4, 1.9)[profile - 1]) / period
        away = (1 - np.cos(angle)) / 2
        cross = (1 - np.cos(angle / 2)) / 2
        if profile >= 3:
            cross = 1 - cross
        y = shift + 0.84 + 0.38 * away - 0.10 * cross
        hand = np.array(
            [
                0.63 - 0.27 * cross * (1 - away),
                shift + 0.37 + 0.67 * away - 0.18 * cross,
                1.10 + 0.17 * np.sin(angle) ** 2 + 0.06 * cross,
            ]
        )
    pelvis = np.array([0.19, y, 0.90])
    shoulder = np.array([0.22, y - 0.16, 1.38])
    elbow = (shoulder + hand) / 2 + [-0.045, -0.045, -0.10]
    other = np.array([0.23, y + 0.18, 1.38])
    links = [
        (pelvis, [0.2, y, 1.4], 0.155),
        ([0.2, y, 1.52], [0.2, y, 1.64], 0.115),
        (shoulder, elbow, 0.065),
        (elbow, hand, 0.055),
        (other, [0.37, y + 0.21, 0.87], 0.063),
    ]
    for sign in (-1, 1):
        links.append(([0.18, y + sign * 0.10, 0.075], pelvis + [0, sign * 0.08, 0], 0.079))
    return links, hand


def human_cloud(t, mobile, profile=0):
    points = []
    for a, b, r in person(t, mobile, profile)[0]:
        centers = np.linspace(a, b, int(np.ceil(np.linalg.norm(np.subtract(a, b)) / 0.07)) + 1)
        points.append(centers)
        if r > 0.09:
            angles = np.arange(8) * np.pi / 4
            ring = np.stack([np.cos(angles), np.sin(angles), np.zeros(8)], axis=1)
            points.append((centers[:, None, :] + ring * (r - 0.06)).reshape(-1, 3))
    return np.vstack(points).astype(np.float32)


def swept_cloud(t, mobile, profile=0):
    # Union of five observations over the next control period.
    return np.vstack(
        [human_cloud(t + offset, mobile, profile) for offset in np.linspace(0, TICK, 5)]
    )


def split_path(path):
    """Execute at most one tick. Preserve all intermediate waypoints in the trace."""
    times = np.r_[0, np.cumsum(duration(path))]
    if times[-1] <= TICK + 1e-10:
        return times[1:], path[1:], None
    i = np.searchsorted(times, TICK)
    q = path[i - 1] + (path[i] - path[i - 1]) * (TICK - times[i - 1]) / (times[i] - times[i - 1])
    tail = path[i + 1 :] if abs(times[i] - TICK) < 1e-10 else path[i:]
    return np.r_[times[1:i], TICK], np.vstack([path[1:i], q]), np.vstack([q, tail])


def payload_clear(path, scene, human):
    # Check the grasped sphere along the proposed motion, including its endpoints.
    samples = [
        np.linspace(a, b, max(2, int(np.ceil(96 * np.linalg.norm(b - a))) + 1))
        for a, b in itertools.pairwise(path)
    ]
    p, _ = fk(np.vstack(samples))
    return (
        scene.query(p)[0].min() > RADIUS + PAYLOAD_RADIUS
        and human.query(p)[0].min() > HUMAN_RADIUS + PAYLOAD_RADIUS
    )


def rollout(task, seed, budget, cycles, deadline_ms, max_ticks):
    world, setup = prepare(task)
    profile = task.variant + 1 if task.tilt_deg else 0
    scene = None if profile else cKDTree(task.cloud())
    q = task.q[0]
    path, ts = [q], [0.0]
    events = []
    carrying_edges = []
    previous = None
    legs = 0
    status = "tick_limit"
    for i in range(max_ticks):
        t = i * TICK
        goal = task.q[1 - legs % 2]
        carrying = legs % 2 == 0
        cloud = swept_cloud(t, task.mobile, profile)
        begin = now()
        world.cloud(cloud, HUMAN_RADIUS, True)
        if profile:
            configure_carry(world, task.tilt_deg if carrying else 0, task.payload_radius)
        else:
            human = cKDTree(cloud)
        index_ns = now() - begin
        reusable = previous is not None and valid(world, previous, task.mobile)
        invalidated = previous is not None and not reusable
        tick_seed = (seed + i) % 2**32
        if profile and reusable:
            # Only search when a goal changes or an updated scan cuts off
            # the currently planned route. Time the whole suffix check.
            choice = previous
            info = {
                "status": "validated",
                "seed": tick_seed,
                "solve_ns": 0,
                "plan_ns": 0,
                "simd_batches": 0,
                "iterations": 0,
                "tree_sizes": [],
                "carry_rejections": 0,
            }
        else:
            new, info = plan(world, q, goal, task.mobile, tick_seed, budget)
            options = [p for p in (new, previous if reusable else None) if p is not None]
            if carrying and not profile:
                options = [p for p in options if payload_clear(p, scene, human)]
            choice = min(options, key=score, default=None)
        unsafe = info["status"] == "start_blocked" or (
            carrying and not profile and not payload_clear([q, q], scene, human)
        )
        elapsed = now() - begin
        late = elapsed > deadline_ms * 1e6
        event = dict(
            tick=i,
            leg=legs,
            carrying=carrying,
            invalidated=invalidated,
            human_points=len(cloud),
            index_ns=index_ns,
            response_ns=elapsed,
            late=late,
            **info,
        )
        events.append(event)
        if unsafe:
            event["action"] = "blocked"
            status = "sweep_conflict"
            break
        if late or choice is None:
            event["action"] = "hold"
            previous = None
        else:
            event["action"] = "reuse" if choice is previous else "move"
            times, segment, previous = split_path(choice)
            path.extend(segment)
            ts.extend(t + times)
            q = path[-1]
            if previous is None:
                event["arrival_s"] = float(ts[-1])
                legs += 1
        if ts[-1] < (i + 1) * TICK - 1e-10:
            ts.append((i + 1) * TICK)
            path.append(q)
        carrying_edges.extend([carrying] * (len(path) - 1 - len(carrying_edges)))
        if legs >= cycles * 2:
            status = "completed"
            break
    path = np.array(path)
    info = dict(
        **setup,
        **metrics(path, carrying_edges),
        status=status,
        legs=legs,
        placements=(legs + 1) // 2,
        ticks=len(events),
        elapsed_s=float(ts[-1]),
        deadline_ms=deadline_ms,
        worker_profile=profile,
        search_p50_ms=float(np.median([e["solve_ns"] for e in events if e["solve_ns"]]) / 1e6)
        if any(e["solve_ns"] for e in events)
        else None,
        invalidations=sum(e["invalidated"] for e in events),
        blocked_goals=sum(e["status"] == "goal_blocked" for e in events),
        searches=sum(e["solve_ns"] > 0 for e in events),
        search_ms=sum(e["solve_ns"] for e in events) / 1e6,
        deadline_misses=sum(e["late"] for e in events),
        holds=sum(e["action"] == "hold" for e in events),
        response_p95_ms=float(np.percentile([e["response_ns"] for e in events], 95) / 1e6),
    )
    return path, np.array(ts), events, info
