"""Hard-case contracts are geometric. Wall times are recorded outside pytest."""

import itertools

import numpy as np
import pytest
from scipy.spatial import cKDTree

from wbbench import _vamp
from wbbench.dynamic import HUMAN_RADIUS, TICK, rollout, swept_cloud
from wbbench.planner import metrics, plan, prepare, valid
from wbbench.robot import bounds, configure_carry, fk
from wbbench.scenes import RADIUS
from wbbench.suite import tasks
from wbbench.verification import check_payload


@pytest.fixture(scope="module")
def hard():
    return {t.name: t for t in tasks("hard")}


def test_hard_geometry_requires_detour(hard):
    assert len(hard) == 24
    for t in hard.values():
        w, setup = prepare(t)
        assert not setup["direct_valid"]
        w.unload()
        # The actual geometry should block a direct motion even without a cup.
        assert _vamp.World().edge(*t.q)
        assert not w.edge(*t.q)
        assert all(w.edge(q, q) for q in t.q)


def test_upright_and_payload_are_native_constraints(hard):
    t = hard["hard-cabinet-fixed-00"]
    world = _vamp.World()
    q = t.q[0]
    tilted = q.copy()
    tilted[13] += 0.13
    assert world.edge(q, tilted)
    angle = np.degrees(np.arccos(-fk(tilted)[1][2, 1]))
    for delta in (-0.1, 0.1):
        configure_carry(world, angle + delta, t.payload_radius)
        assert world.edge(tilted, tilted) == (delta > 0)
    configure_carry(world, t.tilt_deg, t.payload_radius)
    assert not world.edge(q, tilted)
    # Position a point obstacle above the fingers within the top payload sphere.
    p, r = fk(q)
    cloud = p - 0.09 * r[:, 1] + np.eye(3) * 0.001
    world.cloud(cloud, 0.01, False)
    assert not world.edge(q, q)
    world.unload()
    assert world.edge(q, q)


def test_replay_applies_carry_checks(hard):
    task = hard["hard-cowork-mobile-00"]
    w, _ = prepare(task)
    result = w.solve(*task.q, *bounds(True), 0, 5000, trace=True)
    assert result["carry_rejections"] > 0
    blocks = result["blocks"]
    labels, _ = w.replay(blocks)
    assert labels.any() and not labels.all()
    for j in range(0, len(labels), 113):
        assert labels[j] == all(w.edge(q, q) for q in blocks[j].T)
    w.unload()
    assert w.replay(blocks)[0].sum() > labels.sum()


def test_carry_solution_against_urdf(hard):
    task = hard["hard-cafe-fixed-00"]
    w, _ = prepare(task)
    path, result = plan(w, *task.q, False, 0, 4000000)
    assert result["status"] == "solved"
    assert valid(w, path, False)
    assert metrics(path)["peak_payload_tilt_deg"] <= task.tilt_deg
    # Recompute both payload centres using the independent SciPy FK.
    samples = np.vstack([np.linspace(a, b, 201) for a, b in itertools.pairwise(path)])
    p, r = fk(samples)
    assert np.all(-r[:, 2, 1] >= np.cos(np.deg2rad(task.tilt_deg)) - 1e-6)
    tree = cKDTree(task.cloud())
    for offset in [0, task.payload_radius]:
        assert tree.query(p - offset * r[:, :, 1])[0].min() > RADIUS + task.payload_radius


def test_human_cuts_off_valid_route(hard):
    task = hard["hard-cowork-fixed-00"]
    w, _ = prepare(task)
    free = swept_cloud(1.5, False, 1)
    w.cloud(free, HUMAN_RADIUS, True)
    path, _ = plan(w, *task.q, False, 1, 15000)
    assert path is not None and valid(w, path, False)
    w.cloud(swept_cloud(4.05, False, 1), HUMAN_RADIUS, True)
    assert w.edge(path[0], path[0])
    assert not valid(w, path, False)


def test_grazing_shortcut_falls_back_to_valid_path(hard):
    # This seed gives a shortcut where a payload sphere grazes a cloud point
    # between native samples. The original route passes both validators.
    task = hard["hard-table-mobile-01"]
    world, _ = prepare(task)
    tree = cKDTree(task.cloud())
    path, result = plan(world, *task.q, True, 30, 4000000, payload_check=(task, tree))
    assert result["status"] == "solved"
    assert result["payload_rejection"] == "payload intersects cloud"
    assert valid(world, path, True)
    check_payload(task, path, tree)


def test_dynamic_execution_checks_loaded_and_empty_segments(hard):
    task = hard["hard-cowork-mobile-00"]
    path, ts, events, result = rollout(task, 0, 12000, 1, 100, 75)
    assert result["searches"] > 0 and result["peak_payload_tilt_deg"] <= task.tilt_deg
    w, _ = prepare(task)
    for event in events:
        if event["action"] == "blocked":
            break
        t = event["tick"] * TICK
        configure_carry(w, task.tilt_deg if event["carrying"] else 0, task.payload_radius)
        w.cloud(swept_cloud(t, True, 1), HUMAN_RADIUS, True)
        segment = path[(ts >= t - 1e-8) & (ts <= t + TICK + 1e-8)]
        assert valid(w, segment, True)


def test_capt_keeps_near_points_across_partition(hard):
    # Regression from a cabinet withdrawal. The nearest tray point was missing
    # from the right child of a split in the original sorted CAPT.
    task = hard["hard-cabinet-fixed-00"]
    q = np.array(
        [
            0,
            0,
            0,
            0.908818424,
            1.81763685,
            1.14052963,
            -0.267074615,
            -0.0788577497,
            -0.0883301198,
            0.109028697,
            1.40112972,
            -0.0976126492,
            -0.159394979,
            -0.312479109,
            0.0134797804,
            -0.0101949461,
            0.000825630501,
            -0.587777497,
            0.287990212,
            0.412179619,
            -1.99453902,
            -0.117991261,
            0.157635778,
            -0.0788592026,
        ]
    )
    p, _ = fk(q)
    cloud = task.cloud()
    distance, idx = cKDTree(cloud).query(p)
    assert distance < task.payload_radius + RADIUS
    w = _vamp.World()
    configure_carry(w, task.tilt_deg, task.payload_radius)
    for points in (np.tile(cloud[idx], (8, 1)), cloud, cloud[::-1]):
        w.cloud(points, RADIUS, False)
        assert not w.edge(q, q)
