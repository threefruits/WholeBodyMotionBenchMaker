import numpy as np
import pybullet as pb
import pytest
from scipy.spatial.transform import Rotation

from wbbench.dynamic import HUMAN_RADIUS, TICK, rollout, swept_cloud
from wbbench.planner import duration, plan, prepare, score, valid
from wbbench.robot import TCP, bounds, fk, ik
from wbbench.suite import check_path, tasks
from wbbench.viewer import load_robot


@pytest.fixture(scope="module")
def cases():
    return {task.name: task for task in tasks()}


def test_manifest(cases):
    assert len(cases) == 120
    for task in cases.values():
        assert check_path(task.q, task.mobile)
        p, _ = fk(task.q)
        np.testing.assert_allclose(p, task.targets, atol=0.003)
        assert abs(task.q[1, 1] - task.q[0, 1]) == float(task.mobile)
        assert task.cloud().dtype == np.float32


def test_ik_and_pybullet_agree(cases):
    task = cases["cabinet-mobile-00"]
    pb.connect(pb.DIRECT)
    try:
        robot, pose = load_robot()
        hand = next(
            i
            for i in range(pb.getNumJoints(robot))
            if pb.getJointInfo(robot, i)[12] == b"Link_Left_Wrist_Lower_to_Gripper"
        )
        for target, q in zip(task.targets, task.q):
            np.testing.assert_allclose(ik(target, q[1]), q, atol=1e-5)
            pose(q)
            p, quat = pb.getLinkState(robot, hand, computeForwardKinematics=True)[4:6]
            np.testing.assert_allclose(p + Rotation.from_quat(quat).apply(TCP), fk(q)[0], atol=1e-6)
    finally:
        pb.disconnect()


@pytest.mark.parametrize(
    "name", ["table-fixed-00", "cabinet-mobile-00", "market-fixed-00", "cafe-mobile-00"]
)
def test_search(cases, name):
    task = cases[name]
    w, setup = prepare(task)
    assert not setup["direct_valid"]
    path, result = plan(w, *task.q, task.mobile, 0, 5000)
    assert result["status"] == "solved"
    assert result["simd_batches"] > 0 and result["iterations"] > 0
    np.testing.assert_array_equal(path[[0, -1]], task.q)
    assert valid(w, path, task.mobile)
    assert score(path) >= duration(path).sum()
    if not task.mobile:
        assert not np.any(path[:, :3])
    repeat, _ = plan(w, *task.q, task.mobile, 0, 5000)
    np.testing.assert_array_equal(path, repeat)


def test_bounds_and_exhaustion(cases):
    t = cases["cabinet-fixed-00"]
    w, _ = prepare(t)
    path, r = plan(w, *t.q, False, 0, 1)
    assert path is None and r["status"] == "exhausted"
    for i in [0, 4, 5, 12]:
        path = t.q.copy()
        path[0, i] += 3
        assert not check_path(path, False)
    with pytest.raises(ValueError):
        w.cloud(np.zeros((3, 4)), 0.01, False)


def test_kernel_layout_and_labels(cases):
    t = cases["table-fixed-00"]
    w, _ = prepare(t)
    r = w.solve(*t.q, *bounds(False), 0, 5000, trace=True)
    x = r["blocks"]
    assert x.shape == (r["simd_batches"], 24, 8)
    assert not np.any(x[:, :3, :])
    labels, ns = w.replay(x)
    assert ns > 0 and np.any(labels) and not np.all(labels)
    for i in range(0, len(labels), 17):
        assert labels[i] == all(w.edge(q, q) for q in x[i].T)


@pytest.mark.parametrize("mode", ["fixed", "mobile"])
def test_dynamic(cases, mode):
    t = cases[f"cowork-{mode}-00"]
    w, _ = prepare(t)
    w.cloud(swept_cloud(0, t.mobile), HUMAN_RADIUS, True)
    assert not w.edge(t.q[1], t.q[1])
    w.cloud(swept_cloud(2, t.mobile), HUMAN_RADIUS, True)
    assert w.edge(t.q[1], t.q[1])
    path, ts, events, r = rollout(t, 0, 500, 1, 100, 100)
    assert r["status"] == "completed" and r["placements"] == 1
    assert any(e["action"] == "hold" for e in events)
    assert np.all(np.diff(ts) > 0)
    assert np.all(duration(path) <= np.diff(ts) + 1e-8)
    np.testing.assert_array_equal(path[-1], t.q[0])
    for e in events:
        start = e["tick"] * TICK
        w.cloud(swept_cloud(start, t.mobile), HUMAN_RADIUS, True)
        assert valid(w, path[(ts >= start - 1e-8) & (ts <= start + TICK + 1e-8)], t.mobile)


def test_deadline_gate(cases):
    t = cases["cowork-fixed-00"]
    path, ts, _, r = rollout(t, 0, 500, 1, 1e-7, 5)
    assert r["deadline_misses"] == 5 and r["status"] == "tick_limit"
    assert np.all(path == t.q[0]) and ts[-1] == pytest.approx(5 * TICK)


def test_cluttered_dynamic_case(cases):
    t = cases["cowork-fixed-06"]
    _, _, events, r = rollout(t, 0, 500, 1, 100, 100)
    assert not r["direct_valid"]
    assert r["status"] == "completed"
    assert any(e["iterations"] > 0 for e in events)


def test_bundled_robot_assets():
    """All visual, collision and texture references must travel with the URDF."""
    from pathlib import Path
    from xml.etree import ElementTree as ET

    from wbbench.robot import URDF

    root = Path(__file__).resolve().parents[1] / "assets/autolife_description"
    model = root / "urdf/robot_v2_2.urdf"
    assert model.read_bytes() == URDF.read_bytes()
    for mesh in ET.parse(model).iter("mesh"):
        filename = mesh.get("filename")
        assert filename.startswith("package://autolife_description/")
        path = root / filename.removeprefix("package://autolife_description/")
        assert path.is_file(), path
        if path.suffix == ".dae":
            texture = ET.parse(path).findtext(".//{*}image/{*}init_from")
            assert (path.parent / texture).is_file()
