import numpy as np
import pybullet as pb
import pytest

from wbbench import point_view
from wbbench.dynamic import swept_cloud
from wbbench.suite import tasks


def test_overlay_blends_visible_samples_once():
    # With identity matrices, the centre projects to (2, 2) at depth 0.5.
    rgb = np.full((5, 5, 3), 200, dtype=np.uint8)
    depth = np.ones((5, 5))
    depth[1, 2] = 0.25
    points = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 2]])
    groups = [(points, (0, 0, 1), 0.1)]
    point_view.overlay(rgb, depth, np.eye(4), np.eye(4), groups, 0.5)
    np.testing.assert_array_equal(rgb[2, 2], [100, 100, 227])
    np.testing.assert_array_equal(rgb[1, 2], [200, 200, 200])
    np.testing.assert_array_equal(rgb[0, 0], [200, 200, 200])


def test_gui_scan_markers():
    task = next(t for t in tasks("hard") if t.scene == "cowork")
    groups = point_view.scene_points(task)
    points = np.vstack([p for p, _, _ in groups])
    cloud = task.cloud()
    np.testing.assert_array_equal(points[np.lexsort(points.T)], cloud[np.lexsort(cloud.T)])
    pb.connect(pb.DIRECT)
    try:
        point_view.gui_scene(groups, 0.65)
        count = pb.getNumBodies()
        assert 0 < count < len(points)
        update = point_view.gui_worker(0.65)
        for t in [0, 0.1, 0.3]:
            worker = swept_cloud(t, task.mobile, task.variant + 1)
            update(worker)
            assert pb.getNumBodies() == count + len(worker)
        for i in range(pb.getNumBodies()):
            marker = pb.getVisualShapeData(pb.getBodyUniqueId(i))[0]
            assert marker[7][3] == pytest.approx(0.65)
    finally:
        pb.disconnect()


def test_worker_tick_matches_control_period_and_last_scan():
    assert point_view.worker_tick(0.099, 1.0) == 0
    assert point_view.worker_tick(0.3, 1.0) == 3
    assert point_view.worker_tick(1.0, 1.0) == 9


def test_original_autolife_materials():
    from wbbench.robot import TREE
    from wbbench.viewer import load_robot

    pb.connect(pb.DIRECT)
    try:
        robot, pose = load_robot()
        pose(np.zeros(24))
        links = {pb.getJointInfo(robot, i)[12].decode(): i for i in range(pb.getNumJoints(robot))}
        visuals = {v[1]: v for v in pb.getVisualShapeData(robot)}
        # PyBullet aliases unnamed URDF materials unless each has a unique name.
        for link in TREE.findall("link"):
            color = link.find("visual/material/color")
            if color is not None:
                rgba = np.fromstring(color.get("rgba"), sep=" ")
                np.testing.assert_allclose(visuals[links[link.get("name")]][7], rgba)

        # A flat color or a dropped UV channel loses the blue chest display.
        torso = links["Link_Waist_Yaw_to_Shoulder_Inner"]
        h = pb.getLinkState(robot, torso)[0][2]
        _, _, pixels, _, mask = pb.getCameraImage(
            320,
            320,
            pb.computeViewMatrix([1, 0, h], [0, 0, h], [0, 0, 1]),
            pb.computeProjectionMatrixFOV(30, 1, 0.02, 10),
            flags=pb.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
            renderer=pb.ER_TINY_RENDERER,
            lightAmbientCoeff=1,
            lightDiffuseCoeff=0,
            lightSpecularCoeff=0,
            shadow=0,
        )
        chest = pixels[mask == robot + ((torso + 1) << 24), :3].astype(int)
        assert np.any(chest.min(axis=1) > 200)
        assert np.any(chest.max(axis=1) < 60)
        assert np.any(chest[:, 2] - chest[:, 0] > 60)
    finally:
        pb.disconnect()
