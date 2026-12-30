#!/usr/bin/env python3
"""Deterministic WP3 cam1 calibration and pose-frame tests."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import json
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notebook"))
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from vamr_utils import event_pnp_pose_to_world, event_query_camera, rgb_world_pose_to_event


class WP3CameraFrameTests(unittest.TestCase):
    def test_query_camera_uses_cam1_intrinsics_and_dimensions(self):
        params = [560.0, 561.0, 313.0, 217.0, -0.1, 0.2, -0.004, -0.003]
        camera = event_query_camera({"params": params, "size": (640, 480)})
        self.assertEqual(camera["camera_name"], "cam1")
        self.assertEqual((camera["width"], camera["height"]), (640, 480))
        np.testing.assert_allclose(camera["K"], [[560, 0, 313], [0, 561, 217], [0, 0, 1]])
        self.assertEqual(camera["colmap_opencv"], params)

    def test_query_camera_rejects_missing_cam1_parameters(self):
        with self.assertRaisesRegex(ValueError, "cam1 OpenCV"):
            event_query_camera({"size": (640, 480)})

    def test_notebook_builds_event_pnp_model_from_cam1(self):
        notebook = json.loads((ROOT / "notebook/vamr_pipeline.ipynb").read_text())
        sources = ["".join(cell.get("source", [])) for cell in notebook["cells"]]
        wp3 = "\n".join(sources)
        self.assertIn('event_query_camera(cam1)', wp3)
        self.assertIn('width=W1, height=H1, params=event_camera["colmap_opencv"]', wp3)
        self.assertIn('event_pnp_pose_to_world(ret["cam_from_world"])', wp3)

    def test_pnp_world_to_cam_pose_is_inverted_once(self):
        rotation_cw = Rotation.from_euler("z", 30, degrees=True)
        center_wc = np.array([1.0, -2.0, 0.5])
        translation_cw = -rotation_cw.apply(center_wc)
        pose_cw = SimpleNamespace(rotation=rotation_cw, translation=translation_cw)
        center_result, rotation_result = event_pnp_pose_to_world(pose_cw)
        np.testing.assert_allclose(center_result, center_wc, atol=1e-12)
        np.testing.assert_allclose(rotation_result.as_matrix(), rotation_cw.inv().as_matrix(), atol=1e-12)

    def test_rgb_pose_conversion_uses_T_event_rgb_inverse_direction(self):
        T_event_rgb = np.eye(4)
        T_event_rgb[:3, :3] = Rotation.from_euler("z", 10, degrees=True).as_matrix()
        T_event_rgb[:3, 3] = [0.1, -0.2, 0.03]
        center_rgb = np.array([2.0, 3.0, 4.0])
        rotation_rgb = Rotation.from_euler("xyz", [5, 15, -20], degrees=True)
        center_event, rotation_event = rgb_world_pose_to_event(center_rgb, rotation_rgb, T_event_rgb)
        T_rgb_event = np.linalg.inv(T_event_rgb)
        expected_rotation = rotation_rgb.as_matrix() @ T_rgb_event[:3, :3]
        expected_center = center_rgb + rotation_rgb.as_matrix() @ T_rgb_event[:3, 3]
        np.testing.assert_allclose(center_event, expected_center, atol=1e-12)
        np.testing.assert_allclose(rotation_event.as_matrix(), expected_rotation, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
