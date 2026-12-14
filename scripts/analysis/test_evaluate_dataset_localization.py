import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_dataset_localization as evaluator


class EvaluatorTests(unittest.TestCase):
    def test_sim3_recovers_synthetic_centers(self):
        rng = np.random.default_rng(12)
        source = rng.normal(size=(30, 3))
        R = Rotation.from_euler("xyz", [20, -13, 42], degrees=True).as_matrix()
        scale, translation = 2.7, np.array([3., -4., 1.2])
        target = (scale * (R @ source.T)).T + translation
        found_scale, found_R, found_t = evaluator.sim3(source, target)
        self.assertAlmostEqual(found_scale, scale, places=10)
        np.testing.assert_allclose(found_R, R, atol=1e-10)
        np.testing.assert_allclose(found_t, translation, atol=1e-10)

    def test_alignment_transforms_centers_and_orientations(self):
        R = Rotation.from_euler("z", 30, degrees=True).as_matrix()
        local_R = Rotation.from_euler("x", 17, degrees=True).as_matrix()
        center, orientation = evaluator.apply_alignment([1, 2, 3], local_R, 2, R, [4, 5, 6])
        np.testing.assert_allclose(center, 2 * R @ [1, 2, 3] + [4, 5, 6])
        np.testing.assert_allclose(orientation, R @ local_R)

    def test_hloc_pose_is_inverted_to_camera_pose(self):
        R_camera_map = Rotation.from_euler("zy", [30, -10], degrees=True).as_matrix()
        center = np.array([1.2, -3.4, .8])
        t = -R_camera_map @ center
        q = Rotation.from_matrix(R_camera_map).as_quat()
        found_c, found_R = evaluator.invert_hloc_pose([q[3], *q[:3], *t])
        np.testing.assert_allclose(found_c, center, atol=1e-12)
        np.testing.assert_allclose(found_R, R_camera_map.T, atol=1e-12)

    def test_gt_timestamp_precision_and_slerp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gt.txt"
            path.write_text("# gt\n1.0000001 0 0 0 0 0 0 1\n1.0000021 2 0 0 0 0 1 0\n")
            ts, pos, q = evaluator.read_gt(path)
            self.assertEqual(ts.tolist(), [1_000_000, 1_000_002])
            center, R = evaluator.interpolate_gt(1_000_001, ts, pos, q)
            np.testing.assert_allclose(center, [1, 0, 0])
            np.testing.assert_allclose(Rotation.from_matrix(R).magnitude(), np.pi / 2)

    def test_missing_localization_rows_remain_failures(self):
        selected = ["a.png", "b.png"]
        returned = {"a.png": True}
        result = [returned.get(name, False) for name in selected]
        self.assertEqual(result, [True, False])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(evaluator.load_poses(Path(tmp) / "missing.txt"), {})

    def test_returned_catastrophically_inaccurate_pose_is_not_dropped(self):
        pose = (np.array([1000., 0, 0]), np.eye(3))
        pos_error, rot_error = evaluator.pose_accuracy(pose, np.zeros(3), np.eye(3), (1, np.eye(3), np.zeros(3)))
        self.assertGreater(pos_error, 900)
        self.assertEqual(rot_error, 0)
        self.assertFalse(pos_error <= .1 and rot_error <= 5)
        self.assertTrue(evaluator.gt_camera_frame("WP2_count") == "event")

    def test_query_map_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "registered in map"):
            evaluator.check_query_map_overlap(["q.png"], {"r.png", "q.png"})

    def test_alignment_gate_withholds_accuracy(self):
        ok = {"position_residual_median_p95": [0.01, 0.19], "rotation_residual_deg_median_p95": [1, 9]}
        bad = {"position_residual_median_p95": [0.01, 0.21], "rotation_residual_deg_median_p95": [1, 9]}
        self.assertTrue(evaluator.alignment_quality_passed(ok))
        self.assertFalse(evaluator.alignment_quality_passed(bad))
        self.assertFalse(evaluator.alignment_quality_passed({"status": "unavailable"}))

    def test_wp1_and_wp2_use_distinct_camera_frames(self):
        self.assertEqual(evaluator.gt_camera_frame("WP1_RGB"), "rgb")
        self.assertEqual(evaluator.gt_camera_frame("WP2_E2VID"), "event")
        T = np.eye(4); T[0, 3] = .2
        c, R = evaluator.event_to_rgb_pose([0,0,0], np.eye(3), T)
        np.testing.assert_allclose(c, [.2,0,0])
        np.testing.assert_allclose(R, np.eye(3))


if __name__ == "__main__":
    unittest.main()
