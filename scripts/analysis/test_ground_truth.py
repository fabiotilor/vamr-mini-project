import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ground_truth import (GroundTruth, GroundTruthError, event_pose_to_rgb,
                          load_official_T_E_R,
                          pose_errors, summarize_pose_errors)


def transform(rotation, translation):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rotation).as_matrix()
    T[:3, 3] = translation
    return T


class TransformTests(unittest.TestCase):
    def test_official_calibration_extrinsic_is_loaded_unrounded(self):
        repo = Path(__file__).resolve().parents[2]
        T, member = load_official_T_E_R(repo / "data/official_calibration/00_calib_results.zip")
        self.assertIn("camchain", member)
        self.assertAlmostEqual(T[0, 3], -0.00011238613157578769, places=15)
        self.assertAlmostEqual(T[1, 3], -0.0005981481496958399, places=15)
        self.assertAlmostEqual(T[2, 3], -0.004416681577516066, places=15)

    def test_identity_extrinsic(self):
        gt = GroundTruth.from_arrays([0, 100], [[0, 0, 0], [1, 2, 3]],
                                     [[0, 0, 0, 1], [0, 0, 0, 1]])
        c, R = gt.interpolate_event(50, np.eye(4))
        np.testing.assert_allclose(c, [.5, 1, 1.5])
        np.testing.assert_allclose(R.as_matrix(), np.eye(3), atol=1e-12)

    def test_known_nonidentity_rgb_to_event_and_round_trip(self):
        T_E_R = transform([0.1, -0.2, 0.05], [0.03, -0.02, 0.01])
        R_W_R = Rotation.from_rotvec([0.3, 0.1, -0.2])
        c_W_R = np.array([1., 2., -1.])
        gt = GroundTruth.from_arrays([0, 100], [c_W_R, c_W_R],
                                     [R_W_R.as_quat(), R_W_R.as_quat()])
        c_W_E, R_W_E = gt.interpolate_event(0, T_E_R)
        expected_R = R_W_R.as_matrix() @ T_E_R[:3, :3].T
        expected_c = c_W_R - R_W_R.as_matrix() @ T_E_R[:3, :3].T @ T_E_R[:3, 3]
        np.testing.assert_allclose(c_W_E, expected_c, atol=1e-12)
        np.testing.assert_allclose(R_W_E.as_matrix(), expected_R, atol=1e-12)
        c_back, R_back = event_pose_to_rgb(c_W_E, R_W_E, T_E_R)
        np.testing.assert_allclose(c_back, c_W_R, atol=1e-12)
        np.testing.assert_allclose(R_back.as_matrix(), R_W_R.as_matrix(), atol=1e-12)

    def test_extrinsic_is_applied_once(self):
        T = transform([0, 0, 0], [.1, 0, 0])
        gt = GroundTruth.from_arrays([0, 10], [[0, 0, 0], [0, 0, 0]],
                                     [[0, 0, 0, 1], [0, 0, 0, 1]])
        c1, r1 = gt.interpolate_event(0, T)
        np.testing.assert_allclose(c1, [-.1, 0, 0])
        np.testing.assert_allclose(r1.as_matrix(), np.eye(3))
        self.assertFalse(np.allclose(c1, [-.2, 0, 0]))


class InterpolationTests(unittest.TestCase):
    def setUp(self):
        q = [Rotation.from_rotvec([0, 0, a]).as_quat() for a in (0, 0.5, 1.)]
        self.gt = GroundTruth.from_arrays([0, 100, 200], [[0, 0, 0], [1, 2, 3], [2, 4, 6]], q)

    def test_position_interpolation(self):
        p, _ = self.gt.interpolate_rgb(50)
        np.testing.assert_allclose(p, [.5, 1, 1.5])

    def test_quaternion_slerp(self):
        _, r = self.gt.interpolate_rgb(50)
        np.testing.assert_allclose(r.as_rotvec(), [0, 0, .25], atol=1e-10)

    def test_duplicate_and_nonmonotonic_timestamps_rejected(self):
        with self.assertRaisesRegex(GroundTruthError, "duplicate"):
            GroundTruth.from_arrays([0, 0], [[0, 0, 0]] * 2, [[0, 0, 0, 1]] * 2)
        with self.assertRaisesRegex(GroundTruthError, "strictly increasing"):
            GroundTruth.from_arrays([0, 20, 10], [[0, 0, 0]] * 3, [[0, 0, 0, 1]] * 3)

    def test_extrapolation_rejected(self):
        with self.assertRaisesRegex(GroundTruthError, "outside"):
            self.gt.interpolate_rgb(-1)
        with self.assertRaisesRegex(GroundTruthError, "outside"):
            self.gt.interpolate_rgb(201)

    def test_large_gap_rejected_but_normal_gap_valid(self):
        gap = GroundTruth.from_arrays([0, 100, 200, 10000], [[0, 0, 0]] * 4,
                                      [[0, 0, 0, 1]] * 4)
        with self.assertRaisesRegex(GroundTruthError, "gap"):
            gap.interpolate_rgb(5000)
        self.assertEqual(gap.interpolate_rgb(50)[0].tolist(), [0, 0, 0])


class MetricTests(unittest.TestCase):
    def test_known_pose_errors(self):
        t, r = pose_errors([1, 0, 0], Rotation.from_rotvec([0, 0, np.pi / 2]),
                           [0, 0, 0], Rotation.identity())
        self.assertAlmostEqual(t, 1.)
        self.assertAlmostEqual(r, 90.)

    def test_invalid_groundtruth_counted_but_excluded_from_error_metrics(self):
        rows = [
            {"groundtruth_valid": True, "position_error_m": .1, "rotation_error_deg": 2.},
            {"groundtruth_valid": False, "position_error_m": "", "rotation_error_deg": ""},
        ]
        summary = summarize_pose_errors(rows)
        self.assertEqual(summary["valid_evaluated_queries"], 1)
        self.assertEqual(summary["rejected_queries"], 1)
        self.assertAlmostEqual(summary["position_error_cm"]["median"], 10.)
        self.assertAlmostEqual(summary["rotation_error_deg"]["mean"], 2.)


if __name__ == "__main__":
    unittest.main()
