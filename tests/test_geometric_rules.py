import unittest

import numpy as np

from src.fall_detection.geometric_rules import (
    FallStatus,
    GeometricFallDetector,
    calculate_geometric_features,
)


def pose_upright(hip_y=150.0):
    points = np.zeros((17, 2), dtype=float)
    # Shoulder centre approximately (110, 80), hip centre (110, hip_y).
    points[5] = [100, 80]
    points[6] = [120, 80]
    points[11] = [100, hip_y]
    points[12] = [120, hip_y]
    return points


def pose_horizontal(hip_y=205.0):
    points = np.zeros((17, 2), dtype=float)
    # Shoulder centre approximately (90, 180), hip centre (160, hip_y).
    points[5] = [80, 180]
    points[6] = [100, 180]
    points[11] = [150, hip_y - 5]
    points[12] = [170, hip_y + 5]
    return points


class GeometricRulesTests(unittest.TestCase):
    def test_upright_pose_is_near_zero_degrees(self):
        features = calculate_geometric_features(
            pose_upright(), [60, 30, 160, 230]
        )
        self.assertAlmostEqual(features.torso_angle_deg, 0.0, places=3)
        self.assertAlmostEqual(features.bbox_aspect_ratio, 0.5, places=3)

    def test_horizontal_posture_without_fall_motion_is_not_a_fall_event(self):
        detector = GeometricFallDetector()
        result = detector.update(
            pose_horizontal(hip_y=205),
            [20, 150, 240, 250],
            timestamp=0.0,
            track_id="person-1",
        )
        self.assertEqual(result.status, FallStatus.HORIZONTAL_POSTURE)

    def test_sudden_downward_motion_plus_horizontal_pose_detects_fall(self):
        detector = GeometricFallDetector()
        first = detector.update(
            pose_upright(hip_y=150),
            [60, 30, 160, 230],
            timestamp=0.0,
            track_id="person-1",
        )
        self.assertEqual(first.status, FallStatus.NORMAL)

        result = detector.update(
            pose_horizontal(hip_y=210),
            [20, 160, 240, 260],
            timestamp=0.25,
            track_id="person-1",
        )
        self.assertEqual(result.status, FallStatus.FALL_DETECTED)
        self.assertTrue(result.is_fall_detected)
        self.assertGreaterEqual(result.torso_angle_deg, 60.0)
        self.assertGreaterEqual(result.bbox_aspect_ratio, 1.0)

    def test_invalid_pose_returns_unknown_without_crashing(self):
        detector = GeometricFallDetector()
        points = np.zeros((17, 2), dtype=float)
        result = detector.update(
            points,
            [0, 0, 100, 200],
            timestamp=0.0,
        )
        self.assertEqual(result.status, FallStatus.UNKNOWN)

    def test_bad_bbox_raises_in_feature_function(self):
        with self.assertRaises(ValueError):
            calculate_geometric_features(pose_upright(), [10, 10, 0, 20])


if __name__ == "__main__":
    unittest.main(verbosity=2)
