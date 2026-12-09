import unittest
from types import SimpleNamespace

import numpy as np
import torch

from seat_fusion_fall import FusionFallMonitor


UPRIGHT_BOX = (10, 15, 105, 180)
FALL_BOX = (0, 100, 120, 170)


def skeleton(shoulder, hip):
    points = np.zeros((17, 3), dtype=np.float32)
    for pair, (x, y) in zip(((5, 6), (11, 12)), (shoulder, hip)):
        for index, offset in zip(pair, (-5, 5)):
            points[index] = (x + offset, y, 0.9)
    return points


class FusionFallTests(unittest.TestCase):
    def setUp(self):
        self.monitor = FusionFallMonitor(None, None, "cpu")
        self.upright = skeleton((60, 35), (60, 85))
        self.fallen = skeleton((25, 130), (75, 140))

    def observe(self, now, track_id, score, box, points):
        self.monitor.observe_detections(now, {track_id: (box, points)}, {track_id: score})
        _, label = self.monitor.assess_person(None, box, track_id, 0.9)
        return label, self.monitor.finish_frame()

    def test_high_score_while_sitting_stays_unconfirmed(self):
        seated = skeleton((55, 82), (70, 130))
        self.observe(0, 7, 0.1, UPRIGHT_BOX, self.upright)
        for now in (0.2, 0.3, 0.4, 0.5):
            label, alert = self.observe(now, 7, 0.99, (25, 65, 105, 180), seated)
            self.assertIn("Possible fall", label)
            self.assertIsNone(alert)

    def test_low_posture_confirms_without_an_upright_frame(self):
        self.assertIsNone(self.observe(0, 7, 0.95, FALL_BOX, self.fallen)[1])
        self.assertIsNone(self.observe(0.07, 7, 0.95, FALL_BOX, self.fallen)[1])
        self.assertEqual(self.observe(0.25, 7, 0.95, FALL_BOX, self.fallen)[1][0], "P#7 Fall")

    def test_long_bend_without_hip_drop_stays_unconfirmed(self):
        bent = skeleton((15, 80), (65, 85))
        self.observe(0, 7, 0.1, UPRIGHT_BOX, self.upright)
        for now in (0.2, 0.3, 0.4, 0.5):
            self.assertIsNone(self.observe(now, 7, 0.98, (5, 65, 105, 185), bent)[1])

    def test_fast_drop_can_confirm_with_little_tilt(self):
        low_torso = skeleton((55, 78), (60, 132))
        self.observe(0, 7, 0.1, UPRIGHT_BOX, self.upright)
        _, alert = self.observe(0.2, 7, 0.94, (20, 65, 115, 180), low_torso)
        self.assertIsNotNone(alert)
        self.assertLess(alert[2], 10)

    def test_track_change_and_missing_frame_reset_confirmation(self):
        self.observe(0, 7, 0.95, FALL_BOX, self.fallen)
        self.assertIsNone(self.observe(0.2, 8, 0.95, FALL_BOX, self.fallen)[1])
        self.monitor.observe_detections(0.25, {}, {})
        self.assertIsNone(self.observe(0.4, 8, 0.95, FALL_BOX, self.fallen)[1])
        self.assertEqual(self.observe(0.6, 8, 0.95, FALL_BOX, self.fallen)[1][0], "P#8 Fall")

    def test_short_classifier_dip_keeps_continuous_posture_evidence(self):
        self.observe(0, 7, 0.95, FALL_BOX, self.fallen)
        self.assertIsNone(self.observe(0.07, 7, 0.45, FALL_BOX, self.fallen)[1])
        self.assertEqual(self.observe(0.13, 7, 0.45, FALL_BOX, self.fallen)[1][1], 0.95)
        self.assertIsNone(self.observe(0.2, 7, 0.45, FALL_BOX, self.fallen)[1])

    def test_wide_pose_can_confirm_with_occluded_hips(self):
        self.fallen[11:13, 2] = 0.1
        self.observe(0, 7, 0.95, FALL_BOX, self.fallen)
        _, alert = self.observe(0.2, 7, 0.95, FALL_BOX, self.fallen)
        self.assertEqual(alert, ("P#7 Fall", 0.95, None))

    def test_frame_matches_reordered_pose_detections_to_person_ids(self):
        other_box = (160, 15, 255, 180)
        other = skeleton((210, 35), (210, 85))
        predictions = [
            SimpleNamespace(
                boxes=SimpleNamespace(xyxy=torch.tensor(boxes)),
                keypoints=SimpleNamespace(data=torch.from_numpy(np.stack(points))),
            )
            for boxes, points in (
                ([FALL_BOX, other_box], [self.fallen, other]),
                ([other_box, FALL_BOX], [other, self.fallen]),
            )
        ]
        model = SimpleNamespace(predict=lambda *args, **kwargs: [predictions.pop(0)])
        classifier = SimpleNamespace(predict=lambda frame, detections: {
            track_id: 0.95 if box[0] < 100 else 0.1 for track_id, (box, _) in detections.items()
        })
        monitor = FusionFallMonitor(model, classifier, "cpu")
        tracks = {7: FALL_BOX, 8: other_box}
        for now in (0.0, 0.15):
            monitor.start_frame(None, now, tracks)
        monitor.assess_person(None, other_box, 8, 0.9)
        self.assertIsNone(monitor.finish_frame())
        monitor.assess_person(None, FALL_BOX, 7, 0.9)
        self.assertEqual(monitor.finish_frame()[0], "P#7 Fall")
