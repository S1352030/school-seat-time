import unittest
from types import SimpleNamespace

import numpy as np
import torch

from seat_pose_fall import PoseFallMonitor


def skeleton(shoulder, hip, confidence=0.9):
    points = np.zeros((17, 3), dtype=np.float32)
    for pair, (x, y) in zip(((5, 6), (11, 12)), (shoulder, hip)):
        for index, offset in zip(pair, (-5, 5)):
            points[index] = (x + offset, y, confidence)
    return points


class PoseFallTests(unittest.TestCase):
    def setUp(self):
        self.upright = skeleton((60, 30), (60, 80))
        self.fallen = skeleton((20, 130), (70, 135))
        self.box = (5, 5, 115, 180)
        self.result = None
        model = SimpleNamespace(predict=lambda *args, **kwargs: [self.result])
        self.monitor = PoseFallMonitor(model, "cpu")

    def observe(self, time, *poses):
        boxes = [box for box, _ in poses]
        self.result = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=torch.tensor(boxes)),
            keypoints=SimpleNamespace(data=torch.from_numpy(np.array([pose for _, pose in poses]))),
        )
        self.monitor.start_frame(None, time, {7: self.box})
        _, label = self.monitor.assess_person(None, self.box, 7, 0.9)
        return label, self.monitor.finish_frame()

    def test_fall_uses_matching_person_and_requires_sustained_tilt(self):
        other_box = (135, 5, 245, 180)
        other = self.upright.copy()
        other[:, 0] += 130
        self.assertIn("0deg", self.observe(0, (self.box, self.upright), (other_box, other))[0])
        self.assertIsNone(self.observe(0.25, (other_box, other), (self.box, self.fallen))[1])
        self.assertEqual(self.observe(0.40, (other_box, other), (self.box, self.fallen))[1][0],
                         "P#7 Fall")

    def test_person_bending_without_hip_drop_does_not_alert(self):
        bent = skeleton((20, 75), (70, 80))
        self.observe(0, (self.box, self.upright))
        for time in (0.2, 0.35, 0.5):
            label, alert = self.observe(time, (self.box, bent))
            self.assertIn("84deg", label)
            self.assertIsNone(alert)

    def test_occlusion_breaks_fall_evidence(self):
        self.observe(0, (self.box, self.upright))
        self.observe(0.25, (self.box, self.fallen))
        hidden = self.fallen.copy()
        hidden[11, 2] = 0.1
        label, alert = self.observe(0.30, (self.box, hidden))
        self.assertIn("Pose unavailable", label)
        self.assertIsNone(alert)
        for time in (0.4, 0.55):
            self.assertIsNone(self.observe(time, (self.box, self.fallen))[1])
