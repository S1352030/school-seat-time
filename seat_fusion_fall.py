"""Confirm model2's fall candidates with posture measured across frames."""

import math
from dataclasses import dataclass

import numpy as np

from seat_pose_fall import MAX_POSE_GAP_SEC, PoseFallMonitor


FALL_PROBABILITY = 0.50
POSTURE_EVIDENCE = 0.65
CONFIRM_SECONDS = 0.10
SCORE_MEMORY_SECONDS = 0.18
MOTION_WINDOW_SECONDS = 1.0
FAST_DROP_SECONDS = 0.32
FAST_DROP_PROBABILITY = 0.80


def fraction(value, low, high):
    return max(0.0, min(1.0, (value - low) / (high - low)))


@dataclass
class FallPosture:
    angle: float | None
    hip_y: float | None
    torso_length: float
    aspect: float


def measure_fall_posture(box, keypoints):
    x1, y1, x2, y2 = box
    aspect = (x2 - x1) / max(y2 - y1, 1)
    joints = np.asarray(keypoints)
    shoulders, hips = joints[[5, 6]], joints[[11, 12]]
    shoulders = shoulders[np.isfinite(shoulders).all(axis=1) & (shoulders[:, 2] >= 0.25)]
    hips = hips[np.isfinite(hips).all(axis=1) & (hips[:, 2] >= 0.25)]
    if not len(shoulders) or not len(hips):
        return FallPosture(None, None, 0.0, aspect)
    hip_x, hip_y = hips[:, :2].mean(axis=0)
    shoulder_x, shoulder_y = shoulders[:, :2].mean(axis=0)
    dx, dy = abs(shoulder_x - hip_x), abs(shoulder_y - hip_y)
    length = math.hypot(dx, dy)
    if length < 12:
        return FallPosture(None, None, 0.0, aspect)
    return FallPosture(math.degrees(math.atan2(dx, dy)), float(hip_y), length, aspect)


@dataclass
class FusionTrack:
    last_seen: float
    upright: tuple[float, FallPosture] | None = None
    candidate_since: float | None = None
    last_positive: tuple[float, float] | None = None

    def observe(self, now, score, pose):
        self.last_seen = now
        if pose.angle is not None and pose.angle <= 35 and score < FALL_PROBABILITY:
            self.upright = (now, pose)
        if score >= FALL_PROBABILITY:
            self.last_positive = (now, score)

        tilt = fraction(pose.angle or 0, 40, 75)
        width = fraction(pose.aspect, 0.75, 1.25)
        drop = 0.0
        widened = False
        seconds_since_upright = math.inf
        if self.upright is not None and pose.hip_y is not None:
            previous_time, previous_pose = self.upright
            seconds_since_upright = now - previous_time
            if seconds_since_upright <= MOTION_WINDOW_SECONDS:
                relative_drop = (pose.hip_y - previous_pose.hip_y) / previous_pose.torso_length
                drop = fraction(relative_drop, 0.30, 0.85)
                widened = pose.aspect >= 1.30 * previous_pose.aspect

        # A fast observed drop can confirm a fall toward the camera with little visible tilt.
        if (widened and score >= FAST_DROP_PROBABILITY and seconds_since_upright <= FAST_DROP_SECONDS
                and drop >= 0.80 and pose.aspect >= 0.60):
            return True

        posture = max(width, 0.50 * tilt + 0.50 * drop, 0.60 * width + 0.40 * drop)
        recent_positive = self.last_positive is not None and now - self.last_positive[0] <= SCORE_MEMORY_SECONDS
        if not recent_positive or posture < POSTURE_EVIDENCE:
            self.candidate_since = None
            return False
        if self.candidate_since is None:
            self.candidate_since = now
        return now - self.candidate_since >= CONFIRM_SECONDS


class FusionFallMonitor(PoseFallMonitor):
    def __init__(self, model, classifier, device):
        super().__init__(model, device)
        self._classifier = classifier

    def start_frame(self, frame, now, tracked_people):
        detections = self.match_detections(frame, tracked_people)
        scores = self._classifier.predict(frame, detections) if detections else {}
        self.observe_detections(now, detections, scores)

    def observe_detections(self, now, detections, scores):
        self._frame_alert = None
        self._observations = {}
        self._tracks = {
            track_id: track for track_id, track in self._tracks.items()
            if 0 < now - track.last_seen <= MAX_POSE_GAP_SEC
        }
        for track_id, track in self._tracks.items():
            if track_id not in scores:
                track.candidate_since = None
                track.last_positive = None
        for track_id, score in scores.items():
            box, keypoints = detections[track_id]
            posture = measure_fall_posture(box, keypoints)
            track = self._tracks.get(track_id)
            if track is None:
                self._tracks[track_id] = track = FusionTrack(now)
            fallen = track.observe(now, score, posture)
            alert_score = track.last_positive[1] if fallen else score
            self._observations[track_id] = (alert_score, posture.angle, fallen)

    def assess_person(self, frame, box, track_id, confidence):
        label = f"P#{track_id}" if track_id is not None else "Person"
        observation = self._observations.get(track_id)
        if observation is None:
            return (255, 180, 0), f"{label} | Pose unavailable"
        score, angle, fallen = observation
        if fallen:
            alert_text = f"{label} Fall"
            if self._frame_alert is None or score > self._frame_alert[1]:
                self._frame_alert = (alert_text, score, angle)
            return (0, 0, 255), f"{alert_text} | {score:.2f}"
        if score >= FALL_PROBABILITY:
            return (0, 200, 255), f"{label} | Possible fall"
        return (255, 180, 0), label
