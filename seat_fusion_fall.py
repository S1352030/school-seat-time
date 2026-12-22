"""Confirm model2's fall candidates with posture measured across frames."""

import json
import math
import threading
import time
from dataclasses import dataclass

import numpy as np

from seat_tracking import best_pairs, intersection_area


FALL_PROBABILITY = 0.50
POSTURE_EVIDENCE = 0.65
CONFIRM_SECONDS = 0.10
SCORE_MEMORY_SECONDS = 0.18
MOTION_WINDOW_SECONDS = 1.0
FAST_DROP_SECONDS = 0.32
FAST_DROP_PROBABILITY = 0.80
MAX_POSE_GAP_SEC = 0.40
POSE_MATCH_IOU = 0.30
FALL_ALERT_COOLDOWN = 4.0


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
    last_positive: float | None = None

    def observe(self, now, score, pose):
        self.last_seen = now
        if pose.angle is not None and pose.angle <= 35 and score < FALL_PROBABILITY:
            self.upright = (now, pose)
        if score >= FALL_PROBABILITY:
            self.last_positive = now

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
        recent_positive = self.last_positive is not None and now - self.last_positive <= SCORE_MEMORY_SECONDS
        if not recent_positive or posture < POSTURE_EVIDENCE:
            self.candidate_since = None
            return False
        if self.candidate_since is None:
            self.candidate_since = now
        return now - self.candidate_since >= CONFIRM_SECONDS


@dataclass
class StreakTrack:
    """Comparison rule from docs/seat_finder11.py, evaluated on the same fresh scores."""
    reference_height: float = 0.0
    streak: int = 0

    def observe(self, box, points, score):
        x1, y1, x2, y2 = map(int, box)
        width, height = max(1, x2 - x1), max(1, y2 - y1)
        # The reference implementation measures geometry in normalized crop coordinates.
        xy = np.clip((points[:, :2] - (x1, y1)) / (width, height), 0, 1)
        valid = np.isfinite(points).all(axis=1) & (points[:, 2] >= 0.25)

        def midpoint(start, stop):
            group = xy[start:stop][valid[start:stop]]
            return group.mean(axis=0) if len(group) else None

        shoulders, hips = midpoint(5, 7), midpoint(11, 13)
        upright = True
        if shoulders is not None and hips is not None:
            dx, dy = abs(shoulders - hips)
            upright = math.degrees(math.atan2(dx, max(dy, 1e-6))) < 25
        if upright and height > width:
            self.reference_height = max(self.reference_height * 0.98, height)
        head = midpoint(0, 5)
        front = (
            score >= 0.35 and hips is not None and valid[13:15].any()
            and (head is None or hips[1] - head[1] <= 0.08 or head[1] >= 0.68)
            and height <= 0.55 * self.reference_height and width / height >= 1.15
        )
        self.streak = self.streak + 1 if score >= 0.52 or front else 0
        return self.streak >= 5


def _beep():
    try:
        import winsound
        winsound.Beep(1200, 350)
    except (ImportError, RuntimeError):
        pass


class FusionFallMonitor:
    def __init__(self, model, classifier, device, *, pose_size=416, comparison_log=None):
        self._model = model
        self._classifier = classifier
        self._device = str(device)
        self._pose_size = pose_size
        self._precision = {}
        if self._device.startswith("cuda"):
            from ultralytics.utils import DEFAULT_CFG_DICT
            self._precision = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
        self._comparison_log = comparison_log
        self._last_alert_time = 0.0
        self.interrupt()

    def interrupt(self):
        self._tracks = {}
        self._streaks = {}
        self._observations = {}
        self._frame_alert = None

    def _match_detections(self, frame, tracked_people):
        if not tracked_people:
            return {}
        result = self._model.predict(
            frame, device=self._device, imgsz=self._pose_size, conf=0.35, verbose=False, **self._precision,
        )[0]
        if result.boxes is None or result.keypoints is None:
            return {}
        pose_boxes = result.boxes.xyxy.tolist()
        keypoints = result.keypoints.data.float().cpu().numpy()
        track_ids = list(tracked_people)
        scores = [
            [self._match_score(box, pose_box) for pose_box in pose_boxes]
            for box in tracked_people.values()
        ]
        return {
            track_ids[person_idx]: (pose_boxes[pose_idx], keypoints[pose_idx])
            for person_idx, pose_idx in best_pairs(scores)
        }

    @staticmethod
    def _match_score(box, pose_box):
        overlap = intersection_area(box, pose_box)
        if overlap == 0:
            return 0.0
        union = intersection_area(box, box) + intersection_area(pose_box, pose_box) - overlap
        score = overlap / union
        return score if score >= POSE_MATCH_IOU else 0.0

    def start_frame(self, frame, now, tracked_people):
        detections = self._match_detections(frame, tracked_people)
        scores = self._classifier.predict(frame, detections) if detections else {}
        self.observe_detections(now, detections, scores)
        return detections

    def observe_detections(self, now, detections, scores):
        self._frame_alert = None
        self._observations = {}
        self._tracks = {
            track_id: track for track_id, track in self._tracks.items()
            if 0 < now - track.last_seen <= MAX_POSE_GAP_SEC
        }
        self._streaks = {key: value for key, value in self._streaks.items()
                         if key in self._tracks and key in scores}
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
            self._observations[track_id] = (score, posture.angle, fallen)
            if self._comparison_log is not None:
                streak = self._streaks.setdefault(track_id, StreakTrack())
                alternate = streak.observe(box, keypoints, score)
                print(json.dumps({
                    "seconds": round(now, 4), "track": track_id, "fall_probability": float(score),
                    "fusion": fallen, "five_frames": alternate,
                }), file=self._comparison_log)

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
            return (0, 0, 255), f"{alert_text} | {score:.1%}"
        if score >= FALL_PROBABILITY:
            return (0, 200, 255), f"{label} | Possible fall {score:.1%}"
        return (255, 180, 0), f"{label} | P(fall) {score:.1%}"

    def finish_frame(self):
        return self._frame_alert

    def notify_if_due(self, alert, now):
        if now - self._last_alert_time <= FALL_ALERT_COOLDOWN:
            return
        event_type, score, angle_deg = alert
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        angle = f"{angle_deg:.1f}°" if angle_deg is not None else "未入鏡"
        print(f"[跌倒通報] {timestamp} | {event_type} | 當幀跌倒機率: {score:.1%} | 傾角: {angle}")
        self._last_alert_time = now
        threading.Thread(target=_beep, daemon=True).start()
