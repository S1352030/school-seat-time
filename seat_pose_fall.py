"""依同一追蹤 ID 的軀幹傾角與髖部下移判斷跌倒。"""

import math
from dataclasses import dataclass

from seat_fall_monitor import FallAlertNotifier
from seat_tracking import best_pairs, intersection_area


KEYPOINT_CONF = 0.45
MIN_TORSO_PIXELS = 12
POSE_MATCH_IOU = 0.30
UPRIGHT_DEG = 35.0
FALL_DEG = 55.0
MIN_DROP_TORSOS = 0.60
DROP_WINDOW_SEC = 0.75
CONFIRM_SEC = 0.10
MAX_POSE_GAP_SEC = 0.40


@dataclass
class TorsoPose:
    angle: float
    hip_y: float
    length: float
    confidence: float


def measure_torso(keypoints):
    left_shoulder, right_shoulder, left_hip, right_hip = (
        keypoints[index] for index in (5, 6, 11, 12)
    )
    joints = (left_shoulder, right_shoulder, left_hip, right_hip)
    if any(not all(math.isfinite(value) for value in joint) for joint in joints):
        return None
    confidence = float(min(joint[2] for joint in joints))
    if confidence < KEYPOINT_CONF:
        return None

    shoulder_x, shoulder_y = (left_shoulder[:2] + right_shoulder[:2]) / 2
    hip_x, hip_y = (left_hip[:2] + right_hip[:2]) / 2
    dx, dy = shoulder_x - hip_x, shoulder_y - hip_y
    length = math.hypot(dx, dy)
    if length < MIN_TORSO_PIXELS:
        return None
    return TorsoPose(math.degrees(math.atan2(abs(dx), abs(dy))), float(hip_y), length, confidence)


@dataclass
class PoseTrack:
    last_seen: float
    upright: tuple[float, TorsoPose] | None = None
    tilted_since: float | None = None

    def observe(self, pose, now):
        self.last_seen = now
        if pose.angle <= UPRIGHT_DEG:
            self.upright = (now, pose)
        if pose.angle < FALL_DEG:
            self.tilted_since = None
            return False

        if self.tilted_since is None and self.upright is not None:
            upright_time, upright_pose = self.upright
            hip_drop = pose.hip_y - upright_pose.hip_y
            if now - upright_time <= DROP_WINDOW_SEC and hip_drop >= MIN_DROP_TORSOS * upright_pose.length:
                self.tilted_since = now
                self.upright = None
        return self.tilted_since is not None and now - self.tilted_since >= CONFIRM_SEC


class PoseFallMonitor(FallAlertNotifier):
    def __init__(self, model, device):
        super().__init__()
        self._model = model
        self._device = str(device)
        self.interrupt()

    def interrupt(self):
        self._tracks = {}
        self._observations = {}
        self._frame_alert = None

    def start_frame(self, frame, now, tracked_people):
        self._frame_alert = None
        self._observations = {}
        visible_tracks = {}
        for track_id, (_, keypoints) in self.match_detections(frame, tracked_people).items():
            pose = measure_torso(keypoints)
            if pose is None:
                continue
            track = self._tracks.get(track_id)
            if track is None or not 0 < now - track.last_seen <= MAX_POSE_GAP_SEC:
                track = PoseTrack(now)
            visible_tracks[track_id] = track
            self._observations[track_id] = (pose, track.observe(pose, now))
        self._tracks = visible_tracks

    def match_detections(self, frame, tracked_people):
        if not tracked_people:
            return {}
        result = self._model.predict(frame, device=self._device, conf=0.35, verbose=False)[0]
        if result.boxes is None or result.keypoints is None:
            return {}
        pose_boxes = result.boxes.xyxy.tolist()
        keypoints = result.keypoints.data.cpu().numpy()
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

    def assess_person(self, frame, box, track_id, confidence):
        label = f"P#{track_id}" if track_id is not None else "Person"
        observation = self._observations.get(track_id)
        if observation is None:
            return (255, 180, 0), f"{label} | Pose unavailable"
        pose, fallen = observation
        if fallen:
            alert_text = f"{label} Fall"
            if self._frame_alert is None or pose.confidence > self._frame_alert[1]:
                self._frame_alert = (alert_text, pose.confidence, pose.angle)
            return (0, 0, 255), f"{alert_text} | {pose.angle:.0f}deg"
        return (255, 180, 0), f"{label} | {pose.angle:.0f}deg"

    def finish_frame(self):
        return self._frame_alert
