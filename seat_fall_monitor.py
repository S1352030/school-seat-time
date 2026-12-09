"""整合畫面使用的人物跌倒辨識與警報狀態。"""

import math
from collections import deque
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import transforms

from fall_alert import load_model, match_person_track, trigger_alert


FALL_PROB_THRESH = 0.35
FALL_ANGLE_DEG = 42.0
EXTREME_FALL_ANGLE = 58.0
FALL_ALERT_COOLDOWN = 4.0
FALL_CONFIRM_FRAMES = 2


def load_fall_classifier(weights_path: Path, device: torch.device):
    if not weights_path.is_file():
        print(f"[警告] 找不到跌倒權重檔: {weights_path}，將僅啟動找位與溫控功能。")
        return None, []
    return load_model(weights_path, device)


def classify_fall_direction(box_history: deque, fall_prob: float, alert_angle_deg: float = FALL_ANGLE_DEG):
    if len(box_history) < 2:
        return None, 0.0, 0.0

    old = box_history[0]
    curr = box_history[-1]

    curr_angle_deg = math.degrees(math.atan(curr[6]))
    prev_angle_deg = math.degrees(math.atan(old[6]))
    angle_delta = curr_angle_deg - prev_angle_deg

    dx = curr[4] - old[4]
    dy = curr[5] - old[5]

    is_tilted = (curr_angle_deg >= alert_angle_deg) or (angle_delta >= 12.0) or (dy > 25)
    is_extreme_flat = (curr_angle_deg >= EXTREME_FALL_ANGLE) and (fall_prob >= 0.15)

    if (fall_prob >= FALL_PROB_THRESH and is_tilted) or is_extreme_flat:
        direction = "Fall Forward" if dx >= 0 else "Fall Backward"
        score_to_show = max(fall_prob, min(0.95, curr_angle_deg / 85.0))
        return direction, score_to_show, curr_angle_deg

    return None, 0.0, curr_angle_deg


def trigger_fall_alert(event_type: str, score: float, angle_deg: float | None):
    trigger_alert(event_type, score, angle_deg)
    try:
        import winsound
        winsound.Beep(1200, 350)
    except Exception:
        pass


class FallAlertNotifier:
    def __init__(self):
        self._last_alert_time = 0.0

    def notify_if_due(self, alert, now: float):
        if now - self._last_alert_time > FALL_ALERT_COOLDOWN:
            trigger_fall_alert(*alert)
            self._last_alert_time = now


class FallMonitor(FallAlertNotifier):
    def __init__(self, weights_path: Path, device: torch.device):
        super().__init__()
        self._classifier, classes = load_fall_classifier(weights_path, device)
        self._fall_class_indices = [idx for idx, name in enumerate(classes) if "fall" in name.lower()]
        self._device = device
        self._preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self._tracks = {}
        self._next_id = 1
        self._frame_alert = None
        self._fall_streak = 0

    def start_frame(self, frame=None, now=None, tracked_people=None):
        self._frame_alert = None

    def interrupt(self):
        self._tracks.clear()
        self._frame_alert = None
        self._fall_streak = 0

    def assess_person(self, frame, box, track_id, confidence):
        color = (255, 180, 0)
        if self._classifier is None:
            label = f"P#{track_id}" if track_id is not None else "Person"
            return color, f"{label} ({confidence:.2f})"

        fall_id, history = self._update_history(box, track_id)
        fall_prob = self._predict_fall(frame, box)
        event, score, angle = classify_fall_direction(history, fall_prob)
        if event:
            alert_text = f"P#{fall_id} {event}"
            self._frame_alert = (alert_text, score, angle)
            return (0, 0, 255), f"{alert_text} ({score:.2f})"
        return color, f"P#{fall_id} OK | {angle:.0f}deg"

    def _update_history(self, box, track_id):
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        aspect = (x2 - x1) / (y2 - y1)
        fall_id = track_id if track_id is not None else match_person_track(self._tracks, cx, cy)
        if fall_id is None:
            fall_id = self._next_id
            self._next_id += 1
        if fall_id not in self._tracks:
            self._tracks[fall_id] = {"history": deque(maxlen=8)}
        history = self._tracks[fall_id]["history"]
        history.append((*box, cx, cy, aspect))
        return fall_id, history

    def _predict_fall(self, frame, box):
        x1, y1, x2, y2 = box
        crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        tensor = self._preprocess(Image.fromarray(crop)).unsqueeze(0).to(self._device)
        with torch.no_grad():
            probs = torch.softmax(self._classifier(tensor), dim=1)[0]
        return max((float(probs[idx].item()) for idx in self._fall_class_indices), default=0.0)

    def finish_frame(self):
        """記錄本幀結果，達到連續幀數時回傳警報。"""
        self._fall_streak = self._fall_streak + 1 if self._frame_alert else 0
        if self._fall_streak >= FALL_CONFIRM_FRAMES:
            return self._frame_alert
        return None
