"""啟動攝影機、整合偵測結果並處理操作。"""

import time
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from climate_control import ClimateControl
from seat_calibration import SEATS_FILE, load_saved_seats, select_seats_interactive
from seat_fall_monitor import FallMonitor
from seat_tracking import SeatTracker
from seat_view import (
    SUMMARY_HEIGHT,
    draw_ac_hud_on_frame,
    draw_fall_alert_banner,
    draw_label,
    draw_people_hud_on_frame,
    draw_seat_summary,
    draw_seats,
    draw_virtual_panel,
    handle_panel_click,
)


PROJECT_DIR = Path(__file__).resolve().parent
LEGACY_DIR = PROJECT_DIR / "整合版"
MODEL_PATH = PROJECT_DIR / "yolo11s.pt"
FALL_WEIGHTS_PATH = PROJECT_DIR / "fall_classifier.pth"

IMG_SIZE = 640
PERSON_CLASS_ID = 0
CHAIR_CLASS_ID = 56
PERSON_CONF = 0.45
CHAIR_CONF = 0.28
BASE_TRACK_CONF = min(PERSON_CONF, CHAIR_CONF)
TRACK_IOU = 0.50

CAMERA_WINDOW = "Seat Finder | S: seats   P: pause   V: controls   Q: quit"
PANEL_WINDOW = "Virtual Control Panel"


def annotate_frame(frame, boxes, tracker, now, person_style=None):
    """更新座位狀態，回傳畫面、人數與各座位狀態數量。"""
    annotated = frame.copy()
    height, width = frame.shape[:2]
    people_count = 0
    tracked_people = {}
    chairs = []

    if boxes is not None:
        classes = boxes.cls.int().tolist()
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(classes)
        for cls, coords, confidence, person_id in zip(classes, boxes.xyxy.int().tolist(), boxes.conf.tolist(), ids):
            x1, y1, x2, y2 = coords
            box = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if cls == PERSON_CLASS_ID and confidence >= PERSON_CONF:
                people_count += 1
                if person_id is not None:
                    tracked_people[person_id] = box
                color = (255, 180, 0)
                label = f"P#{person_id}" if person_id is not None else "Person"
                if person_style is not None:
                    color, label = person_style(frame, box, person_id, confidence)
                cv2.rectangle(annotated, box[:2], box[2:], color, 2)
                draw_label(annotated, label, box[0], box[1] - 8, color)
            elif cls == CHAIR_CLASS_ID and confidence >= CHAIR_CONF:
                chairs.append(box)

    tracker.update(tracked_people, chairs, now)
    counts = draw_seats(annotated, tracker, now)
    display = draw_seat_summary(annotated, tracker, counts, len(chairs))
    return display, people_count, counts


def track_detections(model, frame):
    results = model.track(
        frame,
        imgsz=IMG_SIZE,
        persist=True,
        classes=[PERSON_CLASS_ID, CHAIR_CLASS_ID],
        conf=BASE_TRACK_CONF,
        iou=TRACK_IOU,
        verbose=False,
    )
    return results[0].boxes if results else None


def open_control_panel(climate):
    cv2.namedWindow(PANEL_WINDOW)
    cv2.setMouseCallback(PANEL_WINDOW, handle_panel_click, climate)


def run_camera(model, fall_monitor, seats_file):
    climate = ClimateControl()
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            print("找不到攝影機，請確認攝影機是否已連接或被其他程式佔用。")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        open_control_panel(climate)

        fixed_seats = load_saved_seats(seats_file)
        tracker = SeatTracker(fixed_seats)
        paused = False
        show_panel = True
        last_display = None
        last_panel = draw_virtual_panel(climate, 0, Counter(), "Safety: OK")
        seat_now = 0.0
        prev_time = time.monotonic()

        while cap.isOpened():
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    print("找不到攝影機畫面")
                    break

                now = time.time()
                tick = time.monotonic()
                dt = tick - prev_time
                prev_time = tick
                seat_now += dt

                boxes = track_detections(model, frame)
                fall_monitor.start_frame()
                last_display, people_count, counts = annotate_frame(
                    frame, boxes, tracker, seat_now, fall_monitor.assess_person,
                )

                climate.update(people_count, seat_now, dt)
                camera_view = last_display[SUMMARY_HEIGHT:]
                draw_ac_hud_on_frame(camera_view, climate)
                draw_people_hud_on_frame(camera_view, people_count)

                fall_status = "Safety: OK"
                alert = fall_monitor.finish_frame()
                if alert is not None:
                    alert_text, _, _ = alert
                    fall_status = f"ALERT: {alert_text}"
                    draw_fall_alert_banner(camera_view, alert_text)
                    fall_monitor.notify_if_due(alert, now)

                last_panel = draw_virtual_panel(climate, people_count, counts, fall_status)

            if last_display is not None:
                show_frame = last_display
                if paused:
                    show_frame = last_display.copy()
                    draw_label(show_frame, "PAUSED", show_frame.shape[1] - 75, 24, (0, 200, 255))
                cv2.imshow(CAMERA_WINDOW, show_frame)
            if show_panel:
                cv2.imshow(PANEL_WINDOW, last_panel)

            key = cv2.waitKey(20 if paused else 1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("p"), ord("P")):
                paused = not paused
                prev_time = time.monotonic()
            elif key in (ord("v"), ord("V")):
                show_panel = not show_panel
                if show_panel:
                    open_control_panel(climate)
                else:
                    cv2.destroyWindow(PANEL_WINDOW)
            elif key in (ord("s"), ord("S")):
                edit_started = time.monotonic()
                updated = select_seats_interactive(frame, seats_file)
                # 排除框選座位所用的時間。
                prev_time += time.monotonic() - edit_started
                if updated != fixed_seats:
                    fixed_seats = updated
                    tracker = SeatTracker(fixed_seats)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def prefer_legacy_file(path: Path) -> Path:
    legacy_path = LEGACY_DIR / path.name
    return legacy_path if legacy_path.is_file() else path


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"啟動中... 運算裝置: {device}")

    model = YOLO(prefer_legacy_file(MODEL_PATH))
    fall_monitor = FallMonitor(prefer_legacy_file(FALL_WEIGHTS_PATH), device)
    run_camera(model, fall_monitor, prefer_legacy_file(SEATS_FILE))


if __name__ == "__main__":
    main()
