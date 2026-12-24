"""啟動攝影機、整合偵測結果並處理操作。"""

import argparse
import json
import math
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from climate_control import ClimateControl
from face_mosaic.privacy import DEFAULT_WEIGHTS, FaceMosaic
from pose_cog_classifier import PoseCoGClassifier
from seat_calibration import SEATS_FILE, load_calibration, select_seats_interactive
from seat_fusion_fall import FusionFallMonitor
from seat_tracking import MAX_FRAME_GAP_SEC, best_pairs, intersection_area
from seat_view import (
    SUMMARY_HEIGHT,
    draw_ac_hud_on_frame,
    draw_fall_alert_banner,
    draw_label,
    draw_people_hud_on_frame,
    draw_pose_metrics,
    draw_seat_summary,
    draw_seats,
    draw_skeleton,
    draw_table_notice,
    draw_tables,
    draw_virtual_panel,
    handle_panel_click,
)


PROJECT_DIR = Path(__file__).resolve().parent
LEGACY_DIR = PROJECT_DIR / "整合版"
MODEL_PATH = PROJECT_DIR / "yolo11s.pt"
POSE_MODEL_PATH = PROJECT_DIR / "yolo11s-pose.pt"
MODEL2_WEIGHTS_PATH = PROJECT_DIR / "model2" / "pose_cog_fall_classifier.pth"

IMG_SIZE = 640
PERSON_CONF = 0.45
CHAIR_CONF = 0.50
TABLEWARE_CONF = 0.35
TABLEWARE_NAMES = {"bowl", "cup", "fork", "knife", "spoon", "plate", "chopsticks"}
BASE_TRACK_CONF = 0.28  # 保留原追蹤器的低分候選，椅子另行篩選。
TRACK_IOU = 0.50

CAMERA_WINDOW = "Seat Finder | M: mosaic   K: skeleton   S: seats   P: pause   V: controls   Q: quit"
PANEL_WINDOW = "Virtual Control Panel"


def read_boxes(boxes, frame):
    if boxes is None:
        return
    height, width = frame.shape[:2]
    classes = boxes.cls.int().tolist()
    ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(classes)
    for cls, (x1, y1, x2, y2), confidence, track_id in zip(
        classes, boxes.xyxy.int().tolist(), boxes.conf.tolist(), ids
    ):
        box = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
        if box[2] > box[0] and box[3] > box[1]:
            yield cls, box, confidence, track_id


def annotate_frame(frame, boxes, tracker, now, person_style=None, *, raw_boxes=None,
                   person_class=0, chair_class=56, dish_classes=None, table_geometry_valid=True,
                   observations_valid=True, fall_monitor=None, source_time=None, show_skeleton=True, mosaic=None):
    """更新座位狀態，回傳畫面、人數與各座位狀態數量。"""
    annotated = frame.copy()
    if mosaic is not None:
        mosaic.update(frame)
        mosaic.cover(annotated)
    dish_classes = dish_classes or {}
    tracked_people = {
        track_id: box for cls, box, confidence, track_id in read_boxes(boxes, frame)
        if cls == person_class and confidence >= PERSON_CONF and track_id is not None
    }
    poses = {}
    if fall_monitor is not None:
        poses = fall_monitor.start_frame(frame, source_time if source_time is not None else now, tracked_people)
        person_style = fall_monitor.assess_person
    observations = raw_boxes if raw_boxes is not None else boxes
    people = []
    chairs = []
    dishes = []
    for cls, box, confidence, _ in read_boxes(observations, frame):
        if cls == person_class and confidence >= PERSON_CONF:
            people.append((box, confidence))
        elif cls == chair_class and confidence >= CHAIR_CONF:
            # 貼底且只露出一小段的物件（例如電風扇）不足以定位座位。
            height = frame.shape[0]
            if box[3] < height * 0.99 or box[3] - box[1] >= height * 0.30:
                chairs.append(box)
        elif cls in dish_classes and confidence >= TABLEWARE_CONF:
            dishes.append((box, dish_classes[cls]))

    people_ids = list(tracked_people)
    scores = []
    for box, _ in people:
        row = []
        for tracked_box in tracked_people.values():
            overlap = intersection_area(box, tracked_box)
            union = intersection_area(box, box) + intersection_area(tracked_box, tracked_box) - overlap
            row.append(overlap / union if overlap * 2 >= union else 0.0)
        scores.append(row)
    matched_ids = {row: people_ids[col] for row, col in best_pairs(scores)}
    if show_skeleton:
        for person_id in matched_ids.values():
            if person_id in poses:
                _, keypoints = poses[person_id]
                draw_skeleton(annotated, keypoints)
                draw_pose_metrics(annotated, keypoints, tracked_people[person_id])
    for i, (box, confidence) in enumerate(people):
        person_id = matched_ids.get(i)
        color = (255, 180, 0)
        label = f"P#{person_id}" if person_id is not None else "Person"
        if person_style is not None:
            color, label = person_style(frame, box, person_id, confidence)
        cv2.rectangle(annotated, box[:2], box[2:], color, 2)
        draw_label(annotated, label, box[0], box[1] - 8, color)

    tracker.update(
        tracked_people, chairs, now, visible_people=[box for box, _ in people],
        tableware=[box for box, _ in dishes],
        frame_valid=observations is not None and table_geometry_valid and observations_valid,
        tableware_supported=bool(dish_classes),
    )
    if table_geometry_valid:
        draw_tables(annotated, tracker)
        for (box, name), table_id in zip(dishes, tracker.tableware_locations):
            color = (235, 160, 255)
            owner = "?" if table_id is None else f"T{table_id}"
            cv2.rectangle(annotated, box[:2], box[2:], color, 1)
            draw_label(annotated, f"{name} {owner}", box[0], box[3] + 16, color)
    counts = draw_seats(annotated, tracker, now)
    notice = None if table_geometry_valid else "Tables: frame size changed, recalibrate (S)"
    display = draw_seat_summary(annotated, tracker, counts, len(chairs), notice)
    return display, len(people), counts


class CameraDetector:
    def __init__(self, model):
        self.model = model
        names = model.names
        ids = {name.strip().lower(): key for key, name in names.items()}
        self.person_class = ids.get("person")
        self.chair_class = ids.get("chair")
        if self.person_class is None:
            raise ValueError("YOLO weights must include the person class")
        self.dish_classes = {key: name for name, key in ids.items() if name in TABLEWARE_NAMES}
        self.raw_boxes = None
        model.add_callback("on_predict_postprocess_end", self.remember_detections)

    def remember_detections(self, predictor):
        # YOLO may omit detections without a track ID from the returned results.
        self.raw_boxes = predictor.results[0].boxes if predictor.results else None

    def track(self, frame, *, tables_enabled):
        classes = [self.person_class]
        if self.chair_class is not None:
            classes.append(self.chair_class)
        if tables_enabled:
            classes.extend(self.dish_classes)
        self.raw_boxes = None
        results = self.model.track(
            frame, imgsz=IMG_SIZE, persist=True, classes=classes, conf=BASE_TRACK_CONF,
            iou=TRACK_IOU, verbose=False,
        )
        return results[0].boxes if results else None


def open_control_panel(climate):
    cv2.namedWindow(PANEL_WINDOW)
    cv2.setMouseCallback(PANEL_WINDOW, handle_panel_click, climate)


def log_table_changes(log, tracker, previous, source_time, *, manual_id=None):
    if log is None:
        return
    for table_id, table in tracker.tables.items():
        current = (table.status, table.observation, table.released)
        old = previous.get(table_id)
        if old != current:
            event = {
                "seconds": round(source_time, 3),
                "table": table_id,
                "status": table.status,
                "observation": table.observation,
            }
            if table.released and (old is None or not old[2]):
                event["release"] = "manual" if table_id == manual_id else "automatic"
            print(json.dumps(event), file=log, flush=True)
            previous[table_id] = current


def run_camera(model, fall_monitor, seats_file, *, video=None, headless=False, table_log=None, mosaic=None):
    if mosaic is None:
        mosaic = FaceMosaic()
    climate = ClimateControl()
    cap = cv2.VideoCapture(0 if video is None else str(video))
    try:
        if not cap.isOpened():
            raise RuntimeError("找不到攝影機畫面或無法開啟影片。")
        fps = cap.get(cv2.CAP_PROP_FPS) if video is not None else None
        if video is not None and (not math.isfinite(fps) or fps <= 0):
            raise RuntimeError("影片缺少有效的 FPS。")
        if video is None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not headless:
            open_control_panel(climate)

        detector = CameraDetector(model)
        calibration = load_calibration(seats_file)
        tracker = calibration.make_tracker()
        paused = False
        show_panel = not headless
        show_skeleton = not headless
        last_display = None
        frame = None
        people_count, counts, fall_status = 0, Counter(), "Safety: OK"
        last_panel = draw_virtual_panel(climate, people_count, counts, fall_status, tracker)
        seat_now = 0.0
        source_time = 0.0
        start_time = time.monotonic()
        prev_time = None
        previous_tick = None
        smoothed_dt = None
        signal_lost_at = None
        frame_number = 0
        previous_tables = {}
        release_input = None
        release_message = None

        while cap.isOpened():
            if not paused:
                ok, incoming = cap.read()
                if not ok:
                    if video is not None:
                        break
                    tick = time.monotonic()
                    if signal_lost_at is None:
                        signal_lost_at = tick
                        tracker.interrupt_tables()
                        fall_monitor.interrupt()
                        last_panel = draw_virtual_panel(climate, people_count, counts, fall_status, tracker)
                        log_table_changes(table_log, tracker, previous_tables, tick - start_time)
                        prev_time = None
                    if tick - signal_lost_at >= 3.0:
                        raise RuntimeError("攝影機畫面中斷。")
                else:
                    signal_lost_at = None
                    frame = incoming
                    tick = time.monotonic()
                    source_time = frame_number / fps if video is not None else tick - start_time
                    if prev_time is None:
                        smoothed_dt = None
                    elif tick > previous_tick:
                        elapsed = tick - previous_tick
                        smoothed_dt = elapsed if smoothed_dt is None else 0.85 * smoothed_dt + 0.15 * elapsed
                    previous_tick = tick
                    frame_number += 1
                    dt = 0.0 if prev_time is None else source_time - prev_time
                    prev_time = source_time
                    if dt > MAX_FRAME_GAP_SEC:
                        tracker.interrupt_tables()
                        dt = 0.0
                    seat_now += dt
                    height, width = frame.shape[:2]
                    valid_size = calibration.frame_size in (None, (width, height))
                    valid_geometry = valid_size and all(
                        box[2] <= width and box[3] <= height for box in calibration.tables.values()
                    )
                    boxes = detector.track(frame, tables_enabled=bool(tracker.tables) and valid_geometry)
                    last_display, people_count, counts = annotate_frame(
                        frame, boxes, tracker, seat_now, fall_monitor=fall_monitor, source_time=source_time,
                        raw_boxes=detector.raw_boxes, person_class=detector.person_class,
                        chair_class=detector.chair_class, dish_classes=detector.dish_classes,
                        table_geometry_valid=valid_geometry,
                        observations_valid=detector.raw_boxes is not None,
                        show_skeleton=show_skeleton, mosaic=mosaic,
                    )
                    log_table_changes(table_log, tracker, previous_tables, source_time)

                    climate.update(people_count, seat_now, dt)
                    camera_view = last_display[SUMMARY_HEIGHT:]
                    draw_ac_hud_on_frame(camera_view, climate)
                    draw_people_hud_on_frame(camera_view, people_count)
                    fps_text = f"{1 / smoothed_dt:.1f}" if smoothed_dt else "--"
                    accelerator = "GPU" if model.device.type == "cuda" else "CPU"
                    draw_label(last_display, f"{accelerator} | FPS {fps_text}", width - 165, 24, (145, 255, 175))

                    fall_status = "Safety: OK"
                    alert = fall_monitor.finish_frame()
                    if alert is not None:
                        alert_text, probability, _ = alert
                        fall_status = f"ALERT: {alert_text}"
                        draw_fall_alert_banner(camera_view, f"{alert_text} {probability:.1%}")
                        if video is None:
                            fall_monitor.notify_if_due(alert, time.time())

                    last_panel = draw_virtual_panel(climate, people_count, counts, fall_status, tracker)

            if headless:
                continue
            if last_display is not None:
                status_x = max(0, last_display.shape[1] - 165)
                cv2.rectangle(last_display, (status_x, 31), (last_display.shape[1], 53), (20, 24, 30), -1)
                draw_label(last_display, mosaic.status, status_x, 46, (145, 255, 175))
                show_frame = last_display
                notice = None
                if signal_lost_at is not None:
                    notice = "Camera signal lost | Tables unavailable"
                elif paused:
                    notice = "Paused | Tables unavailable"
                elif release_input is not None:
                    notice = f"Release table T{release_input or '_'} | Enter: confirm | Esc: cancel"
                elif release_message is not None and time.monotonic() < release_message[0]:
                    notice = release_message[1]
                if notice is not None:
                    show_frame = last_display.copy()
                    draw_table_notice(show_frame, notice)
                cv2.imshow(CAMERA_WINDOW, show_frame)
            if show_panel:
                cv2.imshow(PANEL_WINDOW, last_panel)

            key = cv2.waitKey(20 if paused or signal_lost_at is not None else 1) & 0xFF
            if release_input is not None:
                if ord("0") <= key <= ord("9") and len(release_input) < 9:
                    release_input += chr(key)
                elif key in (8, 127):
                    release_input = release_input[:-1]
                elif key == 27:
                    release_input = None
                elif key == 13 and release_input:
                    table_id = int(release_input)
                    release_input = None
                    success = tracker.release_table(table_id)
                    message = f"T{table_id} released" if success else f"T{table_id} release blocked"
                    release_message = (time.monotonic() + 2.0, message)
                    if success:
                        log_table_changes(table_log, tracker, previous_tables, source_time, manual_id=table_id)
                elif key in (ord("q"), ord("Q")):
                    break
                continue
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("p"), ord("P")):
                paused = not paused
                tracker.interrupt_tables()
                fall_monitor.interrupt()
                last_panel = draw_virtual_panel(climate, people_count, counts, fall_status, tracker)
                log_table_changes(table_log, tracker, previous_tables, source_time)
                prev_time = None
            elif key in (ord("k"), ord("K")):
                show_skeleton = not show_skeleton
            elif key in (ord("m"), ord("M")):
                # Protect the frozen preview too, without advancing any tracking clocks.
                if not mosaic.enabled and last_display is not None:
                    blank = last_display.copy()
                    blank[SUMMARY_HEIGHT:] = 0
                    cv2.imshow(CAMERA_WINDOW, blank)
                    cv2.waitKey(1)
                mosaic.toggle(frame)
                if last_display is not None:
                    mosaic.cover(last_display[SUMMARY_HEIGHT:])
            elif key in (ord("v"), ord("V")):
                show_panel = not show_panel
                if show_panel:
                    open_control_panel(climate)
                else:
                    cv2.destroyWindow(PANEL_WINDOW)
            elif key in (ord("s"), ord("S")) and frame is not None and signal_lost_at is None:
                tracker.interrupt_tables()
                fall_monitor.interrupt()
                prev_time = None
                calibration_frame = frame.copy()
                mosaic.cover(calibration_frame)
                updated = select_seats_interactive(calibration_frame, seats_file)
                if updated != calibration:
                    calibration = updated
                    tracker = calibration.make_tracker()
                    previous_tables.clear()
            elif key in (ord("r"), ord("R")) and tracker.tables and not paused and signal_lost_at is None:
                release_input = ""
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()


def prefer_legacy_file(path: Path) -> Path:
    legacy_path = LEGACY_DIR / path.name
    return legacy_path if legacy_path.is_file() else path


def main():
    parser = argparse.ArgumentParser(description="Run seat and table detection on a camera or fixed-camera video.")
    parser.add_argument("--mosaic", action="store_true", help="Pixelate detected faces from the first frame.")
    parser.add_argument("--face-weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to the face detector.")
    parser.add_argument("--video", type=Path, help="Replay a constant-frame-rate video instead of using the camera.")
    parser.add_argument("--seats", type=Path, default=prefer_legacy_file(SEATS_FILE), help="Calibration JSON path.")
    parser.add_argument("--table-log", type=Path, help="Write table state changes to a new JSONL file.")
    parser.add_argument("--fall-log", type=Path, help="Compare fusion and five-frame decisions in a new JSONL file.")
    parser.add_argument("--pose-size", type=int, choices=(416, 640), default=416,
                        help="Pose inference size. Use 640 for distant people.")
    parser.add_argument("--headless", action="store_true", help="Replay a video without opening GUI windows.")
    parser.add_argument("--model2-weights", type=Path, default=MODEL2_WEIGHTS_PATH,
                        help="Path to the fusion classifier weights.")
    args = parser.parse_args()
    if args.mosaic and not args.face_weights.is_file():
        parser.error(f"找不到人臉權重 {args.face_weights}。請依 README 下載或使用 --face-weights。")
    if args.headless and args.video is None:
        parser.error("--headless requires --video")
    if not args.model2_weights.is_file():
        parser.error(f"找不到融合模型權重 {args.model2_weights}。請依 README 取得 model2，或用 --model2-weights 指定路徑。")
    comparison = args.fall_log.open("x", encoding="utf-8") if args.fall_log else nullcontext()
    with comparison as fall_log:
        run_detection(args, fall_log)


def run_detection(args, fall_log):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"運算裝置 GPU｜{torch.cuda.get_device_name(device)}")
    elif torch.version.cuda is None:
        print("運算裝置 CPU｜目前為 CPU 版 PyTorch。若有 NVIDIA 顯卡，請參考 README 的 GPU 加速設定。")
    else:
        print("運算裝置 CPU｜無法使用 CUDA，請確認 NVIDIA 驅動程式與顯卡狀態。")

    mosaic = FaceMosaic(args.face_weights, enabled=args.mosaic, device=device)
    model = YOLO(prefer_legacy_file(MODEL_PATH))
    pose_model = YOLO(prefer_legacy_file(POSE_MODEL_PATH))
    classifier = PoseCoGClassifier(args.model2_weights, device)
    fall_monitor = FusionFallMonitor(pose_model, classifier, device,
                                     pose_size=args.pose_size, comparison_log=fall_log)
    log = args.table_log.open("x", encoding="utf-8") if args.table_log else nullcontext()
    with log as table_log:
        run_camera(model, fall_monitor, args.seats, video=args.video, headless=args.headless,
                   table_log=table_log, mosaic=mosaic)


if __name__ == "__main__":
    main()
