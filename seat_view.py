"""OpenCV 主畫面、座位資訊和冷氣控制面板。"""

import math
import time
from collections import Counter

import cv2
import numpy as np

from seat_tracking import AWAY_GRACE_SEC


SUMMARY_HEIGHT = 84
BTN_MODE = (20, 235, 175, 280)
BTN_TEMP_DOWN = (190, 235, 270, 280)
BTN_TEMP_UP = (285, 235, 365, 280)

# YOLO11-Pose 的 COCO 17 點順序，顏色採用 OpenCV 的 BGR 格式。
SKELETON_PARTS = (
    ((95, 245, 130), ((5, 6), (5, 11), (6, 12), (11, 12))),
    ((255, 220, 60), ((5, 7), (7, 9), (11, 13), (13, 15))),
    ((60, 165, 255), ((6, 8), (8, 10), (12, 14), (14, 16))),
    ((240, 235, 210), ((0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6))),
)


def draw_skeleton(frame, keypoints):
    """只連接同一人本幀中可見的關節，避免遮擋時畫出錯誤連線。"""
    height, width = frame.shape[:2]
    points = {}
    for index, (x, y, confidence) in enumerate(keypoints):
        if 0.45 <= confidence <= 1 and 0 < x < width and 0 < y < height:
            points[index] = (int(x), int(y))

    thickness = max(2, round(min(width, height) / 300))
    outline = (32, 28, 22)
    for color, edges in SKELETON_PARTS:
        for a, b in edges:
            if a in points and b in points:
                cv2.line(frame, points[a], points[b], outline, thickness + 2, cv2.LINE_AA)
                cv2.line(frame, points[a], points[b], color, thickness, cv2.LINE_AA)
    for index, point in points.items():
        radius = thickness if index < 5 else thickness + 1
        cv2.circle(frame, point, radius + 1, outline, -1, cv2.LINE_AA)
        cv2.circle(frame, point, radius, (245, 250, 255), -1, cv2.LINE_AA)


def _button_contains(button, x, y):
    x1, y1, x2, y2 = button
    return x1 <= x <= x2 and y1 <= y <= y2


def handle_panel_click(event, x, y, flags, climate):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if _button_contains(BTN_MODE, x, y):
        climate.toggle_mode()
    elif _button_contains(BTN_TEMP_DOWN, x, y):
        climate.adjust_target(-0.5)
    elif _button_contains(BTN_TEMP_UP, x, y):
        climate.adjust_target(0.5)


def draw_label(frame, label, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(label, font, 0.50, 1)
    x = max(0, min(x, frame.shape[1] - width - 6))
    y = max(height + 3, min(y, frame.shape[0] - baseline - 2))
    cv2.rectangle(frame, (x, y - height - 3), (x + width + 5, y + baseline), (24, 26, 29), -1)
    cv2.putText(frame, label, (x + 2, y), font, 0.50, color, 1, cv2.LINE_AA)


def duration_text(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

def draw_ac_hud_on_frame(frame, climate):
    """在主畫面右上角繪製高對比冷氣溫度模擬框"""
    w = frame.shape[1]
    box_w, box_h = 250, 105
    x1 = w - box_w - 12
    y1 = 12
    x2 = w - 12
    y2 = y1 + box_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)

    temp_color = (80, 255, 120) if climate.target_temp >= 28.0 else (255, 220, 0)

    cv2.putText(
        frame,
        f"AC SET: {climate.target_temp:.1f} C",
        (x1 + 12, y1 + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        temp_color,
        2,
    )
    cv2.putText(
        frame,
        f"Room Temp: {climate.current_temp:.1f} C",
        (x1 + 12, y1 + 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
    )
    cv2.putText(
        frame,
        f"[{climate.mode}] {climate.eco_hint()}",
        (x1 + 12, y1 + 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (140, 240, 180),
        1,
    )


def draw_people_hud_on_frame(frame, people_count: int):
    """在主畫面左下角繪製醒目的當前人數大字框框"""
    h = frame.shape[0]
    box_w, box_h = 235, 86
    x1 = 12
    y2 = h - 12
    y1 = y2 - box_h
    x2 = x1 + box_w

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    if people_count <= 0:
        border_color = (160, 160, 160)
        num_color = (200, 200, 200)
    elif people_count == 1:
        border_color = (80, 255, 120)
        num_color = (80, 255, 120)
    else:
        border_color = (0, 200, 255)
        num_color = (0, 220, 255)

    cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 3)

    cv2.putText(
        frame,
        "CURRENT PEOPLE",
        (x1 + 14, y1 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
    )
    cv2.putText(
        frame,
        f"{people_count} PERSON" if people_count <= 1 else f"{people_count} PEOPLE",
        (x1 + 14, y1 + 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        num_color,
        3,
    )


def draw_fall_alert_banner(frame, alert_text: str):
    """當偵測到有人跌倒時，觸發全螢幕重大警示（紅色警戒光暈 + 閃爍粗框 + 中央超大警告看板）"""
    h, w, _ = frame.shape
    flash_on = int(time.time() * 6) % 2 == 0  # 每秒閃爍 3 次

    # 1. 全螢幕紅色警戒濾鏡
    red_tint = np.full_like(frame, (0, 0, 220))
    alpha = 0.28 if flash_on else 0.14
    cv2.addWeighted(red_tint, alpha, frame, 1.0 - alpha, 0, frame)

    # 2. 畫面四週超粗閃爍警戒外框
    border_color = (0, 0, 255) if flash_on else (255, 255, 255)
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border_color, 14)

    # 3. 畫面正中央超大重大警示看板
    box_w = min(w - 30, 580)
    box_h = 125
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h

    cv2.rectangle(frame, (x1, y1), (x2, y2), (15, 15, 190), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 5)

    title = "!! DANGER: FALL DETECTED !!"
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.05, 3)
    cv2.putText(
        frame,
        title,
        ((w - tw) // 2, y1 + 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (255, 255, 255),
        3,
    )

    sub_text = f"TARGET: {alert_text}"
    (sw, _), _ = cv2.getTextSize(sub_text, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
    cv2.putText(
        frame,
        sub_text,
        ((w - sw) // 2, y1 + 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (0, 255, 255),
        2,
    )


def draw_virtual_panel(climate, people_count: int, counts: Counter, fall_status: str, tracker=None):
    tables = tracker.tables if tracker is not None else {}
    panel = np.zeros((320 + 24 * len(tables), 385, 3), dtype=np.uint8)
    is_alert = "ALERT" in fall_status
    flash_on = int(time.time() * 6) % 2 == 0
    panel[:] = (20, 20, 140) if (is_alert and flash_on) else (28, 30, 34)

    mode_color = (0, 220, 120) if climate.mode == "AUTO" else (0, 180, 255)
    cv2.putText(
        panel,
        "VIRTUAL AC & SAFETY PANEL",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        f"MODE: {climate.mode}",
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        mode_color,
        2,
    )
    cv2.putText(
        panel,
        f"People: {people_count} | Seats open: {counts['OPEN']} | "
        f"BUSY: {counts['BUSY']} | AWAY: {counts['AWAY']}",
        (20, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (215, 215, 215),
        1,
    )
    cv2.putText(
        panel,
        f"Target Temp: {climate.target_temp:.1f} C",
        (20, 142),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        f"Sim Room:    {climate.current_temp:.1f} C",
        (20, 176),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (180, 220, 255),
        2,
    )

    safety_color = (0, 255, 255) if is_alert else (140, 230, 140)
    cv2.putText(
        panel,
        f"{climate.eco_hint()} | {fall_status}",
        (20, 212),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        safety_color,
        2 if is_alert else 1,
    )

    for box, text, bg in [
        (BTN_MODE, "AUTO / MAN", (65, 75, 85)),
        (BTN_TEMP_DOWN, "-0.5 C", (80, 55, 55)),
        (BTN_TEMP_UP, "+0.5 C", (55, 80, 55)),
    ]:
        bx1, by1, bx2, by2 = box
        cv2.rectangle(panel, (bx1, by1), (bx2, by2), bg, -1)
        cv2.rectangle(panel, (bx1, by1), (bx2, by2), (200, 200, 200), 1)
        cv2.putText(
            panel,
            text,
            (bx1 + 10, by1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
        )

    for y, (table_id, table) in enumerate(tables.items()):
        draw_label(panel, table_label(table_id, table), 20, 318 + 24 * y, table_color(table))
    return panel


def draw_seats(frame, tracker, now):
    counts = Counter()
    colors = {"OPEN": (0, 255, 0), "BUSY": (0, 180, 255), "AWAY": (0, 255, 255)}
    for seat_id, seat in tracker.seats.items():
        status = seat.status
        counts[status] += 1
        label = f"S{seat_id} {status}"
        if seat.visit is not None:
            label += f" P#{seat.visit.person_id} {duration_text(seat.visit.seconds)}"
            if status == "AWAY":
                remaining = math.ceil(AWAY_GRACE_SEC - (now - seat.visit.last_seen))
                label += f" ({remaining}s)"
        x1, y1, x2, y2 = seat.box
        color = colors[status]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        draw_label(frame, label, x1, y2 - 5, color)
    return counts


def table_color(table):
    return {
        "READY": (80, 255, 100),
        "IN USE": (0, 180, 255),
        "HELD": (0, 230, 255),
        "CLEARING": (0, 230, 255),
        "CHECK": (110, 145, 255),
    }[table.status]


def table_label(table_id, table):
    return f"T{table_id} {table.status} | {table.observation}"


def draw_tables(frame, tracker):
    for table_id, table in tracker.tables.items():
        x1, y1, x2, y2 = table.box
        color = table_color(table)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        draw_label(frame, table_label(table_id, table), x1, y1 - 5, color)


def draw_seat_summary(frame, tracker, counts, chair_count, table_notice=None):
    # 狀態列在影像上方，與影像內的冷氣框保留各自的空間。
    display = cv2.copyMakeBorder(frame, SUMMARY_HEIGHT, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 24, 30))
    mode = "FIXED" if tracker.fixed else "AUTO"
    cv2.putText(display, f"[{mode}] Seats: {len(tracker.seats)} | Chairs: {chair_count}",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(display, f"Seat timers | OPEN: {counts['OPEN']}  BUSY: {counts['BUSY']}  AWAY: {counts['AWAY']}",
                (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 230, 230), 1, cv2.LINE_AA)
    if table_notice is None:
        table_notice = "Tables: calibration required (S)"
        if tracker.tables:
            ready = sum(table.ready for table in tracker.tables.values())
            table_notice = f"Tables ready: {ready}/{len(tracker.tables)} | R: manual release"
    draw_table_notice(display, table_notice)
    return display


def draw_table_notice(display, notice):
    cv2.rectangle(display, (0, 54), (display.shape[1], SUMMARY_HEIGHT - 1), (20, 24, 30), -1)
    cv2.putText(display, notice, (12, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (145, 255, 175), 1, cv2.LINE_AA)
