import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from seat_tracking import SeatTracker

# ================= 模型與偵測微調參數（人與椅子分開調） =================
MODEL_PATH = Path(__file__).with_name("yolo11s.pt")
IMG_SIZE = 640

PERSON_CLASS_ID = 0
CHAIR_CLASS_ID = 56

PERSON_CONF = 0.45      # 人員門檻稍高，減少誤抓與 ID 亂跳
CHAIR_CONF = 0.28       # 椅子門檻稍低，減少被遮擋或桌面干擾時的漏抓
BASE_TRACK_CONF = min(PERSON_CONF, CHAIR_CONF)
TRACK_IOU = 0.50        # NMS 框重疊門檻

# 固定鏡頭的校正檔沿用原本的 JSON 座標格式。
SEATS_FILE = Path("seats.json")

# ================= 虛擬面板與溫度調控參數 =================
BASE_TEMP = 26.0
ONE_PERSON_TEMP = 23.5   # 1 個人時降低溫度
TEMP_COOLDOWN_SEC = 3.0  # 自動調溫冷卻秒數，避免人數閃爍頻繁跳動

panel_state = {
    "mode": "AUTO",           # "AUTO" 或 "MANUAL"
    "target_temp": BASE_TEMP,
    "current_temp": 26.5,     # 模擬目前室溫
    "last_auto_update": 0.0,
}

# 虛擬面板按鈕座標 (x1, y1, x2, y2)
BTN_MODE = (20, 235, 175, 280)
BTN_TEMP_DOWN = (190, 235, 270, 280)
BTN_TEMP_UP = (285, 235, 365, 280)


def load_saved_seats():
    if SEATS_FILE.exists():
        try:
            with open(SEATS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return [tuple(map(int, b)) for b in data]
        except Exception:
            return []
    return []


def save_seats(seats):
    with open(SEATS_FILE, "w", encoding="utf-8") as f:
        json.dump([list(map(int, b)) for b in seats], f, ensure_ascii=False, indent=2)


def select_seats_interactive(frame):
    """按 's' 進入固定座位框選模式：滑鼠拖曳框座位，Enter 存檔，C 清除，Esc 取消"""
    temp_seats = load_saved_seats()
    drawing = False
    start_pt = None
    curr_pt = None
    win_name = "Select Seats (Drag: add, ENTER: save, C: clear, ESC: cancel)"

    def on_mouse(event, x, y, flags, param):
        nonlocal drawing, start_pt, curr_pt, temp_seats
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start_pt = (x, y)
            curr_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            curr_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drawing:
            drawing = False
            x1, y1 = start_pt
            x2, y2 = x, y
            if abs(x2 - x1) > 15 and abs(y2 - y1) > 15:
                temp_seats.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
            start_pt = None
            curr_pt = None

    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        canvas = frame.copy()
        for idx, (x1, y1, x2, y2) in enumerate(temp_seats, start=1):
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 200, 0), 2)
            cv2.putText(
                canvas,
                f"Seat {idx}",
                (x1, max(y1 - 6, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 200, 0),
                2,
            )

        if drawing and start_pt and curr_pt:
            cv2.rectangle(canvas, start_pt, curr_pt, (0, 255, 255), 2)

        cv2.putText(
            canvas,
            "Drag to add seats | ENTER: Save | C: Clear | ESC: Cancel",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )
        cv2.imshow(win_name, canvas)

        k = cv2.waitKey(20) & 0xFF
        if k in (13, 32):
            save_seats(temp_seats)
            cv2.destroyWindow(win_name)
            return temp_seats
        elif k == ord("c"):
            temp_seats = []
        elif k == 27:
            cv2.destroyWindow(win_name)
            return load_saved_seats()


def compute_auto_temp(people_count: int) -> float:
    """依人數計算目標溫度：1 人時降低溫度"""
    if people_count <= 0:
        return 28.0
    elif people_count == 1:
        return ONE_PERSON_TEMP
    elif people_count <= 3:
        return 25.0
    else:
        return 24.0


def update_virtual_climate(people_count: int, now: float, dt: float):
    if panel_state["mode"] == "AUTO":
        if now - panel_state["last_auto_update"] >= TEMP_COOLDOWN_SEC:
            panel_state["target_temp"] = compute_auto_temp(people_count)
            panel_state["last_auto_update"] = now

    diff = panel_state["target_temp"] - panel_state["current_temp"]
    panel_state["current_temp"] += diff * min(1.0, max(0.0, dt) * 0.25)


def handle_panel_click(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    x1, y1, x2, y2 = BTN_MODE
    if x1 <= x <= x2 and y1 <= y <= y2:
        panel_state["mode"] = "MANUAL" if panel_state["mode"] == "AUTO" else "AUTO"
        panel_state["last_auto_update"] = 0.0
        return

    x1, y1, x2, y2 = BTN_TEMP_DOWN
    if x1 <= x <= x2 and y1 <= y <= y2:
        panel_state["mode"] = "MANUAL"
        panel_state["target_temp"] = round(max(16.0, panel_state["target_temp"] - 0.5), 1)
        return

    x1, y1, x2, y2 = BTN_TEMP_UP
    if x1 <= x <= x2 and y1 <= y <= y2:
        panel_state["mode"] = "MANUAL"
        panel_state["target_temp"] = round(min(32.0, panel_state["target_temp"] + 0.5), 1)


def draw_virtual_panel(people_count: int, open_count: int, busy_count: int, away_count: int):
    panel = np.zeros((320, 385, 3), dtype=np.uint8)
    panel[:] = (28, 30, 34)

    mode_color = (0, 220, 120) if panel_state["mode"] == "AUTO" else (0, 180, 255)
    cv2.putText(
        panel,
        "VIRTUAL CONTROL PANEL",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        f"MODE: {panel_state['mode']}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        mode_color,
        2,
    )
    cv2.putText(
        panel,
        f"People: {people_count} | OPEN: {open_count} | BUSY: {busy_count} | AWAY: {away_count}",
        (20, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (215, 215, 215),
        1,
    )
    cv2.putText(
        panel,
        f"Target Temp: {panel_state['target_temp']:.1f} C",
        (20, 152),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        f"Sim Room:    {panel_state['current_temp']:.1f} C",
        (20, 188),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (180, 220, 255),
        2,
    )

    hint = "1 Person -> Cool Down" if people_count == 1 and panel_state["mode"] == "AUTO" else "Auto by People Count"
    cv2.putText(
        panel,
        hint,
        (20, 216),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (140, 230, 140),
        1,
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

    return panel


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


def annotate_frame(frame, boxes, tracker, now):
    annotated = frame.copy()
    people_count = 0
    tracked_people = {}
    chairs = []
    if boxes is not None:
        classes = boxes.cls.int().tolist()
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(classes)
        for cls, coords, score, person_id in zip(classes, boxes.xyxy.int().tolist(), boxes.conf.tolist(), ids):
            box = tuple(coords)
            if cls == PERSON_CLASS_ID and score >= PERSON_CONF:
                people_count += 1
                label = "Person"
                if person_id is not None:
                    tracked_people[person_id] = box
                    label = f"P#{person_id}"
                cv2.rectangle(annotated, box[:2], box[2:], (255, 180, 0), 2)
                draw_label(annotated, label, box[0], box[1] - 3, (255, 220, 100))
            elif cls == CHAIR_CLASS_ID and score >= CHAIR_CONF:
                chairs.append(box)
                if tracker.fixed:
                    cv2.rectangle(annotated, box[:2], box[2:], (200, 120, 255), 1)

    tracker.update(tracked_people, chairs, now)
    counts = Counter(seat.status for seat in tracker.seats.values())
    colors = {"OPEN": (100, 220, 100), "BUSY": (0, 175, 255), "AWAY": (0, 230, 255)}
    for seat_id, seat in tracker.seats.items():
        color = colors[seat.status]
        label = f"S{seat_id} {seat.status}"
        if seat.visit:
            label += f" P#{seat.visit.person_id} {duration_text(seat.visit.seconds)}"
        x1, y1, x2, y2 = seat.box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        draw_label(annotated, label, x1, y2 - 5, color)

    mode = "FIXED" if tracker.fixed else "AUTO"
    display = cv2.copyMakeBorder(annotated, 60, 0, 0, 0, cv2.BORDER_CONSTANT, value=(28, 30, 34))
    cv2.putText(display, f"People: {people_count}     Seated: {counts['BUSY']}/{len(tracker.seats)}",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (250, 250, 250), 2, cv2.LINE_AA)
    cv2.putText(display, f"{mode}   Open: {counts['OPEN']}   Away: {counts['AWAY']}",
                (12, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 210, 210), 1, cv2.LINE_AA)
    return display, people_count, counts


def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(0)
    window = "Restaurant Seats | S: seats   P: pause   V: climate   Q: quit"
    try:
        if not cap.isOpened():
            print("找不到鏡頭，請確認攝影機是否已連接或被其他程式佔用。")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cv2.namedWindow(window)
        fixed_seats = load_saved_seats()
        tracker = SeatTracker(fixed_seats)
        paused = False
        show_climate = False
        last_display = None

        def on_click(event, x, y, flags, param):
            if show_climate and last_display is not None:
                handle_panel_click(event, x - last_display.shape[1], y, flags, param)

        cv2.setMouseCallback(window, on_click)
        now = 0.0
        prev_tick = time.monotonic()
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    print("無法讀取鏡頭畫面。")
                    break
                tick = time.monotonic()
                dt = tick - prev_tick
                prev_tick = tick
                now += dt
                result = model.track(frame, imgsz=IMG_SIZE, persist=True,
                                     classes=[PERSON_CLASS_ID, CHAIR_CLASS_ID],
                                     conf=BASE_TRACK_CONF, iou=TRACK_IOU, verbose=False)[0]
                last_display, people_count, counts = annotate_frame(frame, result.boxes, tracker, now)
                update_virtual_climate(people_count, now, dt)

            display = last_display
            if paused:
                display = display.copy()
                draw_label(display, "PAUSED", display.shape[1] - 80, 26, (0, 200, 255))
            if show_climate:
                panel = draw_virtual_panel(people_count, counts["OPEN"], counts["BUSY"], counts["AWAY"])
                height = max(display.shape[0], panel.shape[0])
                canvas = np.full((height, display.shape[1] + panel.shape[1], 3), 28, dtype=np.uint8)
                canvas[:display.shape[0], :display.shape[1]] = display
                canvas[:panel.shape[0], display.shape[1]:] = panel
                display = canvas
            cv2.imshow(window, display)
            key = cv2.waitKey(20 if paused else 1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                paused = not paused
                prev_tick = time.monotonic()
            elif key == ord("v"):
                show_climate = not show_climate
            elif key == ord("s"):
                edit_started = time.monotonic()
                updated = select_seats_interactive(frame)
                prev_tick += time.monotonic() - edit_started
                if updated != fixed_seats:
                    fixed_seats = updated
                    tracker = SeatTracker(fixed_seats)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
