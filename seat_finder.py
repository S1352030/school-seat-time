import json
import math
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from fall_alert import load_model, match_person_track, trigger_alert
from seat_tracking import AWAY_GRACE_SEC, SeatTracker


PROJECT_DIR = Path(__file__).resolve().parent
LEGACY_DIR = PROJECT_DIR / "整合版"
MODEL_PATH = PROJECT_DIR / "yolo11s.pt"
FALL_WEIGHTS_PATH = PROJECT_DIR / "fall_classifier.pth"
SEATS_FILE = PROJECT_DIR / "seats.json"
SUMMARY_HEIGHT = 60

IMG_SIZE = 640

PERSON_CLASS_ID = 0
CHAIR_CLASS_ID = 56

PERSON_CONF = 0.45      # 人員門檻稍高，減少誤抓與 ID 亂跳
CHAIR_CONF = 0.28       # 椅子門檻稍低，減少被遮擋或桌面干擾時的漏抓
BASE_TRACK_CONF = min(PERSON_CONF, CHAIR_CONF)
TRACK_IOU = 0.50        # NMS 框重疊門檻

# ================= 情境式省電冷氣溫控參數 =================
EMPTY_TEMP = 29.0        # 0 人（無人待機省電模式）
ONE_PERSON_TEMP = 28.0   # 1 人（單人省電模式：28 度）
TWO_PLUS_TEMP = 26.0     # 2 人及以上（多人舒適模式：26 度）
TEMP_CONFIRM_SEC = 2.0  # 同一溫度檔位持續偵測滿 2 秒才切換

# ================= 跌倒偵測與警報參數 =================
FALL_PROB_THRESH = 0.35       # ResNet18 跌倒信心度門檻（調降以提高靈敏度）
FALL_ANGLE_DEG = 42.0         # 身體外框傾角門檻
EXTREME_FALL_ANGLE = 58.0     # 框框明顯變橫向長方形時的強制觸發傾角
FALL_ALERT_COOLDOWN = 4.0

panel_state = {
    "mode": "AUTO",           # "AUTO" 或 "MANUAL"
    "target_temp": EMPTY_TEMP,
    "current_temp": 28.5,     # 模擬目前室溫
    "pending_target": None,
    "pending_since": 0.0,
}

# 虛擬面板按鈕座標 (x1, y1, x2, y2)
BTN_MODE = (20, 235, 175, 280)
BTN_TEMP_DOWN = (190, 235, 270, 280)
BTN_TEMP_UP = (285, 235, 365, 280)


def load_saved_seats(seats_file=SEATS_FILE):
    if seats_file.exists():
        try:
            with open(seats_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return [tuple(map(int, b)) for b in data]
        except Exception:
            return []
    return []


def save_seats(seats, seats_file=SEATS_FILE):
    with open(seats_file, "w", encoding="utf-8") as f:
        json.dump([list(map(int, b)) for b in seats], f, ensure_ascii=False, indent=2)


def select_seats_interactive(frame, seats_file=SEATS_FILE):
    """按 's' 進入固定座位框選模式：滑鼠拖曳框座位，Enter 存檔，C 清除，Esc 取消"""
    temp_seats = load_saved_seats(seats_file)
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
            save_seats(temp_seats, seats_file)
            cv2.destroyWindow(win_name)
            return temp_seats
        elif k == ord("c"):
            temp_seats = []
        elif k == 27:
            cv2.destroyWindow(win_name)
            return load_saved_seats(seats_file)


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


# ================= 跌倒分類模型載入與判斷函式 =================
def load_fall_classifier(weights_path: Path, device: torch.device):
    if not weights_path.is_file():
        print(f"[警告] 找不到跌倒權重檔: {weights_path}，將僅啟動找位與溫控功能。")
        return None, []
    return load_model(weights_path, device)


def classify_fall_direction(box_history: deque, fall_prob: float, alert_angle_deg: float = 42.0):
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

def trigger_fall_alert(event_type: str, score: float, angle_deg: float):
    trigger_alert(event_type, score, angle_deg)
    try:
        import winsound
        winsound.Beep(1200, 350)
    except Exception:
        pass


# ================= 情境式冷氣控制與畫面 HUD 繪製 =================
def compute_auto_temp(people_count: int) -> float:
    """情境式省電冷氣溫控：0人 29°C、1人 28°C、2人以上 26°C"""
    if people_count <= 0:
        return EMPTY_TEMP
    elif people_count == 1:
        return ONE_PERSON_TEMP
    else:
        return TWO_PLUS_TEMP


def update_virtual_climate(people_count: int, now: float, dt: float):
    if panel_state["mode"] == "AUTO":
        target = compute_auto_temp(people_count)
        if target == panel_state["target_temp"]:
            panel_state["pending_target"] = None
        elif target != panel_state["pending_target"]:
            panel_state["pending_target"] = target
            panel_state["pending_since"] = now
        elif now - panel_state["pending_since"] >= TEMP_CONFIRM_SEC:
            panel_state["target_temp"] = target
            panel_state["pending_target"] = None

    diff = panel_state["target_temp"] - panel_state["current_temp"]
    panel_state["current_temp"] += diff * min(1.0, max(0.0, dt) * 0.25)


def handle_panel_click(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    x1, y1, x2, y2 = BTN_MODE
    if x1 <= x <= x2 and y1 <= y <= y2:
        panel_state["mode"] = "MANUAL" if panel_state["mode"] == "AUTO" else "AUTO"
        panel_state["pending_target"] = None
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


def get_eco_hint() -> str:
    if panel_state["mode"] == "MANUAL":
        return "Manual Mode"
    target = panel_state["target_temp"]
    if target == EMPTY_TEMP:
        return "Eco Standby"
    if target == ONE_PERSON_TEMP:
        return "Eco Saving"
    if target == TWO_PLUS_TEMP:
        return "Comfort Cool"
    return "Checking Occupancy"


def draw_ac_hud_on_frame(frame):
    """在主畫面右上角繪製高對比冷氣溫度模擬框"""
    h, w, _ = frame.shape
    box_w, box_h = 250, 105
    x1 = w - box_w - 12
    y1 = 12
    x2 = w - 12
    y2 = y1 + box_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)

    temp_color = (80, 255, 120) if panel_state["target_temp"] >= 28.0 else (255, 220, 0)

    cv2.putText(
        frame,
        f"AC SET: {panel_state['target_temp']:.1f} C",
        (x1 + 12, y1 + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        temp_color,
        2,
    )
    cv2.putText(
        frame,
        f"Room Temp: {panel_state['current_temp']:.1f} C",
        (x1 + 12, y1 + 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
    )
    cv2.putText(
        frame,
        f"[{panel_state['mode']}] {get_eco_hint()}",
        (x1 + 12, y1 + 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (140, 240, 180),
        1,
    )


def draw_people_hud_on_frame(frame, people_count: int):
    """在主畫面左下角繪製醒目的當前人數大字框框"""
    h, w, _ = frame.shape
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


def draw_virtual_panel(people_count: int, open_count: int, busy_count: int, away_count: int, fall_status: str):
    panel = np.zeros((320, 385, 3), dtype=np.uint8)
    is_alert = "ALERT" in fall_status
    flash_on = int(time.time() * 6) % 2 == 0
    panel[:] = (20, 20, 140) if (is_alert and flash_on) else (28, 30, 34)

    mode_color = (0, 220, 120) if panel_state["mode"] == "AUTO" else (0, 180, 255)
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
        f"MODE: {panel_state['mode']}",
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        mode_color,
        2,
    )
    cv2.putText(
        panel,
        f"People: {people_count} | OPEN: {open_count} | BUSY: {busy_count} | AWAY: {away_count}",
        (20, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (215, 215, 215),
        1,
    )
    cv2.putText(
        panel,
        f"Target Temp: {panel_state['target_temp']:.1f} C",
        (20, 142),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        f"Sim Room:    {panel_state['current_temp']:.1f} C",
        (20, 176),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (180, 220, 255),
        2,
    )

    safety_color = (0, 255, 255) if is_alert else (140, 230, 140)
    cv2.putText(
        panel,
        f"{get_eco_hint()} | {fall_status}",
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


def draw_seat_summary(frame, tracker, counts, chair_count):
    # 狀態列在影像上方，與影像內的冷氣框保留各自的空間。
    display = cv2.copyMakeBorder(frame, SUMMARY_HEIGHT, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 24, 30))
    mode = "FIXED" if tracker.fixed else "AUTO"
    cv2.putText(display, f"[{mode}] Seats: {len(tracker.seats)} | Chairs: {chair_count}",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(display, f"OPEN: {counts['OPEN']}  BUSY: {counts['BUSY']}  AWAY: {counts['AWAY']}",
                (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 230, 230), 1, cv2.LINE_AA)
    return display


def annotate_frame(frame, boxes, tracker, now, person_style=None):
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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"啟動中... 運算裝置: {device}")

    legacy_model = LEGACY_DIR / MODEL_PATH.name
    legacy_fall = LEGACY_DIR / FALL_WEIGHTS_PATH.name
    legacy_seats = LEGACY_DIR / SEATS_FILE.name
    model = YOLO(legacy_model if legacy_model.is_file() else MODEL_PATH)
    fall_classifier, fall_classes = load_fall_classifier(
        legacy_fall if legacy_fall.is_file() else FALL_WEIGHTS_PATH, device,
    )
    seats_file = legacy_seats if legacy_seats.is_file() else SEATS_FILE
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    fall_tracks = {}
    next_fall_id = 1
    triggered_fall = None

    def assess_person(frame, box, track_id, confidence):
        nonlocal next_fall_id, triggered_fall

        color = (255, 180, 0)
        if fall_classifier is None:
            label = f"P#{track_id}" if track_id is not None else "Person"
            return color, f"{label} ({confidence:.2f})"

        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        aspect = (x2 - x1) / (y2 - y1)
        fall_id = track_id if track_id is not None else match_person_track(fall_tracks, cx, cy)
        if fall_id is None:
            fall_id = next_fall_id
            next_fall_id += 1
        if fall_id not in fall_tracks:
            fall_tracks[fall_id] = {"history": deque(maxlen=8)}
        history = fall_tracks[fall_id]["history"]
        history.append((*box, cx, cy, aspect))

        crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        tensor = preprocess(Image.fromarray(crop)).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(fall_classifier(tensor), dim=1)[0]
        fall_prob = max(
            (float(probs[idx].item()) for idx, name in enumerate(fall_classes) if "fall" in name.lower()),
            default=0.0,
        )
        event, score, angle = classify_fall_direction(history, fall_prob, alert_angle_deg=FALL_ANGLE_DEG)
        if event:
            alert_text = f"P#{fall_id} {event}"
            triggered_fall = (alert_text, score, angle)
            return (0, 0, 255), f"{alert_text} ({score:.2f})"
        return color, f"P#{fall_id} OK | {angle:.0f}deg"

    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            print("找不到攝影機，請確認攝影機是否已連接或被其他程式佔用。")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        window = "Seat Finder | S: seats   P: pause   V: controls   Q: quit"
        panel_window = "Virtual Control Panel"
        cv2.namedWindow(panel_window)
        cv2.setMouseCallback(panel_window, handle_panel_click)

        fixed_seats = load_saved_seats(seats_file)
        tracker = SeatTracker(fixed_seats)
        paused = False
        show_panel = True
        last_display = None
        last_panel = draw_virtual_panel(0, 0, 0, 0, "Safety: OK")
        fall_streak = 0
        last_fall_alert_time = 0.0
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

                results = model.track(
                    frame,
                    imgsz=IMG_SIZE,
                    persist=True,
                    classes=[PERSON_CLASS_ID, CHAIR_CLASS_ID],
                    conf=BASE_TRACK_CONF,
                    iou=TRACK_IOU,
                    verbose=False,
                )
                triggered_fall = None
                boxes = results[0].boxes if results else None
                last_display, people_count, counts = annotate_frame(frame, boxes, tracker, seat_now, assess_person)

                update_virtual_climate(people_count, seat_now, dt)
                camera_view = last_display[SUMMARY_HEIGHT:]
                draw_ac_hud_on_frame(camera_view)
                draw_people_hud_on_frame(camera_view, people_count)
                fall_status = "Safety: OK"
                fall_streak = fall_streak + 1 if triggered_fall else 0
                if fall_streak >= 2:
                    alert_text, score, angle = triggered_fall
                    fall_status = f"ALERT: {alert_text}"
                    draw_fall_alert_banner(camera_view, alert_text)
                    if now - last_fall_alert_time > FALL_ALERT_COOLDOWN:
                        trigger_fall_alert(alert_text, score, angle)
                        last_fall_alert_time = now

                last_panel = draw_virtual_panel(
                    people_count, counts["OPEN"], counts["BUSY"], counts["AWAY"], fall_status,
                )

            if last_display is not None:
                show_frame = last_display
                if paused:
                    show_frame = last_display.copy()
                    draw_label(show_frame, "PAUSED", show_frame.shape[1] - 75, 24, (0, 200, 255))
                cv2.imshow(window, show_frame)
            if show_panel:
                cv2.imshow(panel_window, last_panel)

            key = cv2.waitKey(20 if paused else 1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("p"), ord("P")):
                paused = not paused
                prev_time = time.monotonic()
            elif key in (ord("v"), ord("V")):
                show_panel = not show_panel
                if show_panel:
                    cv2.namedWindow(panel_window)
                    cv2.setMouseCallback(panel_window, handle_panel_click)
                else:
                    cv2.destroyWindow(panel_window)
            elif key in (ord("s"), ord("S")):
                edit_started = time.monotonic()
                updated = select_seats_interactive(frame, seats_file)
                prev_time += time.monotonic() - edit_started
                if updated != fixed_seats:
                    fixed_seats = updated
                    tracker = SeatTracker(fixed_seats)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
