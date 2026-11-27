import json
import math
import os
import time
from collections import deque
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

# ================= 模型與偵測微調參數（人與椅子分開調） =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "yolo11s.pt")
FALL_WEIGHTS_PATH = os.path.join(BASE_DIR, "fall_classifier.pth")
IMG_SIZE = 640

PERSON_CLASS_ID = 0
CHAIR_CLASS_ID = 56

PERSON_CONF = 0.45      # 人員門檻稍高，減少誤抓與 ID 亂跳
CHAIR_CONF = 0.28       # 椅子門檻稍低，減少被遮擋或桌面干擾時的漏抓
BASE_TRACK_CONF = min(PERSON_CONF, CHAIR_CONF)
TRACK_IOU = 0.50        # NMS 框重疊門檻

# ================= 餐廳找位與防誤判微調參數 =================
SEATS_FILE = os.path.join(BASE_DIR, "seats.json")
SEAT_PAD_RATIO = 0.18   # 椅框外擴比例（人坐著時身體會超出椅面）
AWAY_GRACE_SEC = 10.0   # 離開幾秒內算「短暫離開/取餐中」，超過才算真正「空位(OPEN)」

# ================= 情境式省電冷氣溫控參數 =================
EMPTY_TEMP = 29.0        # 0 人（無人待機省電模式）
ONE_PERSON_TEMP = 28.0   # 1 人（單人省電模式：28 度）
TWO_PLUS_TEMP = 26.0     # 2 人及以上（多人舒適模式：26 度）
BASE_TEMP = EMPTY_TEMP
TEMP_COOLDOWN_SEC = 2.0  # 自動調溫冷卻秒數，避免人數閃爍頻繁跳動

# ================= 跌倒偵測與警報參數 =================
FALL_PROB_THRESH = 0.35       # ResNet18 跌倒信心度門檻（調降以提高靈敏度）
FALL_ANGLE_DEG = 42.0         # 身體外框傾角門檻
EXTREME_FALL_ANGLE = 58.0     # 框框明顯變橫向長方形時的強制觸發傾角
FALL_ALERT_COOLDOWN = 4.0

panel_state = {
    "mode": "AUTO",           # "AUTO" 或 "MANUAL"
    "target_temp": BASE_TEMP,
    "current_temp": 28.5,     # 模擬目前室溫
    "last_auto_update": 0.0,
}

# 虛擬面板按鈕座標 (x1, y1, x2, y2)
BTN_MODE = (20, 235, 175, 280)
BTN_TEMP_DOWN = (190, 235, 270, 280)
BTN_TEMP_UP = (285, 235, 365, 280)


# ================= 跌倒分類模型載入與判斷函式 =================
def load_fall_classifier(weights_path: str, device: torch.device):
    if not os.path.exists(weights_path):
        print(f"[警告] 找不到跌倒權重檔: {weights_path}，將僅啟動找位與溫控功能。")
        return None, []
    ckpt = torch.load(weights_path, map_location=device)
    class_names = ckpt.get("class_names", ["fall", "normal"])
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names


def match_person_track(tracks: dict, cx: float, cy: float, max_dist: float = 140.0):
    best_id = None
    best_dist = max_dist
    for tid, tdata in tracks.items():
        if len(tdata["history"]) == 0:
            continue
        _, _, _, _, prev_cx, prev_cy, _ = tdata["history"][-1]
        dist = math.hypot(cx - prev_cx, cy - prev_cy)
        if dist < best_dist:
            best_dist = dist
            best_id = tid
    return best_id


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
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[🚨 跌倒通報] {ts} | 狀態: {event_type} | 信心度: {score:.2f} | 傾角: {angle_deg:.1f}°")
    try:
        import winsound
        winsound.Beep(1200, 350)
    except Exception:
        pass


# ================= 座位與幾何計算函式 =================
def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def intersection_area(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def expand_box(box, pad_ratio=0.18):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    px = int(w * pad_ratio)
    py = int(h * pad_ratio)
    return (x1 - px, y1 - py, x2 + px, y2 + py)


def is_person_on_seat(person_box, seat_box):
    """判斷人是否坐在椅子上：看中心點是否在擴充椅框內，或重疊比例是否達標"""
    px1, py1, px2, py2 = person_box
    cx = (px1 + px2) // 2
    cy = (py1 + py2) // 2

    expanded = expand_box(seat_box, pad_ratio=SEAT_PAD_RATIO)
    ex1, ey1, ex2, ey2 = expanded

    inter = intersection_area(person_box, expanded)
    p_area = max(box_area(person_box), 1)
    s_area = max(box_area(expanded), 1)

    center_inside = (ex1 <= cx <= ex2) and (ey1 <= cy <= ey2)
    return center_inside or (inter / s_area >= 0.18) or (inter / p_area >= 0.20)


def load_saved_seats():
    if os.path.exists(SEATS_FILE):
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


def get_eco_hint(people_count: int) -> str:
    if panel_state["mode"] == "MANUAL":
        return "Manual Mode"
    elif people_count <= 0:
        return "0P -> Eco Standby"
    elif people_count == 1:
        return "1P -> Eco Saving"
    else:
        return f"{people_count}P -> Comfort Cool"


def draw_ac_hud_on_frame(frame, people_count: int):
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
        f"[{panel_state['mode']}] {get_eco_hint(people_count)}",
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
    box_h = 155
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

    footer = "EMERGENCY ALERT SENT TO STAFF!"
    (fw_txt, _), _ = cv2.getTextSize(footer, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    cv2.putText(
        frame,
        footer,
        ((w - fw_txt) // 2, y1 + 136),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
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
        f"{get_eco_hint(people_count)} | {fall_status}",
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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"啟動中... 運算裝置: {device}")

    model = YOLO(MODEL_PATH)
    fall_classifier, fall_classes = load_fall_classifier(FALL_WEIGHTS_PATH, device)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    panel_win = "Virtual Control Panel"
    cv2.namedWindow(panel_win)
    cv2.setMouseCallback(panel_win, handle_panel_click)

    paused = False
    last_display = None
    last_raw_frame = None
    last_panel = draw_virtual_panel(0, 0, 0, 0, "Safety: OK")

    fixed_seats = load_saved_seats()
    seat_last_occupied = {}
    chair_last_occupied = {}

    fall_tracks = {}
    next_fall_tid = 1
    fall_streak = 0
    last_fall_alert_time = 0.0

    prev_time = time.time()

    while cap.isOpened():
        now = time.time()
        dt = now - prev_time
        prev_time = now

        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("找不到攝影機畫面")
                break

            fh, fw, _ = frame.shape
            last_raw_frame = frame.copy()
            annotated = frame.copy()

            results = model.track(
                frame,
                imgsz=IMG_SIZE,
                persist=True,
                classes=[PERSON_CLASS_ID, CHAIR_CLASS_ID],
                conf=BASE_TRACK_CONF,
                iou=TRACK_IOU,
                verbose=False,
            )

            person_boxes = []
            chair_boxes = []
            triggered_fall_event = None
            triggered_fall_score = 0.0
            triggered_fall_angle = 0.0

            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                cls_list = boxes.cls.int().tolist()
                xyxy_list = boxes.xyxy.int().tolist()
                conf_list = boxes.conf.tolist()
                id_list = boxes.id.int().tolist() if boxes.id is not None else [None] * len(cls_list)

                for cls_id, box, track_id, score in zip(cls_list, xyxy_list, id_list, conf_list):
                    x1, y1, x2, y2 = box
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(fw, x2), min(fh, y2)

                    if cls_id == PERSON_CLASS_ID and score >= PERSON_CONF:
                        person_boxes.append((x1, y1, x2, y2))

                        bw = max(1, x2 - x1)
                        bh = max(1, y2 - y1)
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0
                        aspect_wh = bw / bh

                        ftid = track_id if track_id is not None else match_person_track(fall_tracks, cx, cy)
                        if ftid is None:
                            ftid = next_fall_tid
                            next_fall_tid += 1
                        if ftid not in fall_tracks:
                            fall_tracks[ftid] = {"history": deque(maxlen=8)}
                        fall_tracks[ftid]["history"].append((x1, y1, x2, y2, cx, cy, aspect_wh))

                        p_color = (255, 180, 0)
                        p_label = f"P#{ftid} ({score:.2f})"

                        if fall_classifier is not None:
                            crop = frame[y1:y2, x1:x2]
                            if crop.size > 0:
                                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                                tensor = preprocess(Image.fromarray(rgb)).unsqueeze(0).to(device)
                                with torch.no_grad():
                                    probs = torch.softmax(fall_classifier(tensor), dim=1)[0]

                                fall_prob = 0.0
                                for idx, cname in enumerate(fall_classes):
                                    if "fall" in cname.lower():
                                        fall_prob = max(fall_prob, float(probs[idx].item()))

                                event, f_score, angle_deg = classify_fall_direction(
                                    fall_tracks[ftid]["history"], fall_prob, alert_angle_deg=FALL_ANGLE_DEG
                                )
                                if event:
                                    p_color = (0, 0, 255)
                                    p_label = f"P#{ftid} {event} ({f_score:.2f})"
                                    triggered_fall_event = f"P#{ftid} {event}"
                                    triggered_fall_score = f_score
                                    triggered_fall_angle = angle_deg
                                else:
                                    p_label = f"P#{ftid} OK | {angle_deg:.0f}deg"

                        cv2.rectangle(annotated, (x1, y1), (x2, y2), p_color, 3 if p_color == (0, 0, 255) else 2)
                        cv2.putText(
                            annotated,
                            p_label,
                            (x1, max(y1 - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            p_color,
                            2,
                        )

                    elif cls_id == CHAIR_CLASS_ID and score >= CHAIR_CONF:
                        chair_boxes.append((x1, y1, x2, y2))

            if triggered_fall_event:
                fall_streak += 1
                if fall_streak >= 2 and (now - last_fall_alert_time) > FALL_ALERT_COOLDOWN:
                    trigger_fall_alert(triggered_fall_event, triggered_fall_score, triggered_fall_angle)
                    last_fall_alert_time = now
            else:
                fall_streak = 0

            has_fixed = len(fixed_seats) > 0
            for c_idx, (cx1, cy1, cx2, cy2) in enumerate(chair_boxes, start=1):
                det_color = (200, 120, 255) if has_fixed else (0, 255, 0)
                det_thick = 1 if has_fixed else 2
                cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), det_color, det_thick)
                if has_fixed:
                    cv2.putText(
                        annotated,
                        f"Chair {c_idx}",
                        (cx1, min(cy2 + 16, annotated.shape[0] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        det_color,
                        1,
                    )

            people_count = len(person_boxes)
            open_count = 0
            away_count = 0
            busy_count = 0

            target_seats = fixed_seats if has_fixed else chair_boxes
            occ_memory = seat_last_occupied if has_fixed else chair_last_occupied
            seat_prefix = "Seat" if has_fixed else "Chair"

            total_seats = len(target_seats)
            for idx, s_box in enumerate(target_seats, start=1):
                x1, y1, x2, y2 = s_box
                has_person = any(is_person_on_seat(p_box, s_box) for p_box in person_boxes)

                if has_person:
                    occ_memory[idx] = now
                    busy_count += 1
                    color = (0, 180, 255)
                    label = f"{seat_prefix} {idx}: BUSY"
                else:
                    last_occ = occ_memory.get(idx)
                    elapsed_empty = (now - last_occ) if last_occ is not None else AWAY_GRACE_SEC + 1

                    if elapsed_empty < AWAY_GRACE_SEC:
                        away_count += 1
                        color = (0, 255, 255)
                        rem = int(AWAY_GRACE_SEC - elapsed_empty) + 1
                        label = f"{seat_prefix} {idx}: AWAY ({rem}s)"
                    else:
                        open_count += 1
                        color = (0, 255, 0)
                        label = f"{seat_prefix} {idx}: OPEN"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(y1 - 6, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            update_virtual_climate(people_count, now, dt)
            fall_status_str = f"ALERT: {triggered_fall_event}" if fall_streak >= 2 else "Safety: OK"
            last_panel = draw_virtual_panel(people_count, open_count, busy_count, away_count, fall_status_str)

            # 左上角座位狀態深色底框
            cv2.rectangle(annotated, (8, 8), (365, 66), (20, 24, 30), -1)
            mode_tag = "FIXED" if has_fixed else "AUTO"
            cv2.putText(
                annotated,
                f"[{mode_tag}] OPEN:{open_count}/{total_seats} BUSY:{busy_count} AWAY:{away_count}",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0) if open_count > 0 else (0, 120, 255),
                2,
            )
            cv2.putText(
                annotated,
                f"Seats: {total_seats} | Chairs: {len(chair_boxes)}",
                (14, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
            )

            # 右上角冷氣溫度顯示面板
            draw_ac_hud_on_frame(annotated, people_count)
            # 左下角醒目人數顯示框
            draw_people_hud_on_frame(annotated, people_count)

            # 重大跌倒警示（全螢幕紅色光暈 + 閃爍粗框 + 中央超大警告視窗）
            if fall_streak >= 2 and triggered_fall_event:
                draw_fall_alert_banner(annotated, triggered_fall_event)

            last_display = annotated.copy()

        if last_display is not None:
            show_frame = last_display.copy()
            if paused:
                cv2.putText(
                    show_frame,
                    "PAUSED (Press 'p' to resume)",
                    (15, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            cv2.imshow("Seat Finder + AC + Fall Alert ('s': seats, 'p': pause, 'q'/ESC: quit)", show_frame)

        cv2.imshow(panel_win, last_panel)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("p"), ord("P")):
            paused = not paused
        elif key in (ord("s"), ord("S")) and last_raw_frame is not None:
            fixed_seats = select_seats_interactive(last_raw_frame)
            seat_last_occupied.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
