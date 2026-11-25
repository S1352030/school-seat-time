import json
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO

# ================= 模型與偵測微調參數（人與椅子分開調） =================
MODEL_PATH = "yolo11s.pt"
IMG_SIZE = 640

PERSON_CLASS_ID = 0
CHAIR_CLASS_ID = 56

PERSON_CONF = 0.45      # 人員門檻稍高，減少誤抓與 ID 亂跳
CHAIR_CONF = 0.28       # 椅子門檻稍低，減少被遮擋或桌面干擾時的漏抓
BASE_TRACK_CONF = min(PERSON_CONF, CHAIR_CONF)
TRACK_IOU = 0.50        # NMS 框重疊門檻

# ================= 餐廳找位與防誤判微調參數 =================
SEATS_FILE = "seats.json"
SEAT_PAD_RATIO = 0.18   # 椅框外擴比例（人坐著時身體會超出椅面）
AWAY_GRACE_SEC = 10.0   # 離開幾秒內算「短暫離開/取餐中」，超過才算真正「空位(OPEN)」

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


def main():
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    panel_win = "Virtual Control Panel"
    cv2.namedWindow(panel_win)
    cv2.setMouseCallback(panel_win, handle_panel_click)

    seen_ids = set()
    paused = False
    last_display = None
    last_raw_frame = None
    last_panel = draw_virtual_panel(0, 0, 0, 0)

    fixed_seats = load_saved_seats()
    seat_last_occupied = {}
    chair_last_occupied = {}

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

            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                cls_list = boxes.cls.int().tolist()
                xyxy_list = boxes.xyxy.int().tolist()
                conf_list = boxes.conf.tolist()
                id_list = boxes.id.int().tolist() if boxes.id is not None else [None] * len(cls_list)

                for cls_id, box, track_id, score in zip(cls_list, xyxy_list, id_list, conf_list):
                    x1, y1, x2, y2 = box

                    # 類別 0：人員 -> 算人數並畫框
                    if cls_id == PERSON_CLASS_ID and score >= PERSON_CONF:
                        person_boxes.append((x1, y1, x2, y2))
                        if track_id is not None:
                            seen_ids.add(track_id)
                            p_label = f"P#{track_id} ({score:.2f})"
                        else:
                            p_label = f"Person ({score:.2f})"

                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 180, 0), 2)
                        cv2.putText(
                            annotated,
                            p_label,
                            (x1, max(y1 - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 220, 100),
                            2,
                        )

                    # 類別 56：椅子 -> 收集並把所有偵測到的椅子框起來
                    elif cls_id == CHAIR_CLASS_ID and score >= CHAIR_CONF:
                        chair_boxes.append((x1, y1, x2, y2))

            # 將偵測到的椅子框畫出來（若處於 FIXED 模式，用較細的粉紫色框標示偵測到的椅子，避免與座位狀態框混淆）
            has_fixed = len(fixed_seats) > 0
            for c_idx, (cx1, cy1, cx2, cy2) in enumerate(chair_boxes, start=1):
                det_color = (200, 120, 255) if has_fixed else (0, 255, 0)
                det_thick = 1 if has_fixed else 2
                cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), det_color, det_thick)
                if has_fixed:
                    cv2.putText(
                        annotated,
                        f"Chair {c_idx} ({score:.2f})" if False else f"Chair {c_idx}",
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
                    color = (0, 180, 255)  # 橘色：有人坐
                    label = f"{seat_prefix} {idx}: BUSY"
                else:
                    last_occ = occ_memory.get(idx)
                    elapsed_empty = (now - last_occ) if last_occ is not None else AWAY_GRACE_SEC + 1

                    if elapsed_empty < AWAY_GRACE_SEC:
                        away_count += 1
                        color = (0, 255, 255)  # 黃色：短暫離開/取餐緩衝
                        rem = int(AWAY_GRACE_SEC - elapsed_empty) + 1
                        label = f"{seat_prefix} {idx}: AWAY ({rem}s)"
                    else:
                        open_count += 1
                        color = (0, 255, 0)  # 綠色：可入座空位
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
            last_panel = draw_virtual_panel(people_count, open_count, busy_count, away_count)

            mode_tag = "FIXED" if has_fixed else "AUTO"
            cv2.putText(
                annotated,
                f"[{mode_tag}] OPEN: {open_count}/{total_seats} | BUSY: {busy_count} | AWAY: {away_count}",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0) if open_count > 0 else (0, 0, 255),
                2,
            )
            cv2.putText(
                annotated,
                f"People:{people_count} Chairs:{len(chair_boxes)} | Target:{panel_state['target_temp']:.1f}C",
                (12, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
            )

            last_display = annotated.copy()

        if last_display is not None:
            show_frame = last_display.copy()
            if paused:
                cv2.putText(
                    show_frame,
                    "PAUSED (Press 'p' to resume)",
                    (15, 88),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            cv2.imshow("Seat Finder ('s': seats, 'p': pause, 'q': quit)", show_frame)

        cv2.imshow(panel_win, last_panel)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            paused = not paused
        elif key == ord("s") and last_raw_frame is not None:
            fixed_seats = select_seats_interactive(last_raw_frame)
            seat_last_occupied.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()