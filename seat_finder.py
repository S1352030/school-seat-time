import json
import os
import time
import cv2
from ultralytics import YOLO

# ================= 模型與偵測微調參數（人與椅子分開調） =================
MODEL_PATH = "yolo11s.pt"
IMG_SIZE = 640

PERSON_CLASS_ID = 0
CHAIR_CLASS_ID = 56

# 人與椅子使用不同信心度門檻，避免全部共用同一個數值
PERSON_CONF = 0.45      # 人員門檻稍高，減少誤抓與 ID 亂跳
CHAIR_CONF = 0.28       # 椅子門檻稍低，減少被遮擋或桌面干擾時的漏抓
BASE_TRACK_CONF = min(PERSON_CONF, CHAIR_CONF)
TRACK_IOU = 0.50        # NMS 框重疊門檻

# ================= 餐廳找位與防誤判微調參數 =================
SEATS_FILE = "seats.json"
SEAT_PAD_RATIO = 0.18   # 椅框外擴比例（人坐著時身體會超出椅面）
AWAY_GRACE_SEC = 10.0   # 離開幾秒內算「短暫離開/取餐中」，超過才算真正「空位(OPEN)」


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


def main():
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    seen_ids = set()
    paused = False
    last_display = None
    last_raw_frame = None

    fixed_seats = load_saved_seats()
    seat_last_occupied = {}
    chair_last_occupied = {}

    while cap.isOpened():
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("找不到攝影機畫面")
                break

            last_raw_frame = frame.copy()
            annotated = frame.copy()
            now = time.time()

            # 先用較低的 BASE_TRACK_CONF 抓出候選框，再依「人 / 椅子」各自套用不同信心度門檻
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

                    # 類別 0：人員 -> 套用 PERSON_CONF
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

                    # 類別 56：椅子 -> 套用 CHAIR_CONF
                    elif cls_id == CHAIR_CLASS_ID and score >= CHAIR_CONF:
                        chair_boxes.append((x1, y1, x2, y2))

            open_count = 0
            away_count = 0
            busy_count = 0
            total_seats = 0

            # 若有框選固定座位，以固定座位為主；否則以偵測到的椅子算空位
            target_seats = fixed_seats if len(fixed_seats) > 0 else chair_boxes
            occ_memory = seat_last_occupied if len(fixed_seats) > 0 else chair_last_occupied
            seat_prefix = "Seat" if len(fixed_seats) > 0 else "Chair"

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

            mode_tag = "FIXED" if len(fixed_seats) > 0 else "AUTO"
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
                f"P_conf:{PERSON_CONF:.2f} C_conf:{CHAIR_CONF:.2f} | People:{len(person_boxes)} IDs:{len(seen_ids)}",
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