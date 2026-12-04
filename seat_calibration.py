"""固定座位的載入、儲存和滑鼠框選。"""

import json
from pathlib import Path

import cv2


SEATS_FILE = Path(__file__).resolve().with_name("seats.json")


def load_saved_seats(seats_file=SEATS_FILE):
    try:
        with seats_file.open(encoding="utf-8") as file:
            data = json.load(file)
        return [tuple(map(int, box)) for box in data]
    except (OSError, ValueError, TypeError, OverflowError):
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
        nonlocal drawing, start_pt, curr_pt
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
    try:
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
                return temp_seats
            elif k == ord("c"):
                temp_seats.clear()
            elif k == 27:
                return load_saved_seats(seats_file)
    finally:
        cv2.destroyWindow(win_name)
