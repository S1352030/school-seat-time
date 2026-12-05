"""固定座位與桌面的載入、儲存和滑鼠框選。"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from seat_tracking import Box, SeatTracker


SEATS_FILE = Path(__file__).resolve().with_name("seats.json")


@dataclass
class Calibration:
    seats: list[Box] = field(default_factory=list)
    seat_tables: list[int | None] = field(default_factory=list)
    tables: dict[int, Box] = field(default_factory=dict)
    frame_size: tuple[int, int] | None = None

    def make_tracker(self):
        return SeatTracker(self.seats, table_boxes=self.tables, seat_tables=self.seat_tables)


def parse_box(values):
    x1, y1, x2, y2 = map(int, values)
    if x1 < 0 or y1 < 0 or x1 >= x2 or y1 >= y2:
        raise ValueError("Invalid calibration box")
    return x1, y1, x2, y2


def load_calibration(seats_file=SEATS_FILE):
    try:
        with seats_file.open(encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, list):
            return Calibration([parse_box(box) for box in data], [None] * len(data))
        seats = [parse_box(seat["box"]) for seat in data["seats"]]
        seat_tables = [seat.get("table") for seat in data["seats"]]
        tables = {int(key): parse_box(box) for key, box in data["tables"].items()}
        if any(key <= 0 for key in tables) or any(
            key is not None and (type(key) is not int or key <= 0) for key in seat_tables
        ):
            raise ValueError("Invalid table number")
        width, height = map(int, data["frame_size"])
        if width <= 0 or height <= 0:
            raise ValueError("Invalid frame size")
        return Calibration(seats, seat_tables, tables, (width, height))
    except (OSError, ValueError, TypeError, OverflowError, KeyError, AttributeError):
        return Calibration()


def load_saved_seats(seats_file=SEATS_FILE):
    return load_calibration(seats_file).seats


def save_calibration(calibration, seats_file=SEATS_FILE):
    data = {
        "seats": [
            {"box": box, "table": table_id}
            for box, table_id in zip(calibration.seats, calibration.seat_tables)
        ],
        "tables": calibration.tables,
        "frame_size": calibration.frame_size,
    }
    temp_file = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=seats_file.parent,
                                prefix=f".{seats_file.name}.", delete=False) as file:
            temp_file = Path(file.name)
            json.dump(data, file, ensure_ascii=False, indent=2)
        temp_file.replace(seats_file)
    finally:
        if temp_file is not None:
            temp_file.unlink(missing_ok=True)


def select_seats_interactive(frame, seats_file=SEATS_FILE):
    original = load_calibration(seats_file)
    height, width = frame.shape[:2]
    size = (width, height)
    if original.frame_size is not None and original.frame_size != size:
        current = Calibration(frame_size=size)
    else:
        current = Calibration(original.seats.copy(), original.seat_tables.copy(), original.tables.copy(), size)
    start = end = None
    mode = "SEAT"
    table_id = min(current.tables, default=1)
    win_name = "Seat and Table Calibration"

    def on_mouse(event, x, y, flags, param):
        nonlocal start, end
        x, y = max(0, min(x, width - 1)), max(0, min(y, height - 1))
        if event == cv2.EVENT_LBUTTONDOWN:
            start = end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and start is not None:
            end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and start is not None:
            x1, y1 = start
            start = end = None
            if abs(x - x1) <= 15 or abs(y - y1) <= 15:
                return
            box = (min(x, x1), min(y, y1), max(x, x1), max(y, y1))
            if mode == "TABLE":
                current.tables[table_id] = box
            else:
                current.seats.append(box)
                current.seat_tables.append(table_id if table_id in current.tables else None)
        elif event == cv2.EVENT_RBUTTONDOWN:
            matches = [
                (i, (x - (x1 + x2) / 2) ** 2 + (y - (y1 + y2) / 2) ** 2)
                for i, (x1, y1, x2, y2) in enumerate(current.seats)
                if x1 <= x <= x2 and y1 <= y <= y2
            ]
            if matches:
                seat_index, _ = min(matches, key=lambda match: match[1])
                current.seat_tables[seat_index] = table_id

    def label(canvas, message, x, y, color):
        cv2.putText(canvas, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (20, 20, 20), 3)
        cv2.putText(canvas, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1)

    cv2.namedWindow(win_name)
    try:
        cv2.setMouseCallback(win_name, on_mouse)
        while True:
            canvas = frame.copy()
            for key, box in current.tables.items():
                color = (80, 255, 100) if key == table_id else (255, 170, 80)
                cv2.rectangle(canvas, box[:2], box[2:], color, 2)
                label(canvas, f"T{key}", box[0], max(48, box[1] - 5), color)
            for i, (box, assigned) in enumerate(zip(current.seats, current.seat_tables), 1):
                color = (255, 200, 0)
                cv2.rectangle(canvas, box[:2], box[2:], color, 2)
                table_label = f"T{assigned}" if assigned is not None else "?"
                label(canvas, f"S{i} {table_label}", box[0], box[3] - 4, color)
            if start is not None:
                cv2.rectangle(canvas, start, end, (0, 255, 255), 2)
            label(canvas, f"{mode} | T{table_id} | S: seat  T: table  [ ]: table no.  Right-click: link seat",
                  8, 18, (255, 255, 255))
            label(canvas, "Drag to draw | Enter: save | X: delete table | C: clear all | Esc: cancel",
                  8, 36, (255, 255, 255))
            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 32):
                save_calibration(current, seats_file)
                return current
            if key in (ord("s"), ord("S")):
                mode = "SEAT"
            elif key in (ord("t"), ord("T")):
                mode = "TABLE"
            elif key == ord("["):
                table_id = max(1, table_id - 1)
            elif key == ord("]"):
                table_id += 1
            elif key in (ord("x"), ord("X")):
                current.tables.pop(table_id, None)
                current.seat_tables = [None if key == table_id else key for key in current.seat_tables]
            elif key in (ord("c"), ord("C")):
                current = Calibration(frame_size=size)
                table_id = 1
            elif key == 27 or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                return original
    finally:
        cv2.destroyWindow(win_name)
