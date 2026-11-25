"""固定鏡頭下，將人物追蹤 ID 配對到座位並累計本次入座時間。"""

from dataclasses import dataclass

from scipy.optimize import linear_sum_assignment


Box = tuple[int, int, int, int]
SIT_CONFIRM_SEC = 2.0
AWAY_GRACE_SEC = 10.0


def chair_overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    iou = intersection / union if union > 0 else 0.0
    return iou if iou >= 0.25 else 0.0


def seat_score(person, seat):
    # 以人框下半部估計臀部位置，依椅框大小正規化以適應遠近座位。
    x1, y1, x2, y2 = seat
    if x2 <= x1 or y2 <= y1:
        return 0.0
    px = (person[0] + person[2]) / 2
    py = person[1] + 0.68 * (person[3] - person[1])
    dx = abs(px - (x1 + x2) / 2) / (x2 - x1)
    dy = abs(py - (y1 + y2) / 2) / (y2 - y1)
    if dx > 0.62 or dy > 0.68:
        return 0.0
    return 1.0 - 0.85 * dx - 0.55 * dy


def best_pairs(scores):
    """回傳互不重複的列、欄配對。零分代表此配對不合格。"""
    if not scores or not scores[0]:
        return []
    rows, cols = linear_sum_assignment(scores, maximize=True)
    return [(r, c) for r, c in zip(rows, cols) if scores[r][c] > 0]


@dataclass
class Visit:
    person_id: int
    last_seen: float
    seconds: float
    present: bool = True


@dataclass
class Seat:
    box: Box
    chair_seen: float = 0.0
    visit: Visit | None = None
    candidate_id: int | None = None
    candidate_since: float = 0.0

    @property
    def status(self):
        if self.visit is None:
            return "OPEN"
        return "BUSY" if self.visit.present else "AWAY"

    def observe(self, person_id, now):
        visit = self.visit
        if visit and now - visit.last_seen >= AWAY_GRACE_SEC:
            self.visit = visit = None

        if visit and visit.person_id == person_id:
            if visit.present:
                visit.seconds += now - visit.last_seen
            visit.last_seen = now
            visit.present = True
            self.candidate_id = None
            return

        if visit:
            visit.present = False
        if person_id != self.candidate_id:
            self.candidate_id = person_id
            self.candidate_since = now
        if person_id is not None and now - self.candidate_since >= SIT_CONFIRM_SEC:
            self.visit = Visit(person_id, now, now - self.candidate_since)
            self.candidate_id = None


class SeatTracker:
    def __init__(self, fixed_seats=()):
        self.fixed = bool(fixed_seats)
        self.seats = {i: Seat(box) for i, box in enumerate(fixed_seats, 1)}
        self.next_id = len(self.seats) + 1

    def update_chairs(self, chairs, now):
        # 自動模式以位置維持椅號。椅子被坐著的人遮住時仍保留該座位。
        self.seats = {
            key: seat for key, seat in self.seats.items()
            if now - seat.chair_seen < AWAY_GRACE_SEC
            or (seat.visit and now - seat.visit.last_seen < AWAY_GRACE_SEC)
            or seat.candidate_id is not None
        }
        seats = list(self.seats.values())
        scores = [[chair_overlap(seat.box, box) for box in chairs] for seat in seats]
        matched = set()
        for row, col in best_pairs(scores):
            seats[row].box = chairs[col]
            seats[row].chair_seen = now
            matched.add(col)
        for col, box in enumerate(chairs):
            if col not in matched:
                self.seats[self.next_id] = Seat(box, chair_seen=now)
                self.next_id += 1

    def update(self, people: dict[int, Box], chairs: list[Box], now: float):
        if not self.fixed:
            self.update_chairs(chairs, now)
        seats = list(self.seats.values())
        people_ids = list(people)
        scores = []
        for seat in seats:
            row = []
            for person_id in people_ids:
                score = seat_score(people[person_id], seat.box)
                if score and seat.visit and seat.visit.person_id == person_id:
                    score += 0.12  # 兩席交界稍微偏向原座位，避免偵測框抖動造成換位。
                row.append(score)
            scores.append(row)
        assignments = {r: people_ids[c] for r, c in best_pairs(scores)}
        for row, seat in enumerate(seats):
            seat.observe(assignments.get(row), now)

        # 換座確認後立即釋出舊座位，即使原座位仍在離席寬限內。
        seated = {seat.visit.person_id for seat in seats if seat.status == "BUSY"}
        for seat in seats:
            if seat.status == "AWAY" and seat.visit.person_id in seated:
                seat.visit = None
