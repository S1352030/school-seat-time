"""固定鏡頭下，將人物追蹤 ID 配對到座位並累計本次入座時間。"""

from dataclasses import dataclass

from scipy.optimize import linear_sum_assignment


Box = tuple[int, int, int, int]
SIT_CONFIRM_SEC = 2.0
AWAY_GRACE_SEC = 10.0
TABLEWARE_CONFIRM_SEC = 2.0
TABLE_APPROACH_SEC = 1.0
TABLE_CLEAR_SEC = 5.0
TABLE_REVIEW_SEC = 300.0
MAX_FRAME_GAP_SEC = 2.0
CHAIR_CONFIRM_SEC = 0.4
CHAIR_CONFIRM_FRAMES = 3
CHAIR_MAX_GAP_SEC = 1.0
EMPTY_CHAIR_GRACE_SEC = 2.0


def intersection_area(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def chair_overlap(a, b, minimum=0.25):
    intersection = intersection_area(a, b)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    iou = intersection / union if union > 0 else 0.0
    return iou if iou >= minimum else 0.0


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
class ChairCandidate:
    box: Box
    since: float
    last_seen: float
    hits: int = 1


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


@dataclass
class DiningVisit:
    served: bool = False
    away_since: float | None = None
    dishes_since: float | None = None
    cleaning_seen: bool = False
    approach_since: float | None = None
    clear_since: float | None = None

    def interrupt(self):
        self.dishes_since = None
        self.cleaning_seen = False
        self.approach_since = None
        self.clear_since = None


@dataclass
class DiningTable:
    box: Box
    seat_ids: tuple[int, ...]
    visit: DiningVisit | None = None
    released: bool = False
    occupied: bool = False
    frame_valid: bool = False
    observable: bool = False
    clearance_blocked: bool = False
    observation: str = "Unknown"
    status: str = "CHECK"

    def release(self):
        self.visit = None
        self.released = True
        self.status = "READY"

    @property
    def ready(self):
        return self.status == "READY"

    def observe(self, now, *, occupied, possible_guest, frame_valid, supported,
                dishes, ambiguous, occluded, cleaner):
        self.occupied = occupied
        self.frame_valid = frame_valid
        self.clearance_blocked = possible_guest or bool(dishes) or occluded
        self.observable = frame_valid and supported and not ambiguous and not occluded
        if not frame_valid:
            self.observation = "Unknown"
        elif not supported:
            self.observation = "Unavailable"
        elif ambiguous:
            self.observation = "Uncertain"
        elif occluded:
            self.observation = f"Obscured / Dishes {dishes}" if dishes else "Obscured"
        elif dishes:
            self.observation = f"Dishes {dishes}"
        else:
            self.observation = "Clear"

        if occupied and self.visit is None:
            self.visit = DiningVisit()
            self.released = False
        if self.visit is None:
            self.status = "READY" if self.released and frame_valid and not self.clearance_blocked else "CHECK"
            return

        visit = self.visit
        if frame_valid and supported and dishes:
            if visit.dishes_since is None:
                visit.dishes_since = now
            if now - visit.dishes_since >= TABLEWARE_CONFIRM_SEC:
                visit.served = True
        else:
            visit.dishes_since = None

        if occupied or possible_guest:
            visit.away_since = None
            visit.cleaning_seen = False
            visit.approach_since = None
            visit.clear_since = None
            self.status = "IN USE" if occupied else "HELD"
            return

        if visit.away_since is None:
            visit.away_since = now
        self.status = "CHECK" if now - visit.away_since >= TABLE_REVIEW_SEC else "HELD"

        # 清桌線索須出現在確認上餐後、整桌離席期間，而且餐具仍可辨認。
        if not frame_valid or not supported or ambiguous or (occluded and not cleaner):
            visit.interrupt()
        elif cleaner:
            if visit.clear_since is not None:
                visit.interrupt()
            visit.clear_since = None
            if visit.approach_since is None and dishes and visit.served:
                visit.approach_since = now
            if visit.approach_since is not None and now - visit.approach_since >= TABLE_APPROACH_SEC:
                visit.cleaning_seen = True
        elif dishes:
            visit.cleaning_seen = False
            visit.approach_since = None
            visit.clear_since = None
        elif self.observable and visit.cleaning_seen:
            visit.approach_since = None
            if visit.clear_since is None:
                visit.clear_since = now
            self.status = "CLEARING"
            if now - visit.clear_since >= TABLE_CLEAR_SEC:
                self.release()
        else:
            visit.approach_since = None


class SeatTracker:
    def __init__(self, fixed_seats=(), *, table_boxes=None, seat_tables=()):
        self.fixed = bool(fixed_seats)
        self.seats = {i: Seat(box) for i, box in enumerate(fixed_seats, 1)}
        self.pending_chairs: list[ChairCandidate] = []
        self.next_id = len(self.seats) + 1
        table_boxes = table_boxes or {}
        self.tables = {}
        self.tableware_locations = []
        self.last_table_frame = None
        if (self.fixed and len(seat_tables) == len(self.seats)
                and set(seat_tables) == set(table_boxes) and None not in seat_tables):
            self.tables = {
                table_id: DiningTable(box, tuple(
                    i for i, assigned in enumerate(seat_tables, 1) if assigned == table_id
                ))
                for table_id, box in sorted(table_boxes.items())
            }

    def update_chairs(self, chairs, now):
        # 自動模式以位置維持椅號。椅子被坐著的人遮住時仍保留該座位。
        self.seats = {
            key: seat for key, seat in self.seats.items()
            if now - seat.chair_seen < EMPTY_CHAIR_GRACE_SEC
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
        # 先匹配既有座位，再處理新框。避免同一物件的大、小框各建立一席。
        new_boxes = []
        for col, box in enumerate(chairs):
            if col in matched:
                continue
            if any(chair_overlap(box, other) >= 0.45 for other in new_boxes):
                continue
            if any(chair_overlap(box, seat.box) >= 0.45 for seat in seats):
                continue
            new_boxes.append(box)

        # 候選框不計入座位或入座計時。漏一幀或兩次取樣相隔過久就重新確認。
        previous = [c for c in self.pending_chairs if 0 < now - c.last_seen <= CHAIR_MAX_GAP_SEC]
        scores = [[chair_overlap(c.box, box, minimum=0.50) for box in new_boxes] for c in previous]
        matches = {col: previous[row] for row, col in best_pairs(scores)}
        self.pending_chairs = []
        for col, box in enumerate(new_boxes):
            candidate = matches.get(col)
            if candidate is None:
                self.pending_chairs.append(ChairCandidate(box, now, now))
                continue
            candidate.last_seen = now
            candidate.hits += 1
            if candidate.hits < CHAIR_CONFIRM_FRAMES or now - candidate.since < CHAIR_CONFIRM_SEC:
                self.pending_chairs.append(candidate)
                continue
            self.seats[self.next_id] = Seat(box, chair_seen=now)
            self.next_id += 1

    def update(self, people: dict[int, Box], chairs: list[Box], now: float, *,
               visible_people=None, tableware=(), frame_valid=True, tableware_supported=True):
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

        if self.tables:
            if visible_people is None:
                visible_people = list(people.values())
            self.update_tables(now, visible_people, tableware, frame_valid, tableware_supported)

    def interrupt_tables(self):
        self.pending_chairs.clear()
        self.last_table_frame = None
        for table in self.tables.values():
            table.frame_valid = False
            table.observable = False
            table.observation = "Unknown"
            if table.visit:
                table.visit.interrupt()
            table.status = "IN USE" if table.occupied else "CHECK"

    def release_table(self, table_id):
        table = self.tables.get(table_id)
        if table is None or not table.frame_valid or table.occupied or table.clearance_blocked:
            return False
        table.release()
        return True

    def update_tables(self, now, people, tableware, frame_valid, supported):
        if not frame_valid or (
            self.last_table_frame is not None and now - self.last_table_frame > MAX_FRAME_GAP_SEC
        ):
            self.interrupt_tables()
        self.last_table_frame = now if frame_valid else None

        dish_counts = dict.fromkeys(self.tables, 0)
        ambiguous = set()
        self.tableware_locations = []
        for box in tableware:
            areas = {key: intersection_area(box, table.box) for key, table in self.tables.items()}
            matches = [key for key, area in areas.items() if area]
            table_id = None
            if len(matches) == 1 and areas[matches[0]] * 2 >= intersection_area(box, box):
                table_id = matches[0]
                dish_counts[table_id] += 1
            else:
                ambiguous.update(matches)
            self.tableware_locations.append(table_id)

        possible_seats = set()
        occluded = set()
        cleaning = set()
        obstructed = set()
        for box in people:
            near_seats = {key for key, seat in self.seats.items() if seat_score(box, seat.box)}
            possible_seats.update(near_seats)
            overlapping = {key for key, table in self.tables.items() if intersection_area(box, table.box)}
            occluded.update(overlapping)
            if len(overlapping) == 1 and not near_seats:
                cleaning.update(overlapping)
            else:
                obstructed.update(overlapping)

        for key, table in self.tables.items():
            table.observe(
                now,
                occupied=any(self.seats[seat_id].status == "BUSY" for seat_id in table.seat_ids),
                possible_guest=any(seat_id in possible_seats for seat_id in table.seat_ids),
                frame_valid=frame_valid,
                supported=supported,
                dishes=dish_counts[key],
                ambiguous=key in ambiguous,
                occluded=key in occluded,
                cleaner=key in cleaning and key not in obstructed,
            )
