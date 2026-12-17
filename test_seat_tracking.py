import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from seat_tracking import SeatTracker


LEFT = (10, 50, 90, 150)
RIGHT = (75, 50, 155, 150)
AT_LEFT = (25, 0, 75, 150)
AT_RIGHT = (90, 0, 140, 150)
IN_AISLE = (180, 0, 220, 150)
MAIN_TABLE = (10, 155, 155, 210)
NEXT_TABLE = (160, 155, 300, 210)
THIRD_SEAT = (200, 50, 270, 150)
BOWL = (25, 170, 50, 195)
NEXT_BOWL = (220, 170, 245, 195)
CLEANER = (25, 135, 65, 230)
NEXT_CLEANER = (195, 135, 255, 230)
OCCLUDER = (120, 145, 195, 220)


class RestaurantSeatTests(unittest.TestCase):
    def setUp(self):
        self.tracker = SeatTracker([LEFT, RIGHT])
        self.left, self.right = self.tracker.seats.values()

    def observe(self, now, people):
        self.tracker.update(people, [], now)

    def test_passerby_does_not_start_timer(self):
        self.observe(0, {7: AT_LEFT})
        self.observe(1, {7: IN_AISLE})
        self.observe(5, {7: AT_LEFT})
        self.assertEqual(self.left.status, "OPEN")
        self.observe(7, {7: AT_LEFT})
        self.assertEqual(self.left.visit.seconds, 2)

    def test_one_person_in_overlap_gets_only_one_seat(self):
        between = (57, 0, 107, 150)
        for t in (0, 2):
            self.observe(t, {7: between})
        self.assertCountEqual([self.left.status, self.right.status], ["BUSY", "OPEN"])

    def test_two_guests_match_nearest_seats_despite_reordered_detections(self):
        self.observe(0, {7: AT_LEFT, 8: AT_RIGHT})
        self.observe(3, {8: AT_RIGHT, 7: AT_LEFT})
        self.assertEqual((self.left.visit.person_id, self.right.visit.person_id), (7, 8))

    def test_missing_guest_pauses_timer_and_expires_at_grace_limit(self):
        for t in (0, 2, 5):
            self.observe(t, {7: AT_LEFT})
        self.observe(7, {})
        self.assertEqual((self.left.status, self.left.visit.seconds), ("AWAY", 5))
        self.observe(9, {7: AT_LEFT})
        self.observe(12, {7: AT_LEFT})
        self.assertEqual((self.left.status, self.left.visit.seconds), ("BUSY", 8))
        self.observe(22, {})
        self.assertEqual(self.left.status, "OPEN")
        for t in (24, 26):
            self.observe(t, {7: AT_LEFT})
        self.assertEqual(self.left.visit.seconds, 2)

    def test_next_guest_starts_their_own_visit(self):
        for t in (0, 5, 10):
            self.observe(t, {7: AT_LEFT})
        for t in (11, 13):
            self.observe(t, {8: AT_LEFT})
        self.assertEqual((self.left.visit.person_id, self.left.visit.seconds), (8, 2))

    def test_changing_seats_closes_previous_visit(self):
        for t in (0, 4):
            self.observe(t, {7: AT_LEFT})
        for t in (5, 7):
            self.observe(t, {7: AT_RIGHT})
        self.assertEqual(self.left.status, "OPEN")
        self.assertEqual((self.right.visit.person_id, self.right.visit.seconds), (7, 2))

    def test_automatic_chair_ids_survive_reordering_and_occlusion(self):
        tracker = SeatTracker()
        for t in (-0.5, -0.25):
            tracker.update({}, [LEFT, RIGHT], t)
        tracker.update({7: AT_LEFT}, [LEFT, RIGHT], 0)
        tracker.update({7: AT_LEFT}, [RIGHT, LEFT], 1)
        tracker.update({7: AT_LEFT}, [RIGHT, LEFT], 2)
        for t in range(3, 24):
            tracker.update({7: AT_LEFT}, [RIGHT], t)
        self.assertEqual(set(tracker.seats), {1, 2})
        self.assertEqual((tracker.seats[1].box, tracker.seats[1].visit.seconds), (LEFT, 23))
        self.assertEqual(tracker.seats[2].status, "OPEN")
        tracker.update({}, [], 24)
        tracker.update({}, [], 33)
        self.assertFalse(tracker.seats)

    def test_automatic_chairs_require_stable_observations(self):
        tracker = SeatTracker()
        for t, chairs in [(0, [LEFT]), (0.25, [LEFT]), (0.5, []),
                          (0.75, [LEFT]), (1, [LEFT]), (1.25, [RIGHT]),
                          (1.5, [RIGHT]), (3, [RIGHT]), (3.1, [RIGHT]), (3.2, [RIGHT])]:
            tracker.update({}, chairs, t)
            self.assertFalse(tracker.seats)
        tracker.update({}, [RIGHT], 3.5)
        self.assertEqual(tracker.seats[1].box, RIGHT)
        tracker.update({}, [], 4.5)
        self.assertIn(1, tracker.seats)
        tracker.update({}, [], 5.5)
        self.assertFalse(tracker.seats)

    def test_overlapping_boxes_do_not_create_a_second_seat(self):
        tracker = SeatTracker()
        wide = (10, 50, 165, 150)
        for t in range(6):
            tracker.update({}, [LEFT, wide], t)
        self.assertEqual(len(tracker.seats), 1)

    def test_interruption_resets_unconfirmed_chair(self):
        tracker = SeatTracker()
        for t in (0, 0.25):
            tracker.update({}, [LEFT], t)
        tracker.interrupt_tables()
        tracker.update({}, [LEFT], 0.5)
        self.assertFalse(tracker.seats)


class DiningTableTests(unittest.TestCase):
    def setUp(self):
        self.tracker = SeatTracker(
            [LEFT, RIGHT, THIRD_SEAT], table_boxes={1: MAIN_TABLE, 2: NEXT_TABLE},
            seat_tables=[1, 1, 2],
        )
        self.table = self.tracker.tables[1]

    def observe(self, seconds, people=None, *, dishes=(), others=(), valid=True):
        people = people or {}
        self.tracker.update(
            people, [], seconds, visible_people=[*people.values(), *others],
            tableware=dishes, frame_valid=valid,
        )

    def seat_guests(self, people=None, *, dishes=()):
        if people is None:
            people = {7: AT_LEFT}
        for seconds in range(5):
            self.observe(seconds, people, dishes=dishes)

    def start_cleaning(self):
        self.seat_guests(dishes=[BOWL])
        self.observe(5, dishes=[BOWL])
        self.observe(6, dishes=[BOWL], others=[CLEANER])
        self.observe(7, others=[CLEANER])

    def test_unserved_guest_away_six_minutes_is_held_and_can_return(self):
        self.seat_guests()
        first_visit = self.table.visit
        for seconds in range(5, 366):
            self.observe(seconds)
            self.assertFalse(self.table.ready)
        self.assertEqual((self.table.status, self.table.observation), ("CHECK", "Clear"))
        self.assertEqual(self.tracker.seats[1].status, "OPEN")
        for seconds in range(366, 369):
            self.observe(seconds, {8: AT_RIGHT})
        self.assertEqual(self.table.status, "IN USE")
        self.assertIs(self.table.visit, first_visit)
        self.assertFalse(self.table.visit.served)

    def test_served_then_cleared_only_releases_after_five_visible_seconds(self):
        self.start_cleaning()
        for seconds in range(8, 13):
            self.observe(seconds)
            self.assertEqual(self.table.status, "CLEARING")
        self.observe(13)
        self.assertEqual((self.table.status, self.table.observation), ("READY", "Clear"))
        self.assertIsNone(self.table.visit)

    def test_guest_at_same_table_prevents_release_even_after_dishes_disappear(self):
        self.seat_guests({7: AT_LEFT, 8: AT_RIGHT}, dishes=[BOWL])
        for seconds in range(5, 20):
            self.observe(seconds, {8: AT_RIGHT}, others=[CLEANER] if seconds <= 7 else [])
            self.assertEqual(self.table.status, "IN USE")
            self.assertFalse(self.tracker.release_table(1))

    def test_neighbor_cleaning_does_not_release_table_with_missing_bowl(self):
        other_guest = (210, 0, 260, 150)
        self.seat_guests({7: AT_LEFT, 8: other_guest}, dishes=[BOWL, NEXT_BOWL])
        self.observe(5, dishes=[NEXT_BOWL])
        self.observe(6, dishes=[NEXT_BOWL], others=[NEXT_CLEANER])
        self.observe(7, others=[NEXT_CLEANER])
        for seconds in range(8, 15):
            self.observe(seconds)
        self.assertEqual(self.table.status, "HELD")
        self.assertTrue(self.tracker.tables[2].ready)

    def test_ambiguous_dish_is_not_assigned_to_either_table(self):
        self.seat_guests(dishes=[BOWL])
        self.observe(5, dishes=[(140, 170, 175, 195)])
        self.assertEqual(self.tracker.tableware_locations, [None])
        self.assertEqual([table.observation for table in self.tracker.tables.values()],
                         ["Uncertain", "Uncertain"])

    def test_bowl_reappearance_cancels_clearance(self):
        self.start_cleaning()
        self.observe(8)
        self.observe(9, dishes=[BOWL])
        for seconds in range(10, 20):
            self.observe(seconds)
        self.assertEqual(self.table.status, "HELD")
        self.assertIsNone(self.table.visit.clear_since)

    def test_obstruction_gap_pause_or_missing_frame_interrupts_clearance(self):
        for interruption in ("obstruction", "gap", "pause", "missing"):
            with self.subTest(interruption=interruption):
                self.setUp()
                self.start_cleaning()
                self.observe(8)
                self.observe(9)
                if interruption == "obstruction":
                    self.observe(10, others=[OCCLUDER])
                    self.assertEqual(self.table.observation, "Obscured")
                elif interruption == "pause":
                    self.tracker.interrupt_tables()
                    self.assertFalse(self.tracker.release_table(1))
                elif interruption == "missing":
                    self.observe(10, valid=False)
                    self.assertFalse(self.tracker.release_table(1))
                else:
                    self.observe(13)
                for seconds in range(14 if interruption == "gap" else 11, 21):
                    self.observe(seconds)
                self.assertEqual(self.table.status, "HELD")
                self.assertTrue(self.table.visit.served)
                self.assertIsNone(self.table.visit.clear_since)

    def test_untracked_return_cancels_clearance_and_blocks_manual_release(self):
        self.start_cleaning()
        self.observe(8)
        self.observe(9, others=[AT_LEFT])
        self.assertFalse(self.tracker.release_table(1))
        for seconds in range(10, 18):
            self.observe(seconds)
        self.assertEqual(self.table.status, "HELD")

    def test_manual_release_and_new_party_reset_served_evidence(self):
        self.seat_guests(dishes=[BOWL])
        self.observe(5, dishes=[BOWL])
        self.assertFalse(self.tracker.release_table(1))
        self.observe(6)
        self.assertFalse(self.tracker.release_table(999))
        self.assertTrue(self.tracker.release_table(1))
        self.assertTrue(self.table.ready)
        for seconds in range(7, 10):
            self.observe(seconds, {11: AT_RIGHT})
        self.assertEqual(self.table.status, "IN USE")
        self.assertFalse(self.table.visit.served)
        self.observe(10)
        self.assertEqual(self.table.status, "HELD")


class CalibrationTests(unittest.TestCase):
    def test_legacy_calibration_loads_seats_and_accepts_table_upgrade(self):
        from seat_calibration import load_calibration, save_calibration

        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            path = Path(directory) / "seats.json"
            path.write_text("[[10,50,90,150],[75,50,155,150]]", encoding="utf-8")
            calibration = load_calibration(path)
            self.assertEqual(calibration.seats, [LEFT, RIGHT])
            self.assertTrue(calibration.make_tracker().fixed)
            self.assertFalse(calibration.make_tracker().tables)
            calibration.frame_size = (320, 240)
            calibration.tables[1] = MAIN_TABLE
            calibration.seat_tables[0] = 1
            self.assertFalse(calibration.make_tracker().tables)
            calibration.seat_tables[1] = 1
            save_calibration(calibration, path)
            upgraded = load_calibration(path)
            self.assertEqual(upgraded, calibration)
            self.assertEqual(upgraded.make_tracker().tables[1].seat_ids, (1, 2))


class RestaurantFrameTests(unittest.TestCase):
    def test_partial_fan_and_low_confidence_boxes_never_become_seats(self):
        import numpy as np
        import torch
        from ultralytics.engine.results import Boxes
        from seat_finder import annotate_frame

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        tracker = SeatTracker()
        # 截圖裡的兩個貼底框，另加低信心誤判與一張完整的椅子。
        chair = (20, 220, 160, 479)
        raw = Boxes(torch.tensor([
            [315, 366, 431, 479, 0.9, 56], [315, 366, 548, 478, 0.9, 56],
            [200, 90, 320, 240, 0.36, 56], [*chair, 0.8, 56],
        ]), frame.shape[:2])
        for t in (0, 0.25, 0.5, 1, 1.5):
            _, _, counts = annotate_frame(frame, None, tracker, t, raw_boxes=raw)
        self.assertEqual(counts["OPEN"], 1)
        self.assertEqual(tracker.seats[1].box, chair)

    def test_summary_counts_seated_and_standing_people_and_ignores_chairs(self):
        import numpy as np
        import torch
        from ultralytics.engine.results import Boxes
        from seat_finder import annotate_frame

        frame = np.zeros((200, 320, 3), dtype=np.uint8)
        tracker = SeatTracker()
        detections = torch.tensor([
            [*LEFT, 30, 0.90, 56], [*RIGHT, 31, 0.90, 56],
            [*AT_LEFT, 7, 0.95, 0], [*IN_AISLE, 8, 0.90, 0],
        ], dtype=torch.float32)
        boxes = Boxes(detections, frame.shape[:2])
        for t in (-0.5, -0.25, 0, 1, 2):
            display, people, counts = annotate_frame(frame, boxes, tracker, t)
        self.assertEqual((people, counts["BUSY"], counts["OPEN"]), (2, 1, 1))
        self.assertEqual(tracker.seats[1].visit.seconds, 2)
        self.assertGreater(display.shape[0], frame.shape[0])

        # 尚未獲配 ID 的人物仍算在當下人數中。
        untracked = Boxes(detections[2:3, [0, 1, 2, 3, 5, 6]], frame.shape[:2])
        _, people, counts = annotate_frame(frame, untracked, tracker, 3)
        self.assertEqual((people, counts["AWAY"]), (1, 1))
        _, people, counts = annotate_frame(frame, None, tracker, 4)
        self.assertEqual((people, counts["AWAY"]), (0, 1))

    def test_raw_tableware_with_no_tracking_id_reaches_calibrated_table(self):
        import numpy as np
        import torch
        from ultralytics.engine.results import Boxes
        from seat_finder import annotate_frame

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        tracker = SeatTracker([LEFT], table_boxes={1: MAIN_TABLE}, seat_tables=[1])
        tracks = Boxes(torch.tensor([[*AT_LEFT, 7, 0.95, 10]]), frame.shape[:2])
        raw = Boxes(torch.tensor([[*AT_LEFT, 0.95, 10], [*BOWL, 0.5, 99]]), frame.shape[:2])
        for seconds in range(5):
            _, people, counts = annotate_frame(
                frame, tracks, tracker, seconds, raw_boxes=raw, person_class=10,
                dish_classes={99: "bowl"},
            )
        table = tracker.tables[1]
        self.assertEqual((people, counts["BUSY"], table.observation), (1, 1, "Dishes 1"))
        self.assertTrue(table.visit.served)


if __name__ == "__main__":
    unittest.main()
