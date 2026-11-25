import unittest

from seat_tracking import SeatTracker


LEFT = (10, 50, 90, 150)
RIGHT = (75, 50, 155, 150)
AT_LEFT = (25, 0, 75, 150)
AT_RIGHT = (90, 0, 140, 150)
IN_AISLE = (180, 0, 220, 150)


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
        tracker.update({7: AT_LEFT}, [LEFT, RIGHT], 0)
        tracker.update({7: AT_LEFT}, [RIGHT, LEFT], 2)
        for t in range(3, 24):
            tracker.update({7: AT_LEFT}, [RIGHT], t)
        self.assertEqual(set(tracker.seats), {1, 2})
        self.assertEqual((tracker.seats[1].box, tracker.seats[1].visit.seconds), (LEFT, 23))
        self.assertEqual(tracker.seats[2].status, "OPEN")
        tracker.update({}, [], 24)
        tracker.update({}, [], 33)
        self.assertFalse(tracker.seats)


class RestaurantFrameTests(unittest.TestCase):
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
        for t in (0, 2):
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


if __name__ == "__main__":
    unittest.main()
