import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from face_mosaic.privacy import FaceMosaic
from seat_finder import CAMERA_WINDOW, SUMMARY_HEIGHT, annotate_frame, run_camera
from seat_tracking import SeatTracker


def prediction(*boxes):
    return [SimpleNamespace(boxes=SimpleNamespace(xyxy=np.asarray(boxes)))]


class FaceMosaicTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(7).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        self.original = self.frame.copy()
        self.mosaic = FaceMosaic(Path(__file__))
        loader = patch("face_mosaic.privacy.YOLO")
        self.loader = loader.start()
        self.addCleanup(loader.stop)
        self.predict = self.loader.return_value.predict
        self.predict.return_value = prediction([100, 100, 160, 160], [617, 464, 640, 480])

    def test_lazy_toggle_shares_input_and_does_not_reuse_old_boxes(self):
        self.mosaic.update(self.frame)
        self.loader.assert_not_called()
        self.mosaic.toggle(self.frame)
        self.assertIs(self.predict.call_args.args[0], self.frame)
        self.assertEqual(self.mosaic.status, "Mosaic ON (2)")
        preview = self.frame.copy()
        self.mosaic.cover(preview)
        for x, y in [(105, 105), (635, 475), (97, 97)]:
            self.assertFalse(np.array_equal(preview[y, x], self.frame[y, x]))
        np.testing.assert_array_equal(preview[:80], self.frame[:80])
        self.predict.return_value = prediction()
        self.mosaic.update(self.frame)
        self.mosaic.cover(self.frame)
        self.assertEqual(self.mosaic.status, "Mosaic ON (0)")
        self.mosaic.toggle(self.frame)
        self.mosaic.update(self.frame)
        self.assertEqual(self.predict.call_count, 2)
        self.mosaic.toggle(self.frame)
        self.loader.assert_called_once()
        np.testing.assert_array_equal(self.frame, self.original)

    def test_detector_failure_never_displays_unprotected_pixels(self):
        self.predict.side_effect = RuntimeError("inference failed")
        with patch("builtins.print"):
            for mosaic in (self.mosaic, FaceMosaic("missing-face-weights.pt")):
                mosaic.toggle(self.frame)
                preview = self.frame.copy()
                mosaic.cover(preview)
                self.assertFalse(preview.any())
                self.assertEqual(mosaic.status, "Mosaic ERROR")
        np.testing.assert_array_equal(self.frame, self.original)

    def test_fall_detector_sees_raw_image_and_only_preview_is_masked(self):
        monitor = Mock()
        monitor.start_frame.return_value = {}
        self.mosaic.enabled = True
        display, _, _ = annotate_frame(self.frame, None, SeatTracker(), 0,
                                       fall_monitor=monitor, mosaic=self.mosaic)
        self.assertIs(monitor.start_frame.call_args.args[0], self.frame)
        self.assertIs(self.predict.call_args.args[0], self.frame)
        view = display[SUMMARY_HEIGHT:]
        self.assertFalse(np.array_equal(view[100:160, 100:160], self.frame[100:160, 100:160]))
        np.testing.assert_array_equal(self.frame, self.original)

    def test_paused_toggle_and_calibration_use_one_capture_and_one_prediction(self):
        cap = Mock()
        cap.read.return_value = (True, self.frame)
        monitor = Mock()
        monitor.start_frame.return_value = {}
        monitor.finish_frame.return_value = None
        model = Mock(names={0: "person"})
        model.track.return_value = []
        views = []

        def record(window, image):
            if window == CAMERA_WINDOW:
                views.append(image[SUMMARY_HEIGHT:].copy())

        with (patch("seat_finder.cv2.VideoCapture", return_value=cap) as capture,
              patch("seat_finder.open_control_panel"), patch("seat_finder.cv2.destroyAllWindows"),
              patch("seat_finder.cv2.imshow", side_effect=record),
              patch("seat_finder.cv2.waitKey", side_effect=[ord("p"), ord("m"), -1, ord("s"), ord("q")]),
              patch("seat_finder.select_seats_interactive") as calibrate):
            run_camera(model, monitor, Path("missing-seats.json"), mosaic=self.mosaic)
        capture.assert_called_once_with(0)
        cap.read.assert_called_once()
        cap.release.assert_called_once()
        self.predict.assert_called_once()
        model.track.assert_called_once()
        self.assertIs(model.track.call_args.args[0], self.frame)
        masked = calibrate.call_args.args[0]
        roi = np.s_[100:160, 100:160]
        self.assertFalse(np.array_equal(masked[roi], self.original[roi]))
        np.testing.assert_array_equal(views[-1][roi], masked[roi])
        np.testing.assert_array_equal(self.frame, self.original)
