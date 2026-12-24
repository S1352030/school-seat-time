"""Detect faces on the shared input and pixelate only display buffers."""

import math
from pathlib import Path

from ultralytics import YOLO

from .webcam_face_det import apply_mosaic


DEFAULT_WEIGHTS = Path(__file__).resolve().with_name("best.pt")


class FaceMosaic:
    def __init__(self, weights=DEFAULT_WEIGHTS, *, enabled=False, device="cpu"):
        self.weights = Path(weights)
        self.device = str(device)
        self.enabled = enabled
        self._model = None
        self._boxes = None
        self._error = None

    @property
    def status(self):
        if not self.enabled:
            return "Mosaic OFF"
        if self._boxes is None:
            return "Mosaic ERROR"
        return f"Mosaic ON ({len(self._boxes)})"

    def update(self, frame):
        """Replace all regions on every input. None means the preview must stay blank."""
        self._boxes = None
        if not self.enabled or self._error:
            return
        try:
            if self._model is None:
                if not self.weights.is_file():
                    raise FileNotFoundError(self.weights)
                self._model = YOLO(self.weights)
            result = self._model.predict(frame, imgsz=640, conf=0.5, device=self.device, verbose=False)[0]
            height, width = frame.shape[:2]
            regions = []
            for x1, y1, x2, y2 in result.boxes.xyxy.tolist():
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError("無效的人臉範圍")
                # Include the edges of the predicted face, even at the frame boundary.
                dx, dy = (x2 - x1) * 0.15, (y2 - y1) * 0.15
                regions.append((math.floor(x1 - dx), math.floor(y1 - dy),
                                math.ceil(x2 + dx), math.ceil(y2 + dy)))
            self._boxes = regions
        except Exception as exc:
            # A detector failure must never silently switch the display back to raw pixels.
            self._error = str(exc) or type(exc).__name__
            print(f"人臉馬賽克失敗，已遮蔽畫面。請檢查權重後按 M 關閉再開啟。{self._error}")

    def toggle(self, frame=None):
        """主視窗在重畫預覽時才偵測。傳入影格的呼叫端可立即取得遮罩。"""
        self.enabled = not self.enabled
        self._error = None
        self._boxes = None
        if frame is not None:
            self.update(frame)

    def cover(self, display):
        if not self.enabled:
            return
        if self._boxes is None:
            display.fill(0)
            return
        for box in self._boxes:
            apply_mosaic(display, *box, block_size=15)
