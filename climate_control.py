"""冷氣模式、設定溫度與室溫模擬。"""

from dataclasses import dataclass


EMPTY_TEMP = 29.0
ONE_PERSON_TEMP = 28.0
TWO_PLUS_TEMP = 26.0
TEMP_CONFIRM_SEC = 2.0


def compute_auto_temp(people_count: int) -> float:
    """將當下人數轉成自動模式的設定溫度。"""
    if people_count <= 0:
        return EMPTY_TEMP
    if people_count == 1:
        return ONE_PERSON_TEMP
    return TWO_PLUS_TEMP


@dataclass
class ClimateControl:
    mode: str = "AUTO"
    target_temp: float = EMPTY_TEMP
    current_temp: float = 28.5
    _pending_target: float | None = None
    _pending_since: float = 0.0

    def update(self, people_count: int, now: float, dt: float) -> None:
        if self.mode == "AUTO":
            target = compute_auto_temp(people_count)
            if target == self.target_temp:
                self._pending_target = None
            elif target != self._pending_target:
                self._pending_target = target
                self._pending_since = now
            elif now - self._pending_since >= TEMP_CONFIRM_SEC:
                self.target_temp = target
                self._pending_target = None

        diff = self.target_temp - self.current_temp
        self.current_temp += diff * min(1.0, max(0.0, dt) * 0.25)

    def toggle_mode(self) -> None:
        self.mode = "MANUAL" if self.mode == "AUTO" else "AUTO"
        self._pending_target = None

    def adjust_target(self, degrees: float) -> None:
        self.mode = "MANUAL"
        self._pending_target = None
        self.target_temp = round(min(32.0, max(16.0, self.target_temp + degrees)), 1)

    def eco_hint(self) -> str:
        if self.mode == "MANUAL":
            return "Manual Mode"
        if self.target_temp == EMPTY_TEMP:
            return "Eco Standby"
        if self.target_temp == ONE_PERSON_TEMP:
            return "Eco Saving"
        if self.target_temp == TWO_PLUS_TEMP:
            return "Comfort Cool"
        return "Checking Occupancy"
