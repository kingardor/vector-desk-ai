"""A Vector with no hardware behind it.

Same calls as the real robot, carried out on a simulated body: motion takes real time at
Vector-like speeds, animations take a plausible while, and every change is reported through
`on_change` so the web UI can draw the robot on its desk. The desk has edges: drive off one
and the cliff sensor trips and the wheels stop, which is the safety path tested without
risking a real robot.

The camera is whatever the browser sends (`push_camera_frame`, from the Lab's webcam
toggle). Without one it is a rendered card that says so, so a vision model never "sees"
something made up.
"""

from __future__ import annotations

import math
import threading
import time
import zlib

from PIL import Image, ImageDraw, ImageFont

from .base import HEAD_MAX_DEG, HEAD_MIN_DEG, MAX_DRIVE_MM, MAX_TURN_DEG, Pose, Robot, Sensors, clamp

#: Desk half-extents in mm. Past these is the edge.
DESK_X, DESK_Y = 300.0, 200.0
#: Where the charger sits (bottom middle of the desk), facing up.
CHARGER = (0.0, -150.0)
DRIVE_MMPS = 120.0
TURN_DPS = 140.0
HEAD_DPS = 90.0
LIFT_PER_S = 2.0
TICK = 1 / 30
#: Multiplies every animation's duration. Tests set it near 0.
ANIM_SCALE = 1.0
#: A webcam frame older than this is treated as gone.
CAMERA_STALE_S = 4.0


class SimRobot(Robot):
    kind = "sim"

    def __init__(self) -> None:
        super().__init__()
        self._pose = Pose()
        self._sensors = Sensors(battery=0.82)
        self._stop = threading.Event()
        self._motion = threading.Lock()
        self._frame: Image.Image | None = None
        self._frame_at = 0.0
        self._last_emit = 0.0
        self._triggers: list[str] = []

    def connect(self) -> None:
        from src.expressions import all_trigger_candidates

        self._triggers = all_trigger_candidates()
        self.play_trigger("GreetAfterLongTime")

    # ── Senses ──────────────────────────────────────────────────────────────

    def sensors(self) -> Sensors:
        return self._sensors

    def pose(self) -> Pose:
        return self._pose

    def camera_frame(self) -> Image.Image | None:
        if self._frame is not None and time.time() - self._frame_at < CAMERA_STALE_S:
            return self._frame
        return _placeholder_frame()

    def go_home(self) -> bool:
        """Turn towards the charger, drive there, turn to face up, back on."""
        if self.blocked("turn"):
            return False
        dx, dy = CHARGER[0] - self._pose.x, CHARGER[1] - self._pose.y
        dist = math.hypot(dx, dy)
        if dist > 2:
            bearing = math.degrees(math.atan2(dx, dy))           # 0 = up the desk, clockwise
            self.turn(-_wrap(bearing - self._pose.heading))       # SDK: positive = left
            self._sensors.cliff = False
            remaining = dist
            while remaining > 1 and not self._stop.is_set():
                step = min(remaining, 300)
                self.drive(step)
                remaining -= step
        self.turn(-_wrap(0 - self._pose.heading))
        if math.hypot(CHARGER[0] - self._pose.x, CHARGER[1] - self._pose.y) > 5:
            return False
        self._sensors.on_charger = self._sensors.charging = True
        self._emit(force=True)
        return True

    def has_live_camera(self) -> bool:
        return self._frame is not None and time.time() - self._frame_at < CAMERA_STALE_S

    def push_camera_frame(self, image: Image.Image) -> None:
        self._frame = image.convert("RGB")
        self._frame_at = time.time()

    def set_sensor(self, name: str, value) -> None:
        """From the Lab's sim controls."""
        if name == "battery":
            self._sensors.battery = clamp(float(value), 0.0, 1.0)
        elif name in ("touched", "picked_up", "cliff", "charging", "on_charger"):
            setattr(self._sensors, name, bool(value))
            if name in ("picked_up", "cliff") and value:
                self.stop()
        elif name == "reset_pose":
            self._pose.x = self._pose.y = self._pose.heading = 0.0
            self._sensors.cliff = False
        self._emit(force=True)

    # ── Expression ──────────────────────────────────────────────────────────

    def animation_triggers(self) -> list[str]:
        return list(self._triggers)

    def play_trigger(self, name: str) -> None:
        # Real triggers run 1-3 s; a stable pseudo-duration per name keeps the sim honest
        # about how long a turn takes without pretending to know each one.
        duration = (0.8 + (zlib.crc32(name.encode()) % 12) / 10) * ANIM_SCALE
        self._stop.clear()  # a Stop pressed earlier must not cut every later animation short
        self._pose.animation = name
        self._emit(force=True)
        self._stop.wait(duration)
        self._pose.animation = None
        self._emit(force=True)

    def set_eyes(self, hue: float, saturation: float) -> None:
        self._pose.eye_hue, self._pose.eye_sat = hue, saturation
        self._emit(force=True)

    # ── Motion ──────────────────────────────────────────────────────────────

    def _begin(self, motion: str) -> bool:
        self._stop.clear()
        if self.blocked(motion) is not None:
            return False
        if self._sensors.on_charger:              # driving off the charger
            self._sensors.on_charger = self._sensors.charging = False
        return True

    def drive(self, mm: float) -> None:
        mm = clamp(mm, -MAX_DRIVE_MM, MAX_DRIVE_MM)
        with self._motion:
            if not self._begin("forward" if mm >= 0 else "back"):
                return
            step = math.copysign(DRIVE_MMPS * TICK, mm)
            done = 0.0
            while abs(done) < abs(mm) and not self._stop.is_set():
                d = step if abs(mm - done) > abs(step) else mm - done
                rad = math.radians(self._pose.heading)
                nx = self._pose.x + d * math.sin(rad)
                ny = self._pose.y + d * math.cos(rad)
                if abs(nx) > DESK_X or abs(ny) > DESK_Y:
                    self._sensors.cliff = True
                    self._emit(force=True)
                    break
                self._pose.x, self._pose.y = nx, ny
                if self._sensors.cliff and abs(nx) < DESK_X - 5 and abs(ny) < DESK_Y - 5:
                    self._sensors.cliff = False  # backed away from the edge
                done += d
                self._emit()
                time.sleep(TICK)
            self._emit(force=True)

    def turn(self, degrees: float) -> None:
        degrees = clamp(degrees, -MAX_TURN_DEG, MAX_TURN_DEG)
        with self._motion:
            if not self._begin("turn"):
                return
            # A turn can bring the robot back from an edge; the cliff clears once it faces inward.
            self._sweep(lambda: self._pose.heading, self._set_heading,
                        self._pose.heading - degrees, TURN_DPS)
            self._sensors.cliff = False
            self._emit(force=True)

    def _set_heading(self, value: float) -> None:
        self._pose.heading = value % 360 if abs(value) >= 360 else value

    def set_head(self, degrees: float) -> None:
        target = clamp(degrees, HEAD_MIN_DEG, HEAD_MAX_DEG)
        self._stop.clear()
        self._sweep(lambda: self._pose.head, lambda v: setattr(self._pose, "head", v), target, HEAD_DPS)

    def set_lift(self, height: float) -> None:
        target = clamp(height, 0.0, 1.0)
        self._stop.clear()
        self._sweep(lambda: self._pose.lift, lambda v: setattr(self._pose, "lift", v), target, LIFT_PER_S)

    def _sweep(self, get, put, target: float, rate: float) -> None:
        while not self._stop.is_set():
            cur = get()
            if abs(target - cur) <= rate * TICK:
                put(target)
                break
            put(cur + math.copysign(rate * TICK, target - cur))
            self._emit()
            time.sleep(TICK)
        self._emit(force=True)

    def stop(self) -> None:
        self._stop.set()

    def _emit(self, force: bool = False) -> None:
        now = time.time()
        if force or now - self._last_emit >= 0.05:
            self._last_emit = now
            self.on_change({"pose": self._pose.to_dict(), "sensors": self._sensors.to_dict()})


def _wrap(deg: float) -> float:
    """Into -180..180."""
    return (deg + 180) % 360 - 180


_PLACEHOLDER: Image.Image | None = None


def _placeholder_frame() -> Image.Image:
    """Vector's camera is 640x360. Plain and labelled, so a vision model reports it as such."""
    global _PLACEHOLDER
    if _PLACEHOLDER is None:
        img = Image.new("RGB", (640, 360), (24, 22, 30))
        d = ImageDraw.Draw(img)
        for i in range(0, 640, 40):
            d.line([(i, 360), (320 + (i - 320) * 0.35, 200)], fill=(40, 38, 50))
        for j, y in enumerate((210, 228, 252, 286, 330)):
            d.line([(0, y), (640, y)], fill=(40 + j * 2, 38 + j * 2, 50 + j * 2))
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        except OSError:
            font = ImageFont.load_default()
        d.text((320, 120), "SIMULATED CAMERA: NO IMAGE", fill=(200, 196, 210), font=font, anchor="mm")
        d.text((320, 152), "turn on the webcam in the Lab to give Vector eyes",
               fill=(130, 126, 145), font=font.font_variant(size=16) if hasattr(font, "font_variant") else font,
               anchor="mm")
        _PLACEHOLDER = img
    return _PLACEHOLDER
