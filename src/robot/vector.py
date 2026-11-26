"""The real Vector, over the wire-pod SDK (`anki_vector.AsyncRobot`).

AsyncRobot calls return concurrent futures; `_wait` blocks on each with a timeout so a robot
that stops answering costs one turn, not the app. Motion uses the SDK's own distance and
angle behaviours (`drive_straight`, `turn_in_place`), which stop by themselves, instead of
timed wheel speeds that relied on a sleep and a separate stop call.
"""

from __future__ import annotations

import logging
import threading

from PIL import Image

from .base import HEAD_MAX_DEG, HEAD_MIN_DEG, MAX_DRIVE_MM, MAX_TURN_DEG, Robot, Sensors, clamp

log = logging.getLogger("vector")

#: Vector reports battery as a level, not a percentage.
_BATTERY_LEVEL = {1: 0.15, 2: 0.6, 3: 1.0}


def _wait(fut, timeout: float):
    return fut.result(timeout=timeout) if hasattr(fut, "result") else fut


class VectorRobot(Robot):
    kind = "vector"

    def __init__(self, serial: str | None = None) -> None:
        super().__init__()
        self._serial = serial
        self.robot = None
        self._battery = Sensors().battery
        self._lock = threading.Lock()  # one motion at a time

    def connect(self) -> None:
        import anki_vector

        self.robot = anki_vector.AsyncRobot(
            serial=self._serial,
            behavior_activation_timeout=60,
            cache_animation_lists=True,
        )
        self.robot.connect()
        self.robot.camera.init_camera_feed()
        self.play_trigger("GreetAfterLongTime")

    def disconnect(self) -> None:
        if self.robot is None:
            return
        try:
            self.stop()
            self.robot.camera.close_camera_feed()
            self.robot.disconnect()
        except Exception:  # noqa: BLE001 — shutting down anyway
            pass

    # ── Senses ──────────────────────────────────────────────────────────────

    def sensors(self) -> Sensors:
        if self.robot is None:
            return Sensors(battery=self._battery)
        s = self.robot.status
        touch = self.robot.touch.last_sensor_reading
        return Sensors(
            battery=self._battery,
            charging=bool(s.is_charging),
            on_charger=bool(s.is_on_charger),
            touched=bool(touch and touch.is_being_touched),
            picked_up=bool(s.is_picked_up or s.is_being_held),
            cliff=bool(s.is_cliff_detected),
        )

    def poll_battery(self) -> None:
        """Blocking round trip; the app calls it every few seconds from its sensor thread."""
        try:
            b = _wait(self.robot.get_battery_state(), 5.0)
            self._battery = _BATTERY_LEVEL.get(int(b.battery_level), self._battery)
        except Exception as e:  # noqa: BLE001
            log.warning("battery poll failed: %s", e)

    def camera_frame(self) -> Image.Image | None:
        if self.robot is None:
            return None
        img = self.robot.camera.latest_image
        return img.raw_image if img is not None else None

    # ── Expression ──────────────────────────────────────────────────────────

    def animation_triggers(self) -> list[str]:
        try:
            return list(self.robot.anim.anim_trigger_list or [])
        except Exception as e:  # noqa: BLE001
            log.warning("could not read animation triggers: %s", e)
            return []

    def play_trigger(self, name: str) -> None:
        try:
            _wait(self.robot.anim.play_animation_trigger(name, ignore_body_track=True), 10.0)
        except Exception as e:  # noqa: BLE001
            log.warning("animation %s failed: %s", name, e)

    def set_eyes(self, hue: float, saturation: float) -> None:
        try:
            _wait(self.robot.behavior.set_eye_color(hue=hue, saturation=saturation), 2.0)
        except Exception:  # noqa: BLE001 — cosmetic
            pass

    # ── Voice ───────────────────────────────────────────────────────────────

    def can_speak_builtin(self) -> bool:
        return True

    def say_builtin(self, text: str) -> None:
        try:
            _wait(self.robot.behavior.say_text(text, duration_scalar=0.85), 30.0)
        except Exception as e:  # noqa: BLE001
            log.warning("say_text failed: %s", e)

    def play_wav(self, path: str) -> bool:
        try:
            _wait(self.robot.audio.stream_wav_file(path, volume=75), 60.0)
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("stream_wav_file failed: %s", e)
            return False

    def set_volume(self, level: float) -> None:
        from anki_vector.audio import RobotVolumeLevel

        steps = [RobotVolumeLevel.LOW, RobotVolumeLevel.MEDIUM_LOW, RobotVolumeLevel.MEDIUM,
                 RobotVolumeLevel.MEDIUM_HIGH, RobotVolumeLevel.HIGH]
        try:
            _wait(self.robot.audio.set_master_volume(steps[round(clamp(level, 0, 1) * 4)]), 3.0)
        except Exception as e:  # noqa: BLE001
            log.warning("volume failed: %s", e)

    def go_home(self) -> bool:
        with self._lock:
            try:
                _wait(self.robot.behavior.drive_on_charger(), 60.0)
                return True
            except Exception as e:  # noqa: BLE001
                log.warning("drive_on_charger failed: %s", e)
                self.stop()
                return False

    # ── Motion ──────────────────────────────────────────────────────────────

    def _off_charger(self) -> None:
        if self.robot.status.is_on_charger:
            try:
                _wait(self.robot.behavior.drive_off_charger(), 15.0)
            except Exception as e:  # noqa: BLE001
                log.warning("drive_off_charger failed: %s", e)

    def drive(self, mm: float) -> None:
        from anki_vector.util import distance_mm, speed_mmps

        mm = clamp(mm, -MAX_DRIVE_MM, MAX_DRIVE_MM)
        with self._lock:
            self._off_charger()
            try:
                _wait(self.robot.behavior.drive_straight(distance_mm(mm), speed_mmps(120),
                                                         should_play_anim=False), 10.0)
            except Exception as e:  # noqa: BLE001
                log.warning("drive failed: %s", e)
                self.stop()

    def turn(self, degrees: float) -> None:
        from anki_vector.util import degrees as deg

        degrees = clamp(degrees, -MAX_TURN_DEG, MAX_TURN_DEG)
        with self._lock:
            self._off_charger()
            try:
                _wait(self.robot.behavior.turn_in_place(deg(degrees)), 10.0)
            except Exception as e:  # noqa: BLE001
                log.warning("turn failed: %s", e)
                self.stop()

    def set_head(self, degrees: float) -> None:
        from anki_vector.util import degrees as deg

        try:
            _wait(self.robot.behavior.set_head_angle(deg(clamp(degrees, HEAD_MIN_DEG, HEAD_MAX_DEG))), 5.0)
        except Exception as e:  # noqa: BLE001
            log.warning("head failed: %s", e)

    def set_lift(self, height: float) -> None:
        try:
            _wait(self.robot.behavior.set_lift_height(clamp(height, 0.0, 1.0)), 5.0)
        except Exception as e:  # noqa: BLE001
            log.warning("lift failed: %s", e)

    def stop(self) -> None:
        try:
            _wait(self.robot.motors.stop_all_motors(), 2.0)
        except Exception:  # noqa: BLE001
            pass
