"""The real-robot driver against a mocked wire-pod SDK: the right SDK calls, units, limits,
timeouts and failure handling, without a robot."""

from __future__ import annotations

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.robot import base
from src.robot.vector import VectorRobot


def done(value=None):
    f = Future()
    f.set_result(value)
    return f


def failed(exc):
    f = Future()
    f.set_exception(exc)
    return f


@pytest.fixture
def sdk():
    r = MagicMock(name="AsyncRobot")
    for attr in ("drive_straight", "turn_in_place", "set_head_angle", "set_lift_height", "set_eye_color",
                 "say_text", "drive_off_charger"):
        getattr(r.behavior, attr).return_value = done()
    r.anim.play_animation_trigger.return_value = done()
    r.audio.stream_wav_file.return_value = done()
    r.motors.stop_all_motors.return_value = done()
    r.status = SimpleNamespace(is_charging=False, is_on_charger=False, is_picked_up=False,
                               is_being_held=False, is_cliff_detected=False)
    r.touch.last_sensor_reading = SimpleNamespace(is_being_touched=False)
    return r


@pytest.fixture
def bot(sdk):
    v = VectorRobot()
    v.robot = sdk
    return v


def mm(call):
    return call.args[0].distance_mm


def deg(call):
    return call.args[0].degrees


# ── Motion ──────────────────────────────────────────────────────────────────

def test_drive_uses_distance_behaviour_not_timed_wheels(bot, sdk):
    bot.drive(50)
    c = sdk.behavior.drive_straight.call_args
    assert mm(c) == 50 and c.args[1].speed_mmps == 120 and c.kwargs["should_play_anim"] is False
    sdk.motors.set_wheel_motors.assert_not_called()


@pytest.mark.parametrize("asked,sent", [(10_000, base.MAX_DRIVE_MM), (-10_000, -base.MAX_DRIVE_MM), (-40, -40)])
def test_drive_clamped(bot, sdk, asked, sent):
    bot.drive(asked)
    assert mm(sdk.behavior.drive_straight.call_args) == sent


@pytest.mark.parametrize("asked,sent", [(90, 90), (-45, -45), (720, base.MAX_TURN_DEG), (-999, -base.MAX_TURN_DEG)])
def test_turn_clamped(bot, sdk, asked, sent):
    bot.turn(asked)
    assert deg(sdk.behavior.turn_in_place.call_args) == pytest.approx(sent)


@pytest.mark.parametrize("asked,sent", [(40, 40), (80, base.HEAD_MAX_DEG), (-60, base.HEAD_MIN_DEG)])
def test_head_clamped(bot, sdk, asked, sent):
    bot.set_head(asked)
    assert deg(sdk.behavior.set_head_angle.call_args) == pytest.approx(sent)


@pytest.mark.parametrize("asked,sent", [(1, 1), (0, 0), (3, 1), (-1, 0)])
def test_lift_clamped(bot, sdk, asked, sent):
    bot.set_lift(asked)
    assert sdk.behavior.set_lift_height.call_args.args[0] == sent


def test_drives_off_charger_first(bot, sdk):
    sdk.status.is_on_charger = True
    bot.drive(50)
    names = [c[0] for c in sdk.method_calls if c[0].startswith("behavior.")]
    assert names[:2] == ["behavior.drive_off_charger", "behavior.drive_straight"]


def test_no_charger_manoeuvre_when_off_charger(bot, sdk):
    bot.turn(90)
    sdk.behavior.drive_off_charger.assert_not_called()


def test_failed_drive_stops_motors_and_does_not_raise(bot, sdk):
    sdk.behavior.drive_straight.return_value = failed(RuntimeError("wheel stuck"))
    bot.drive(50)
    sdk.motors.stop_all_motors.assert_called_once()


def test_failed_turn_stops_motors(bot, sdk):
    sdk.behavior.turn_in_place.return_value = failed(TimeoutError())
    bot.turn(90)
    sdk.motors.stop_all_motors.assert_called_once()


def test_head_and_lift_failures_are_swallowed(bot, sdk):
    sdk.behavior.set_head_angle.return_value = failed(RuntimeError())
    sdk.behavior.set_lift_height.side_effect = RuntimeError()
    bot.set_head(10)
    bot.set_lift(1)


def test_waits_with_a_timeout(bot, sdk):
    fut = MagicMock()
    sdk.behavior.drive_straight.return_value = fut
    bot.drive(50)
    assert fut.result.call_args.kwargs["timeout"] > 0


def test_stop(bot, sdk):
    bot.stop()
    sdk.motors.stop_all_motors.assert_called_once()


# ── Expression and voice ────────────────────────────────────────────────────

def test_animation_ignores_body_track(bot, sdk):
    bot.play_trigger("DanceWiggleNod")
    c = sdk.anim.play_animation_trigger.call_args
    assert c.args == ("DanceWiggleNod",) and c.kwargs["ignore_body_track"] is True


def test_animation_failure_swallowed(bot, sdk):
    sdk.anim.play_animation_trigger.return_value = failed(RuntimeError("unknown trigger"))
    bot.play_trigger("Nope")


def test_eyes(bot, sdk):
    bot.set_eyes(0.5, 0.8)
    sdk.behavior.set_eye_color.assert_called_once_with(hue=0.5, saturation=0.8)


def test_builtin_voice(bot, sdk):
    assert bot.can_speak_builtin()
    bot.say_builtin("Hello")
    assert sdk.behavior.say_text.call_args.args == ("Hello",)


def test_play_wav_reports_success_and_failure(bot, sdk):
    assert bot.play_wav("/tmp/x.wav") is True
    sdk.audio.stream_wav_file.return_value = failed(RuntimeError())
    assert bot.play_wav("/tmp/x.wav") is False


def test_animation_triggers(bot, sdk):
    sdk.anim.anim_trigger_list = ["A", "B"]
    assert bot.animation_triggers() == ["A", "B"]


# ── Sensors ─────────────────────────────────────────────────────────────────

def test_sensors_mapping(bot, sdk):
    sdk.status.is_cliff_detected = True
    sdk.status.is_charging = True
    sdk.touch.last_sensor_reading = SimpleNamespace(is_being_touched=True)
    s = bot.sensors()
    assert s.cliff and s.charging and s.touched and not s.picked_up


@pytest.mark.parametrize("held,picked", [(True, False), (False, True)])
def test_held_counts_as_picked_up(bot, sdk, held, picked):
    sdk.status.is_being_held, sdk.status.is_picked_up = held, picked
    assert bot.sensors().picked_up
    assert bot.blocked("turn") == "picked up"


def test_cliff_policy_on_real_robot(bot, sdk):
    sdk.status.is_cliff_detected = True
    assert bot.blocked("forward") == "cliff" and bot.blocked("back") is None


def test_no_touch_reading_yet(bot, sdk):
    sdk.touch.last_sensor_reading = None
    assert bot.sensors().touched is False


@pytest.mark.parametrize("level,expected", [(1, 0.15), (2, 0.6), (3, 1.0)])
def test_battery_levels(bot, sdk, level, expected):
    sdk.get_battery_state.return_value = done(SimpleNamespace(battery_level=level))
    bot.poll_battery()
    assert bot.sensors().battery == expected


def test_battery_poll_failure_keeps_last_value(bot, sdk):
    sdk.get_battery_state.return_value = done(SimpleNamespace(battery_level=1))
    bot.poll_battery()
    sdk.get_battery_state.return_value = failed(TimeoutError())
    bot.poll_battery()
    assert bot.sensors().battery == 0.15


def test_camera(bot, sdk):
    sdk.camera.latest_image = SimpleNamespace(raw_image="IMG")
    assert bot.camera_frame() == "IMG"
    sdk.camera.latest_image = None
    assert bot.camera_frame() is None


# ── Lifecycle ───────────────────────────────────────────────────────────────

def test_unconnected_robot_is_safe_to_query():
    v = VectorRobot()
    assert v.camera_frame() is None and v.sensors().picked_up is False
    v.disconnect()  # no-op


def test_connect(monkeypatch, sdk):
    import anki_vector

    made = {}

    def fake_async_robot(**kw):
        made.update(kw)
        return sdk

    monkeypatch.setattr(anki_vector, "AsyncRobot", fake_async_robot)
    v = VectorRobot(serial="00e20100")
    v.connect()
    assert made["serial"] == "00e20100" and made["cache_animation_lists"] is True
    sdk.connect.assert_called_once()
    sdk.camera.init_camera_feed.assert_called_once()
    assert sdk.anim.play_animation_trigger.call_args.args == ("GreetAfterLongTime",)


def test_disconnect_stops_then_closes(bot, sdk):
    bot.disconnect()
    order = [c[0] for c in sdk.method_calls]
    assert order.index("motors.stop_all_motors") < order.index("disconnect")
    sdk.camera.close_camera_feed.assert_called_once()
