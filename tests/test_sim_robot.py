"""The simulated Vector: motion geometry, limits, desk edges, safety, camera, animations."""

from __future__ import annotations

import threading
import time

import pytest
from PIL import Image

from src.robot import base, sim as sim_mod


def approx(v, rel=None, abs_=0.6):
    return pytest.approx(v, abs=abs_)


# ── Driving ─────────────────────────────────────────────────────────────────

def test_starts_centred_facing_up(fast_sim):
    p = fast_sim.pose()
    assert (p.x, p.y, p.heading, p.lift) == (0, 0, 0, 0)


def test_forward_moves_up_the_desk(fast_sim):
    fast_sim.drive(100)
    p = fast_sim.pose()
    assert p.y == approx(100) and p.x == approx(0)


def test_back_moves_down_the_desk(fast_sim):
    fast_sim.drive(-80)
    assert fast_sim.pose().y == approx(-80)


def test_drive_is_capped(fast_sim):
    fast_sim.set_sensor("reset_pose", True)
    fast_sim.turn(90)                    # face along the long side so the desk doesn't stop it
    fast_sim._pose.x = 0
    fast_sim.drive(10_000)
    # capped at MAX_DRIVE_MM, or stopped by the edge first: never 10 m
    assert abs(fast_sim.pose().x) <= base.MAX_DRIVE_MM + 1


def test_drive_after_left_turn_goes_left(fast_sim):
    fast_sim.turn(90)                    # SDK convention: positive = counter-clockwise (left)
    assert fast_sim.pose().heading == approx(-90)
    fast_sim.drive(100)
    p = fast_sim.pose()
    assert p.x == approx(-100) and p.y == approx(0)


def test_drive_after_right_turn_goes_right(fast_sim):
    fast_sim.turn(-90)
    fast_sim.drive(100)
    assert fast_sim.pose().x == approx(100)


def test_turn_around_then_forward_goes_back(fast_sim):
    fast_sim.turn(180)
    fast_sim.drive(50)
    assert fast_sim.pose().y == approx(-50)


def test_turn_is_capped(fast_sim):
    fast_sim.turn(5000)
    assert abs(fast_sim.pose().heading) <= base.MAX_TURN_DEG


def test_full_circle_wraps_heading(fast_sim):
    fast_sim.turn(-360)
    assert fast_sim.pose().heading % 360 == approx(0)


# ── Desk edges and safety ───────────────────────────────────────────────────

def test_driving_off_the_desk_trips_cliff_and_stops_at_edge(fast_sim):
    fast_sim.drive(300)                  # desk is ±200 mm in y
    p, s = fast_sim.pose(), fast_sim.sensors()
    assert s.cliff
    assert p.y <= sim_mod.DESK_Y and p.y > sim_mod.DESK_Y - 10


def test_cannot_drive_while_at_cliff(fast_sim):
    fast_sim.drive(300)
    y = fast_sim.pose().y
    fast_sim.drive(50)
    assert fast_sim.pose().y == y


def test_turning_away_clears_cliff_and_can_drive_back(fast_sim):
    fast_sim.drive(300)
    fast_sim.turn(180)
    assert not fast_sim.sensors().cliff
    fast_sim.drive(100)
    assert fast_sim.pose().y == approx(sim_mod.DESK_Y - 100, abs_=10)


def test_cliff_blocks_only_forward(fast_sim):
    fast_sim.set_sensor("cliff", True)
    assert fast_sim.blocked("forward") == "cliff"
    assert fast_sim.blocked("back") is None and fast_sim.blocked("turn") is None


def test_reversing_away_from_edge_clears_cliff(fast_sim):
    fast_sim.drive(300)
    assert fast_sim.sensors().cliff
    fast_sim.drive(-60)
    assert not fast_sim.sensors().cliff and fast_sim.pose().y == approx(sim_mod.DESK_Y - 60, abs_=10)


def test_picked_up_blocks_driving_and_turning(fast_sim):
    fast_sim.set_sensor("picked_up", True)
    fast_sim.drive(100)
    fast_sim.turn(90)
    p = fast_sim.pose()
    assert (p.y, p.heading) == (0, 0)
    assert fast_sim.blocked("turn") == "picked up" and fast_sim.blocked("back") == "picked up"


def test_putting_down_allows_motion_again(fast_sim):
    fast_sim.set_sensor("picked_up", True)
    fast_sim.set_sensor("picked_up", False)
    fast_sim.drive(40)
    assert fast_sim.pose().y == approx(40)


def test_head_and_lift_still_move_when_picked_up(fast_sim):
    """Only wheels are dangerous in the air; head and arm are fine."""
    fast_sim.set_sensor("picked_up", True)
    fast_sim.set_lift(1)
    fast_sim.set_head(40)
    assert fast_sim.pose().lift == approx(1, abs_=0.01) and fast_sim.pose().head == approx(40)


def test_stop_interrupts_a_drive(monkeypatch):
    monkeypatch.setattr(sim_mod, "DRIVE_MMPS", 400.0)
    monkeypatch.setattr(sim_mod, "TICK", 0.005)
    robot = sim_mod.SimRobot()
    t = threading.Thread(target=robot.drive, args=(150,))
    t.start()
    time.sleep(0.08)
    robot.stop()
    t.join(2)
    assert not t.is_alive()
    assert 0 < robot.pose().y < 140


def test_stop_does_not_poison_later_animations(fast_sim, monkeypatch):
    monkeypatch.setattr(sim_mod, "ANIM_SCALE", 0.05)
    fast_sim.stop()
    started = time.time()
    fast_sim.play_trigger("NeutralFace")
    assert time.time() - started >= 0.03   # actually played, not cut to zero by the old Stop


def test_reset_pose(fast_sim):
    fast_sim.drive(300)
    fast_sim.set_sensor("reset_pose", True)
    p = fast_sim.pose()
    assert (p.x, p.y, p.heading, fast_sim.sensors().cliff) == (0, 0, 0, False)


# ── Head and lift ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("asked,expected", [(40, 40), (90, base.HEAD_MAX_DEG), (-90, base.HEAD_MIN_DEG), (0, 0)])
def test_head_angle_clamped(fast_sim, asked, expected):
    fast_sim.set_head(asked)
    assert fast_sim.pose().head == approx(expected)


@pytest.mark.parametrize("asked,expected", [(1, 1), (0, 0), (5, 1), (-3, 0), (0.5, 0.5)])
def test_lift_height_clamped(fast_sim, asked, expected):
    fast_sim.set_lift(asked)
    assert fast_sim.pose().lift == approx(expected, abs_=0.01)


# ── Sensors, eyes, animations, change events ────────────────────────────────

def test_sensor_controls(fast_sim):
    fast_sim.set_sensor("battery", 0.3)
    fast_sim.set_sensor("charging", True)
    s = fast_sim.sensors()
    assert s.battery == 0.3 and s.charging


@pytest.mark.parametrize("value,expected", [(2, 1.0), (-1, 0.0)])
def test_battery_clamped(fast_sim, value, expected):
    fast_sim.set_sensor("battery", value)
    assert fast_sim.sensors().battery == expected


def test_unknown_sensor_name_is_ignored(fast_sim):
    fast_sim.set_sensor("self_destruct", True)
    assert not hasattr(fast_sim.sensors(), "self_destruct")


def test_eyes(fast_sim):
    fast_sim.set_eyes(0.5, 0.7)
    assert (fast_sim.pose().eye_hue, fast_sim.pose().eye_sat) == (0.5, 0.7)


def test_animation_reported_while_playing(fast_sim):
    fast_sim.play_trigger("DanceWiggleNod")
    names = [c["pose"]["animation"] for c in fast_sim.changes]
    assert "DanceWiggleNod" in names and fast_sim.pose().animation is None


def test_every_motion_emits_changes(fast_sim):
    fast_sim.drive(100)
    assert fast_sim.changes and fast_sim.changes[-1]["pose"]["y"] == approx(100)
    assert "sensors" in fast_sim.changes[-1]


def test_connect_lists_triggers_and_greets(fast_sim):
    fast_sim.connect()
    assert "GreetAfterLongTime" in fast_sim.animation_triggers()
    assert "NeutralFace" in fast_sim.animation_triggers()


# ── Camera ──────────────────────────────────────────────────────────────────

def test_camera_placeholder_without_webcam(fast_sim):
    frame = fast_sim.camera_frame()
    assert frame.size == (640, 360)
    assert not fast_sim.has_live_camera()


def test_pushed_webcam_frame_is_used(fast_sim):
    img = Image.new("RGBA", (320, 180), (255, 0, 0, 255))
    fast_sim.push_camera_frame(img)
    frame = fast_sim.camera_frame()
    assert fast_sim.has_live_camera() and frame.mode == "RGB" and frame.getpixel((5, 5)) == (255, 0, 0)


def test_stale_webcam_frame_falls_back(fast_sim, monkeypatch):
    fast_sim.push_camera_frame(Image.new("RGB", (32, 32), (0, 255, 0)))
    fast_sim._frame_at -= sim_mod.CAMERA_STALE_S + 1
    assert not fast_sim.has_live_camera()
    assert fast_sim.camera_frame().size == (640, 360)
