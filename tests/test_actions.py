"""Action → motor mapping, ordering, limits and safety, through the real executor (Core._act)."""

from __future__ import annotations

import pytest

from src import expressions
from src.core import Turn
from tests.conftest import act


def run(core, actions):
    turn = Turn(id=1, at=0, source="typed", text="")
    core._act(actions, turn)
    return turn


@pytest.mark.parametrize("action,expected", [
    (act("forward", 5), ("drive", 50.0)),          # centimetres → millimetres
    (act("forward", 0), ("drive", 50.0)),          # "a little" default
    (act("back", 10), ("drive", -100.0)),
    (act("back", 0), ("drive", -50.0)),
    (act("turn_left", 45), ("turn", 45.0)),        # SDK: positive = left
    (act("turn_left", 0), ("turn", 90.0)),
    (act("turn_right", 30), ("turn", -30.0)),
    (act("turn_right", 0), ("turn", -90.0)),
    (act("head_up"), ("head", 40)),
    (act("head_down"), ("head", -20)),
    (act("lift_up"), ("lift", 1.0)),
    (act("lift_down"), ("lift", 0.0)),
    (act("dance"), ("trigger", expressions.trigger_for("dance"))),
])
def test_each_action_maps_to_one_motor_call(make_core, fake_robot, action, expected):
    core = make_core(fake_robot)
    turn = run(core, [action])
    assert fake_robot.motions() == [expected]
    assert turn.actions_done == [action]


@pytest.mark.parametrize("action,expected", [
    (act("forward", -5), ("drive", 50.0)),         # negative size never flips direction
    (act("back", -10), ("drive", -100.0)),
    (act("turn_left", -90), ("turn", 90.0)),
    (act("turn_right", -45), ("turn", -45.0)),
])
def test_negative_amounts_do_not_reverse_direction(make_core, fake_robot, action, expected):
    run(make_core(fake_robot), [action])
    assert fake_robot.motions() == [expected]


def test_lift_and_head_ignore_amount(make_core, fake_robot):
    run(make_core(fake_robot), [act("lift_up", 30), act("head_down", 99)])
    assert fake_robot.motions() == [("lift", 1.0), ("head", -20)]


def test_sequence_runs_in_order(make_core, fake_robot):
    run(make_core(fake_robot), [act("forward", 5), act("lift_up"), act("turn_right", 90), act("lift_down")])
    assert fake_robot.motions() == [("drive", 50.0), ("lift", 1.0), ("turn", -90.0), ("lift", 0.0)]


def test_look_in_executor_is_a_no_op(make_core, fake_robot):
    """`look` is handled by the turn (camera + second brain pass), never as a motor call."""
    turn = run(make_core(fake_robot), [act("look")])
    assert fake_robot.motions() == [] and turn.actions_done == [act("look")]


def test_picked_up_skips_wheels_but_not_head_or_lift(make_core, fake_robot):
    fake_robot.state.picked_up = True
    turn = run(make_core(fake_robot),
               [act("forward", 5), act("turn_left", 90), act("back", 5), act("dance"), act("lift_up"), act("head_up")])
    assert fake_robot.motions() == [("lift", 1.0), ("head", 40)]
    assert [a.get("skipped") for a in turn.actions_done] == ["picked up"] * 4 + [None, None]


def test_cliff_skips_forward_but_allows_escape(make_core, fake_robot):
    fake_robot.state.cliff = True
    turn = run(make_core(fake_robot), [act("forward", 5), act("back", 5), act("turn_left", 180), act("dance")])
    assert fake_robot.motions() == [("drive", -50.0), ("turn", 180.0)]
    assert [a.get("skipped") for a in turn.actions_done] == ["cliff", None, None, "cliff"]


def test_skips_are_reported_to_the_ui(make_core, fake_robot):
    fake_robot.state.picked_up = True
    core = make_core(fake_robot)
    run(core, [act("forward", 5)])
    ev = [e for e in core.events if e["type"] == "action"]
    assert ev == [{"type": "action", "turn": 1, "action": act("forward", 5), "skipped": "picked up"}]


def test_sensor_change_mid_sequence_is_respected(make_core, fake_robot):
    """Picked up after the first move: the remaining wheel moves are skipped."""
    def lift_off(name, *args):
        if name == "drive":
            fake_robot.state.picked_up = True
    fake_robot.on_call = lift_off
    turn = run(make_core(fake_robot), [act("forward", 5), act("forward", 5), act("lift_up")])
    assert fake_robot.motions() == [("drive", 50.0), ("lift", 1.0)]
    assert turn.actions_done[1]["skipped"] == "picked up"


def test_abort_stops_the_rest(make_core, fake_robot):
    core = make_core(fake_robot)
    fake_robot.on_call = lambda name, *a: core._abort.set() if name == "drive" else None
    turn = run(core, [act("forward", 5), act("lift_up"), act("turn_left", 90)])
    assert fake_robot.motions() == [("drive", 50.0)]
    assert len(turn.actions_done) == 1


def test_abort_command_stops_robot(make_core, fake_robot):
    core = make_core(fake_robot)
    core.command("abort", {})
    assert core._abort.is_set() and ("stop",) in fake_robot.calls


def test_amount_given_as_string_still_works(make_core, fake_robot):
    run(make_core(fake_robot), [{"do": "forward", "amount": "7"}])
    assert fake_robot.motions() == [("drive", 70.0)]


def test_missing_amount(make_core, fake_robot):
    run(make_core(fake_robot), [{"do": "turn_right"}])
    assert fake_robot.motions() == [("turn", -90.0)]


# ── Through the real simulator body ─────────────────────────────────────────

def test_sim_body_ends_where_the_actions_say(make_core, fast_sim):
    core = make_core(fast_sim)
    run(core, [act("forward", 10), act("turn_right", 90), act("forward", 5), act("lift_up"), act("head_up")])
    p = fast_sim.pose()
    assert p.y == pytest.approx(100, abs=1) and p.x == pytest.approx(50, abs=1)
    assert p.heading == pytest.approx(90, abs=1) and p.lift == pytest.approx(1, abs=.01) and p.head == pytest.approx(40, abs=.5)


def test_sim_edge_then_escape(make_core, fast_sim):
    core = make_core(fast_sim)
    turn = run(core, [act("forward", 30), act("forward", 5), act("turn_left", 180), act("forward", 10)])
    p = fast_sim.pose()
    assert turn.actions_done[1].get("skipped") == "cliff"
    assert not fast_sim.sensors().cliff
    assert p.y == pytest.approx(200 - 100, abs=10)
