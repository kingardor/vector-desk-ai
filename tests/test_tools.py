"""Timers, memory, arithmetic, chance and the clock (src/tools.py)."""

from __future__ import annotations

import time
from datetime import datetime

import pytest

from src import tools


# ── Arithmetic ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("expr,result", [
    ("17*23", "391"), ("15% of 80", "12"), ("2^10", "1,024"), ("sqrt(144)", "12"), ("1,200 / 4", "300"),
    ("12 x 3", "36"), ("100 divided by 8", "12.5"), ("what is 5 plus 7", "12"), ("(3+4)*2", "14"),
    ("10 - 15", "-5"), ("7 % 3", "1"), ("0.1 + 0.2", "0.3"), ("1/3", "0.3333"), ("2 ** 0.5", "1.4142"),
    ("12345678 * 9", "111,111,102"), ("pi * 2", "6.2832"), ("round(2.567, 1)", "2.6"),
])
def test_calculate(expr, result):
    assert tools.calculate(expr).endswith(f"= {result}")


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('/etc/passwd')", "9**99999",
                                  "lambda: 1", "[1,2,3]", "x + 1", "", "hello"])
def test_calculate_refuses_anything_but_arithmetic(expr):
    assert tools.calculate(expr).startswith("couldn't work out")


def test_divide_by_zero():
    assert tools.calculate("5/0") == "can't divide by zero"


# ── Chance ──────────────────────────────────────────────────────────────────

def test_coin_is_fair_ish():
    flips = [tools.flip_coin() for _ in range(400)]
    heads = sum("heads" in f for f in flips)
    assert 140 < heads < 260


@pytest.mark.parametrize("sides", [6, 20, 2])
def test_dice_in_range(sides):
    for _ in range(100):
        n = int(tools.roll_dice(sides).split()[2])
        assert 1 <= n <= sides


def test_dice_bad_sides_default_to_six():
    assert "6-sided" in tools.roll_dice(0) and "6-sided" in tools.roll_dice(99999)


def test_pick_number():
    for _ in range(50):
        n = int(tools.pick_number(5).split()[1])
        assert 1 <= n <= 5


# ── Clock ───────────────────────────────────────────────────────────────────

def test_now_phrase():
    assert tools.now_phrase(datetime(2026, 11, 26, 19, 5)) == "It is Thursday 26 November 2026, 7:05 pm."
    assert tools.now_phrase(datetime(2026, 1, 1, 0, 30)).endswith("12:30 am.")


@pytest.mark.parametrize("s,text", [(5, "5 seconds"), (60, "1 minute"), (90, "1 minute 30 seconds"),
                                    (3600, "1 hour"), (3725, "1 hour 2 minutes 5 seconds"), (0.4, "0 seconds")])
def test_say_duration(s, text):
    assert tools.say_duration(s) == text


# ── Timers ──────────────────────────────────────────────────────────────────

@pytest.fixture
def timers():
    rang = []
    return tools.Timers(on_done=rang.append), rang


def test_timer_rings(timers):
    t, rang = timers
    timer, err = t.set(0.3, "tea")
    assert timer and not err and t.active() == [timer]
    time.sleep(0.8)
    assert [r.label for r in rang] == ["tea"] and t.active() == []


@pytest.mark.parametrize("seconds,err", [(0, "no duration given"), (-5, "no duration given"),
                                         (90000, "longer than a day")])
def test_timer_limits(timers, seconds, err):
    assert timers[0].set(seconds, "x") == (None, err)


def test_timer_count_limit(timers):
    t, _ = timers
    for i in range(tools.MAX_TIMERS):
        t.set(600, f"t{i}")
    assert t.set(600, "one too many")[0] is None


def test_cancel_by_label(timers):
    t, _ = timers
    t.set(600, "pasta"), t.set(900, "laundry")
    gone = t.cancel("the pasta one")
    assert [g.label for g in gone] == ["pasta"] and [x.label for x in t.active()] == ["laundry"]


def test_cancel_only_timer_without_label(timers):
    t, _ = timers
    t.set(600, "pasta")
    assert len(t.cancel("")) == 1


def test_cancel_ambiguous_does_nothing(timers):
    t, _ = timers
    t.set(600, "pasta"), t.set(900, "laundry")
    assert t.cancel("") == [] and len(t.active()) == 2


def test_cancel_all(timers):
    t, _ = timers
    t.set(600, "a"), t.set(900, "b")
    assert len(t.cancel("all")) == 2 and t.active() == []


def test_describe(timers):
    t, _ = timers
    assert t.describe() == "no timers running"
    t.set(125, "eggs")
    assert t.describe().startswith("eggs: 2 minutes")


# ── Memory ──────────────────────────────────────────────────────────────────

def test_memory_persists(tmp_path):
    m = tools.Memory(tmp_path / "m.json")
    m.remember("Their name is Sam")
    m.remember("They like green tea.")
    again = tools.Memory(tmp_path / "m.json")
    assert again.facts == ["Their name is Sam", "They like green tea"]


def test_newer_fact_on_same_subject_replaces(tmp_path):
    m = tools.Memory(tmp_path / "m.json")
    m.remember("My name is Sam")
    m.remember("My name is Alex")
    m.remember("My favourite colour is green")
    m.remember("My favourite colour is red")
    assert m.facts == ["My name is Alex", "My favourite colour is red"]


def test_forget_best_match(tmp_path):
    m = tools.Memory(tmp_path / "m.json")
    m.remember("Their dog is called Biscuit")
    m.remember("They work as a nurse")
    assert "Biscuit" in m.forget("my dog")
    assert m.facts == ["They work as a nurse"]


def test_forget_nothing_matching(tmp_path):
    m = tools.Memory(tmp_path / "m.json")
    m.remember("They work as a nurse")
    assert m.forget("quantum physics").startswith("nothing matching") and len(m.facts) == 1


def test_forget_everything(tmp_path):
    m = tools.Memory(tmp_path / "m.json")
    m.remember("a fact"), m.remember("another one")
    assert m.forget("everything") == "forgot all 2 facts" and m.facts == []


def test_empty_fact(tmp_path):
    assert tools.Memory(tmp_path / "m.json").remember("  .") == "nothing to remember"


def test_corrupt_memory_file_starts_empty(tmp_path):
    (tmp_path / "m.json").write_text("{not json")
    assert tools.Memory(tmp_path / "m.json").facts == []
