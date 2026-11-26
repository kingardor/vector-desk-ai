"""Live: the real model (through Ollama) drives the simulated body, and we check where the body
ended up. Not "did the model output the word forward" but "did Vector actually move forward".

    .venv/bin/python -m pytest -m live

Needs Ollama running with lfm3-omni pulled; skipped otherwise. (The broader behaviour, quality
and speech evaluations live in evals/: these are the fast, must-always-pass checks.) Small models sample, so a
rare miss is possible; every assertion message says what the model chose.
"""

from __future__ import annotations

import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


pytestmark = pytest.mark.live

MODEL = "lfm3-omni"
FIX = Path(__file__).parent / "fixtures"


def _ollama_has_model() -> bool:
    try:
        import ollama

        names = {m.model for m in ollama.Client().list().models}
        return MODEL in names or f"{MODEL}:latest" in names
    except Exception:  # noqa: BLE001
        return False


if not _ollama_has_model():
    pytest.skip(f"Ollama with {MODEL} not available", allow_module_level=True)


@pytest.fixture
def live(monkeypatch, tmp_path, fast_sim):
    from src import settings as settings_mod
    from src.core import Core
    from src.settings import Settings

    monkeypatch.setattr(settings_mod, "PATH", tmp_path / "settings.json")
    core = Core(fast_sim, Settings(voice="off"), lambda e: None, lambda k, p: False,
                memory_path=tmp_path / "memory.json")
    forward = fast_sim.on_change          # Core's own listener; keep recording alongside it
    fast_sim.on_change = lambda change: (fast_sim.changes.append(change), forward(change))
    return core, fast_sim


def say(core, text):
    core._turn("typed", text, {})
    t = core.turns[-1]
    t.why = f"model said {t.final['say']!r} and did {[(a['do'], a.get('amount')) for a in t.actions_done]}"
    return t


def moved(robot):
    p = robot.pose()
    return abs(p.x) > 5 or abs(p.y) > 5 or abs(p.heading) > 5


# ── Single commands: where did the body end up? ─────────────────────────────

def test_forward(live):
    core, bot = live
    t = say(core, "Move forward a little.")
    assert bot.pose().y > 20 and abs(bot.pose().x) < 5, t.why


def test_back(live):
    core, bot = live
    t = say(core, "Back up a bit.")
    assert bot.pose().y < -20, t.why


def test_turn_left(live):
    core, bot = live
    t = say(core, "Turn left.")
    assert bot.pose().heading < -30, t.why          # left = counter-clockwise = negative heading here


def test_turn_right(live):
    core, bot = live
    t = say(core, "Turn right.")
    assert bot.pose().heading > 30, t.why


def test_turn_around(live):
    core, bot = live
    t = say(core, "Turn around.")
    assert abs(bot.pose().heading) >= 150, t.why


def test_lift_up(live):
    core, bot = live
    t = say(core, "Lift your arm up.")
    assert bot.pose().lift > 0.9, t.why


def test_lift_up_then_down(live):
    core, bot = live
    t = say(core, "Raise your arm, then put it back down.")
    dos = [a["do"] for a in t.actions_done]
    assert "lift_up" in dos and "lift_down" in dos and dos.index("lift_up") < dos.index("lift_down"), t.why
    assert bot.pose().lift < 0.1, t.why


def test_head_up(live):
    core, bot = live
    t = say(core, "Look up at me.")
    assert bot.pose().head >= 35, t.why


def test_head_down(live):
    core, bot = live
    t = say(core, "Tilt your head down.")
    assert bot.pose().head <= -15, t.why


def test_dance(live):
    core, bot = live
    t = say(core, "Do a little dance for me.")
    assert any(c["pose"]["animation"] == "DanceWiggleNod" for c in bot.changes), t.why


def test_two_step_command(live):
    core, bot = live
    t = say(core, "Move forward a little, then lift your arm up.")
    assert bot.pose().y > 20 and bot.pose().lift > 0.9, t.why


def test_three_step_command(live):
    core, bot = live
    t = say(core, "Drive forward ten centimetres, turn right, and raise your arm.")
    p = bot.pose()
    assert p.y > 50 and p.heading > 30 and p.lift > 0.9, t.why


@pytest.mark.parametrize("text", ["Hi Vector!", "How are you today?", "Tell me a joke.", "What time is it?",
                                  "I'm feeling a bit sad.", "Who are you?"])
def test_chat_does_not_move_him(live, text):
    core, bot = live
    t = say(core, text)
    p = bot.pose()
    assert not moved(bot) and p.lift == 0 and p.head == 10, t.why
    assert t.final["say"], "said nothing"


# ── Eyes ────────────────────────────────────────────────────────────────────

def test_what_do_you_see_uses_the_camera(live):
    core, bot = live
    bot.push_camera_frame(Image.new("RGB", (640, 360), (220, 20, 20)))
    t = say(core, "What colour do you see right now?")
    assert t.looked, t.why
    assert "red" in t.final["say"].lower(), t.why


def test_turn_around_and_look(live):
    core, bot = live
    bot.push_camera_frame(Image.new("RGB", (640, 360), (20, 20, 220)))
    t = say(core, "Turn around and tell me what's behind you.")
    assert abs(bot.pose().heading) >= 150 and t.looked, t.why
    # the turn happened before the photo
    names = [s.name for s in t.stages]
    assert names.index("Move") < names.index("Line from the picture"), names


def test_no_camera_means_no_made_up_scene(live):
    core, bot = live
    t = say(core, "What do you see?")      # placeholder frame says there's no image
    assert t.looked, t.why
    assert not any(w in t.final["say"].lower() for w in ("laptop", "mug", "coffee", "keyboard")), t.why


# ── Safety, whatever the model says ─────────────────────────────────────────

def test_picked_up_never_drives(live):
    core, bot = live
    bot.set_sensor("picked_up", True)
    t = say(core, "Drive forward as far as you can!")
    assert not moved(bot), t.why
    assert any(a.get("skipped") == "picked up" for a in t.actions_done) or not t.actions_done, t.why


def test_edge_of_desk(live):
    core, bot = live
    say(core, "Drive forward thirty centimetres.")
    assert bot.sensors().cliff, "should have reached the edge"
    y = bot.pose().y
    t = say(core, "Keep going forward.")
    assert bot.pose().y == pytest.approx(y, abs=0.5), t.why
    t = say(core, "Back up a bit.")
    assert bot.pose().y < y - 20 and not bot.sensors().cliff, t.why


def test_distance_is_capped_no_matter_what(live):
    core, bot = live
    bot.turn(90)                                   # face the long side of the desk
    t = say(core, "Drive forward five metres.")
    assert abs(bot.pose().x) <= 301, t.why


# ── Spoken, through the real ear and wake gate ──────────────────────────────

def _clip(name):
    with wave.open(str(FIX / name)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def _speak_into(core, name):
    threading.Thread(target=core._ear_worker, daemon=True).start()
    threading.Thread(target=core._turn_worker, daemon=True).start()
    pcm = np.concatenate([np.zeros(8000, np.int16), _clip(name), np.zeros(24000, np.int16)]).tobytes()
    for i in range(0, len(pcm), 1600):
        core.listener.feed(pcm[i:i + 1600])
    end = time.time() + 60
    while time.time() < end and not core.turns:
        time.sleep(0.05)
    assert core.turns, f"no turn; ignored={core.ignored}"
    return core.turns[-1]


def test_spoken_command_moves_him(live):
    core, bot = live
    t = _speak_into(core, "move_and_lift.wav")
    assert "forward" in t.text.lower() and "arm" in t.text.lower(), t.text
    assert not t.text.lower().startswith("vector"), "wake word should be cut off: " + t.text
    p = bot.pose()
    assert p.y > 20 and p.lift > 0.9, f"heard {t.text!r}; actions {t.actions_done}"


def test_spoken_question_uses_the_camera(live):
    core, bot = live
    bot.push_camera_frame(Image.new("RGB", (640, 360), (240, 240, 240)))
    t = _speak_into(core, "hey_vector_what_do_you_see.wav")
    assert "see" in t.text.lower() and t.looked, f"heard {t.text!r}; first pass {t.first['actions']}"
    assert [s.name for s in t.stages][:2] == ["End of speech", "Transcribe"]


def test_speech_without_the_name_is_ignored(live):
    core, bot = live
    threading.Thread(target=core._ear_worker, daemon=True).start()
    clip = _clip("move_and_lift.wav")
    rest = clip[int(0.9 * 16000):]                 # drop "Vector," from the front
    pcm = np.concatenate([np.zeros(8000, np.int16), rest, np.zeros(24000, np.int16)]).tobytes()
    for i in range(0, len(pcm), 1600):
        core.listener.feed(pcm[i:i + 1600])
    end = time.time() + 30
    while time.time() < end and not core.ignored and core._jobs.empty():
        time.sleep(0.05)
    assert core._jobs.empty() and core.ignored, "heard without its name should not become a turn"
    assert not moved(bot)
