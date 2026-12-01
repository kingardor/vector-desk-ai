"""Whole turns through Core: brain (scripted) → face → voice → body, the look loop, the wake
gate, touch, sensors and live settings."""

from __future__ import annotations

import threading
import time

import pytest
from PIL import Image

from src import expressions
from src.robot.base import Sensors
from tests.conftest import act


def say(emotion, line):
    return {"emotion": emotion, "say": line}


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def types(core):
    return [e["type"] for e in core.events]


# ── A plain turn ────────────────────────────────────────────────────────────

def test_typed_turn_end_to_end(make_core, fake_robot, scripted):
    scripted.plan = [[act("forward", 5), act("lift_up")]]
    scripted.feel = ["excited"]
    scripted.speak = [say("bored", "Fine. I do what I'm told.")]
    core = make_core(fake_robot)
    core._turn("typed", "Move forward a little and lift your arm", {})

    t = core.turns[-1]
    assert t.final["say"] == "Fine. I do what I'm told."
    assert t.final["emotion"] == "excited"                       # the feel step owns the face
    assert [a["do"] for a in t.actions_done] == ["forward", "lift_up"]
    assert sorted(scripted.kinds()) == ["feel", "plan", "plan", "speak"]  # 2 planners + feel, then one line

    reply = next(e for e in core.events if e["type"] == "reply")
    assert reply["actions"] == [act("forward", 5), act("lift_up")] and reply["you"].startswith("Move")
    # face colour for the emotion is set before speaking, then the body moves
    e = expressions.emotion("excited")
    assert ("eyes", round(e.hue, 2), round(e.sat, 2)) in fake_robot.calls
    assert fake_robot.motions()[-2:] == [("drive", 50.0), ("lift", 1.0)]


def test_emotion_animation_plays_with_the_reply(make_core, fake_robot, scripted):
    scripted.feel = ["laugh"]
    scripted.speak = [say("laugh", "Ha.")]
    core = make_core(fake_robot)
    core._turn("typed", "Tell me a joke", {})
    assert ("trigger", expressions.trigger_for("laugh")) in fake_robot.calls


def test_turn_record_has_stage_timings(make_core, fake_robot, scripted):
    scripted.plan = [[act("forward", 5)]]
    core = make_core(fake_robot)
    core._turn("typed", "go", {})
    names = [s.name for s in core.turns[-1].stages]
    assert names == ["Plan body", "Plan tools", "Pick face", "Line for the moves", "Voice starts", "Speaking", "Move"]
    assert all(s.seconds >= 0 and s.start >= 0 for s in core.turns[-1].stages)
    assert core.turns[-1].total_s >= max(s.start + s.seconds for s in core.turns[-1].stages) - 0.01


def test_voice_turn_places_pause_and_transcription_first(make_core, fake_robot, scripted):
    core = make_core(fake_robot)
    core._turn("voice", "hello", {"stt_s": 0.2})
    st = core.turns[-1].stages
    assert [s.name for s in st[:2]] == ["End of speech", "Transcribe"]
    assert st[0].seconds == core.settings.end_pause_s and st[1].start == st[0].seconds
    assert core.turns[-1].source == "voice"


def test_push_to_talk_turn_has_no_pause_stage(make_core, fake_robot, scripted):
    core = make_core(fake_robot)
    core._turn("voice", "hello", {"stt_s": 0.1, "push_to_talk": True})
    assert core.turns[-1].source == "push" and core.turns[-1].stages[0].seconds == 0


def test_no_actions_means_no_motion(make_core, fake_robot, scripted):
    scripted.speak = [say("greeting", "A visitor.")]
    core = make_core(fake_robot)
    core._turn("typed", "Hi", {})
    assert [m for m in fake_robot.motions() if m[0] != "trigger"] == []
    assert "Move" not in [s.name for s in core.turns[-1].stages]


def test_history_carries_into_the_next_turn(make_core, fake_robot, scripted):
    scripted.speak = [say("greeting", "A visitor."), say("sassy", "Still here.")]
    core = make_core(fake_robot)
    core._turn("typed", "Hi", {})
    core._turn("typed", "Tell me more.", {})
    speak_msgs = [c for c in scripted.calls if c["kind"] == "speak"][-1]["messages"]
    contents = [m["content"] for m in speak_msgs]
    assert "Hi" in contents and any("A visitor." in c for c in contents)


def test_reset_forgets(make_core, fake_robot, scripted):
    core = make_core(fake_robot)
    core._turn("typed", "Hi", {})
    core.command("reset", {})
    assert core.brain.history == [] and core.events[-1]["type"] == "reset"


def test_context_tells_the_brain_about_its_body(make_core, fake_robot, scripted):
    fake_robot.state = Sensors(battery=0.1, picked_up=True, cliff=True, charging=True)
    core = make_core(fake_robot)
    core._turn("typed", "Go forward", {})
    system = [c for c in scripted.calls if c["kind"] == "speak"][0]["messages"][0]["content"]
    assert "Battery 10% and charging" in system and "holding you" in system and "edge of the desk" in system


# ── Looking ─────────────────────────────────────────────────────────────────

def test_look_runs_prior_moves_then_photographs_then_sees(make_core, fake_robot, scripted):
    fake_robot.frame = Image.new("RGB", (64, 36), (10, 20, 30))
    scripted.plan = [[act("turn_right", 180), act("look"), act("lift_up")]]
    scripted.speak = [say("curious", "A mug. Riveting.")]
    core = make_core(fake_robot)
    core._turn("typed", "Turn around, look, then raise your arm", {})

    order = [c[0] for c in fake_robot.motions() if c[0] in ("turn", "camera", "lift")]
    assert order == ["turn", "camera", "lift"]               # turn BEFORE the photo, lift after
    t = core.turns[-1]
    assert t.looked and t.final["say"] == "A mug. Riveting."  # the line from the picture pass
    see = [c for c in scripted.calls if c["kind"] == "speak" and c["images"]]
    assert len(see) == 1
    assert core.looks[t.id][:2] == b"\xff\xd8"                # stored as JPEG for /look/{id}.jpg
    assert "look" in types(core)
    assert [s.name for s in t.stages if s.name in ("Move", "Line from the picture")] == ["Move", "Line from the picture", "Move"]


def test_look_without_a_frame_does_not_call_vision(make_core, fake_robot, scripted):
    fake_robot.frame = None
    scripted.plan = [[act("look")]]
    scripted.speak = [say("curious", "Let me look.")]
    core = make_core(fake_robot)
    core._turn("typed", "What do you see?", {})
    assert not core.turns[-1].looked
    assert not any(c["images"] for c in scripted.calls)


def test_second_look_is_ignored(make_core, fake_robot, scripted):
    fake_robot.frame = Image.new("RGB", (8, 8))
    scripted.plan = [[act("look"), act("look"), act("forward", 5)]]
    core = make_core(fake_robot)
    core._turn("typed", "look look", {})
    assert [c[0] for c in fake_robot.motions()].count("camera") == 1


def test_abort_before_look_skips_the_photo(make_core, fake_robot, scripted):
    fake_robot.frame = Image.new("RGB", (8, 8))
    scripted.plan = [[act("look")]]
    core = make_core(fake_robot)
    core._abort.set()
    core._turn("typed", "What do you see?", {})
    assert ("camera",) not in fake_robot.calls


def test_look_with_sim_camera_sends_the_webcam_frame(make_core, fast_sim, scripted):
    fast_sim.push_camera_frame(Image.new("RGB", (64, 36), (200, 10, 10)))
    scripted.plan = [[act("look")]]
    scripted.speak = [say("curious", "Something red.")]
    core = make_core(fast_sim)
    core._turn("typed", "What colour is this?", {})
    from io import BytesIO
    seen = Image.open(BytesIO(core.looks[core.turns[-1].id]))
    assert seen.size == (64, 36) and seen.getpixel((5, 5))[0] > 150


# ── Worker, summons, touch ──────────────────────────────────────────────────

@pytest.fixture
def running(make_core):
    def start(robot):
        core = make_core(robot)
        threading.Thread(target=core._turn_worker, daemon=True).start()
        return core
    return start


def test_worker_resets_eyes_and_opens_the_conversation(running, fake_robot, scripted):
    core = running(fake_robot)
    core.command("text", {"text": "Hi"})
    assert wait_for(lambda: core.turns)
    assert wait_for(lambda: core.state == "following" and not core._busy)
    assert fake_robot.calls[-1] == ("eyes", *expressions.IDLE_EYE)
    assert core.follow_until > time.time() and core.follow_kind == "conversation"


def test_bare_summons_answers_without_the_brain(running, fake_robot, scripted):
    core = running(fake_robot)
    core._jobs.put(("voice", "", {}))
    assert wait_for(lambda: any(e["type"] == "reply" for e in core.events))
    assert scripted.calls == [] and core.turns == []
    assert ("trigger", expressions.trigger_for("attentive")) in fake_robot.calls or wait_for(
        lambda: ("trigger", expressions.trigger_for("attentive")) in fake_robot.calls)
    # "Yes?" waits for the request: the next sentence needs no name.
    assert wait_for(lambda: core.state == "following" and not core._busy)
    assert core.follow_until > time.time()


def test_touch_command(running, fake_robot, scripted):
    core = running(fake_robot)
    core.command("touch", {})
    assert wait_for(lambda: any(e["type"] == "reply" and e["source"] == "touch" for e in core.events))
    assert scripted.calls == []
    assert wait_for(lambda: core.state == "following" and not core._busy)


def test_timer_ringing_opens_no_window(running, fake_robot, scripted):
    core = running(fake_robot)
    core._jobs.put(("timer", "tea", {}))
    assert wait_for(lambda: any(e["type"] == "reply" and e["source"] == "timer" for e in core.events))
    assert wait_for(lambda: core.state == "idle" and not core._busy)
    assert core.follow_until <= time.time()


def test_chatter_after_an_answer_is_ignored(running, fake_robot, scripted):
    # Replayed from a real session: after each answer, room chatter used to become a request
    # ("Set." started a timer). Filler never gets in, even mid-conversation.
    core = running(fake_robot)
    core._jobs.put(("voice", "give me a high five", {}))
    assert wait_for(lambda: core.turns and core.state == "following" and not core._busy)
    for chatter in ("Okay.", "Set.", "Uh-huh.", "Bobbleton.", "Yeah.", "Got it."):
        assert core._gate(chatter, {}) is None, chatter
    assert core.follow_until > time.time()                    # filler doesn't close the window
    meta = {}
    assert core._gate("Jesus is gonna belch if you don't perform well.", meta) is not None
    assert meta.get("unnamed")                                # a sentence: up to the model to judge


def test_room_talk_in_the_window_is_dropped(running, fake_robot, scripted, monkeypatch):
    core = running(fake_robot)
    core._jobs.put(("voice", "give me a high five", {}))
    assert wait_for(lambda: core.turns and core.state == "following" and not core._busy)
    window = core.follow_until
    monkeypatch.setattr(core.brain, "addressed", lambda last, heard: 0.02)
    meta = {}
    command = core._gate("Honey, did you feed the cat?", meta)
    core._jobs.put(("voice", command, meta))
    assert wait_for(lambda: core.ignored and core.ignored[-1]["text"] == "Honey, did you feed the cat?")
    assert wait_for(lambda: not core._busy)
    assert len(core.turns) == 1                               # no turn, no reply
    assert core.follow_until == window and core.state == "following"


def test_conversation_carries_on_without_the_name(running, fake_robot, scripted, monkeypatch):
    core = running(fake_robot)
    asked = []
    monkeypatch.setattr(core.brain, "addressed", lambda last, heard: asked.append((last, heard)) or 0.9)
    scripted.speak = [{"emotion": "neutral", "say": "Fine, I'm here."}, {"emotion": "sad", "say": "Meetings. My condolences."}]
    core._jobs.put(("voice", "how's it going", {}))
    assert wait_for(lambda: len(core.turns) == 1 and core.state == "following" and not core._busy)
    meta = {}
    core._jobs.put(("voice", core._gate("Meetings all day.", meta), meta))
    assert wait_for(lambda: len(core.turns) == 2 and not core._busy)
    assert asked == [("Fine, I'm here.", "Meetings all day.")]
    assert core.follow_until > time.time()                    # and it stays open after that answer


@pytest.mark.parametrize("text", ["What are you talking about?", "Why? I'm not going to ask for it.", "I don't get it."])
def test_replies_about_his_line_skip_the_check(running, fake_robot, scripted, monkeypatch, text):
    """The 2B model turned these down as room talk; they're always for him."""
    core = running(fake_robot)
    monkeypatch.setattr(core.brain, "addressed", lambda last, heard: 0.0)
    core._jobs.put(("voice", "how's it going", {}))
    assert wait_for(lambda: len(core.turns) == 1 and core.state == "following" and not core._busy)
    meta = {}
    core._jobs.put(("voice", core._gate(text, meta), meta))
    assert wait_for(lambda: len(core.turns) == 2)


def test_thats_all_ends_the_conversation(running, fake_robot, scripted):
    core = running(fake_robot)
    core._jobs.put(("voice", "okay that's all, thanks", {}))
    assert wait_for(lambda: core.turns and not core._busy)
    assert wait_for(lambda: core.state == "idle") and core.follow_until <= time.time()


def test_moves_run_while_he_speaks(running, fake_robot, scripted, monkeypatch):
    core = running(fake_robot)
    spans = {}

    def slow_speak(text, emotion, engine, abort):
        from src.audio.voice import Spoken
        spans["voice"] = (time.time(), None)
        time.sleep(0.4)
        spans["voice"] = (spans["voice"][0], time.time())
        return Spoken(engine="omni")

    monkeypatch.setattr(core.voice, "speak", slow_speak)
    real_drive = fake_robot.drive
    monkeypatch.setattr(fake_robot, "drive", lambda mm: spans.setdefault("drive", time.time()) and real_drive(mm))
    scripted.plan = [[act("forward", 5)]]
    scripted.speak = [{"emotion": "excited", "say": "Rolling."}]
    core._jobs.put(("voice", "come here", {}))
    assert wait_for(lambda: core.turns and not core._busy)
    assert spans["drive"] < spans["voice"][1]           # the move started before his line ended
    assert ("trigger", expressions.trigger_for("excited")) not in fake_robot.calls   # no clashing animation


def test_a_crashing_turn_does_not_kill_the_worker(running, fake_robot, scripted):
    core = running(fake_robot)
    real = scripted.__call__
    boom = {"n": 0}

    def flaky(*a):
        boom["n"] += 1
        if boom["n"] <= 3:
            raise RuntimeError("ollama down")
        return real(*a)

    core.brain.chat = flaky
    core.command("text", {"text": "one"})
    assert wait_for(lambda: any(e["type"] == "error" for e in core.events))
    core.command("text", {"text": "two"})
    assert wait_for(lambda: core.turns and core.turns[-1].text == "two")


def test_text_is_trimmed_and_capped(make_core, fake_robot):
    core = make_core(fake_robot)
    core.command("text", {"text": "   "})
    core.command("text", {"text": "x" * 2000})
    assert core._jobs.qsize() == 1 and len(core._jobs.get()[1]) == 500


# ── Wake gate ───────────────────────────────────────────────────────────────

def test_gate_needs_the_name(make_core, fake_robot):
    core = make_core(fake_robot)
    assert core._gate("Vector, lift your arm", {}) == "lift your arm"
    assert core._gate("lift your arm", {}) is None
    assert core.ignored[-1]["text"] == "lift your arm"


def test_gate_window_after_yes_takes_one_sentence(make_core, fake_robot):
    core = make_core(fake_robot)
    core.follow_until = time.time() + 5
    assert core._gate("   ", {}) is None and core.follow_until > time.time()   # silence doesn't use it up
    assert core._gate("and now turn left", {}) == "and now turn left"
    assert core._gate("and now turn right", {}) is None                         # one sentence only
    core.follow_until = time.time() - 1
    assert core._gate("and now turn left", {}) is None


def test_gate_strips_the_name_inside_the_window(make_core, fake_robot):
    # "Vector." used to reach the brain as text, which answered "You're Vector...".
    core = make_core(fake_robot)
    core.follow_until = time.time() + 5
    assert core._gate("Vector.", {}) == ""
    core.follow_until = time.time() + 5
    assert core._gate("Vector, what time is it?", {}) == "what time is it?"
    assert core.follow_until == 0.0


def test_gate_push_to_talk_needs_no_name(make_core, fake_robot):
    core = make_core(fake_robot)
    assert core._gate("turn left", {"push_to_talk": True}) == "turn left"


def test_gate_empty_transcript(make_core, fake_robot):
    core = make_core(fake_robot)
    assert core._gate("   ", {"push_to_talk": True}) is None and core.ignored == []


def test_ignored_list_is_capped_and_flags_near_misses(make_core, fake_robot):
    core = make_core(fake_robot)
    for i in range(20):
        core._gate(f"random chatter {i}", {})
    core._gate("I asked Victor yesterday", {})
    assert len(core.ignored) == 12 and core.ignored[-1]["near"] >= 0.8


def test_custom_wake_word_from_settings(make_core, fake_robot):
    core = make_core(fake_robot)
    core.apply_settings({"wake_words": ["buddy"]})
    assert core._gate("Buddy, dance", {}) == "dance" and core._gate("Vector, dance", {}) is None


# ── Ear worker ──────────────────────────────────────────────────────────────

class FakeEar:
    name = "fake"

    def __init__(self, text):
        self.text = text

    def transcribe(self, audio):
        return self.text


def test_utterance_to_turn(make_core, fake_robot, scripted):
    import numpy as np
    core = make_core(fake_robot)
    core.ear = FakeEar("Hey Vector, turn left")
    threading.Thread(target=core._ear_worker, daemon=True).start()
    core._on_utterance(np.zeros(8000, np.float32), {"push_to_talk": False})
    assert wait_for(lambda: not core._jobs.empty())
    source, text, meta = core._jobs.get()
    assert (source, text) == ("voice", "turn left") and meta["stt_s"] >= 0


def test_not_addressed_goes_back_to_idle(make_core, fake_robot):
    import numpy as np
    core = make_core(fake_robot)
    core.ear = FakeEar("so anyway the meeting is at noon")
    threading.Thread(target=core._ear_worker, daemon=True).start()
    core._on_utterance(np.zeros(8000, np.float32), {})
    assert wait_for(lambda: core.state == "idle" and not core._busy)
    assert core._jobs.empty() and core.ignored


# ── Listening, mute, half duplex ────────────────────────────────────────────

def test_mute_closes_the_mic(make_core, fake_robot):
    core = make_core(fake_robot)
    core.command("mute", {"muted": True})
    assert not core.listener.enabled
    core.command("mute", {"muted": False})
    assert core.listener.enabled


def test_mic_closed_only_while_speaking(make_core, fake_robot):
    core = make_core(fake_robot)
    seen = []
    core.voice.speak = lambda *a, **k: seen.append(core.listener.enabled) or __import__(
        "src.audio.voice", fromlist=["Spoken"]).Spoken(engine="off")
    core._busy = True          # thinking/moving: still listening
    core._update_listening()
    assert core.listener.enabled
    core._say("hi", "neutral")
    assert seen == [False] and core.listener.enabled


# ── Sensors loop ────────────────────────────────────────────────────────────

def test_picked_up_while_moving_stops_the_wheels(make_core, fake_robot):
    core = make_core(fake_robot)
    core.state = "acting"
    threading.Thread(target=core._sensor_loop, daemon=True).start()
    fake_robot.state.picked_up = True
    assert wait_for(lambda: ("stop",) in fake_robot.calls, 2)


def test_sensor_changes_are_broadcast_once(make_core, fake_robot):
    core = make_core(fake_robot)
    threading.Thread(target=core._sensor_loop, daemon=True).start()
    assert wait_for(lambda: "sensors" in types(core), 2)
    n = types(core).count("sensors")
    time.sleep(0.6)
    assert types(core).count("sensors") == n                    # nothing changed, nothing sent
    fake_robot.state.battery = 0.5
    assert wait_for(lambda: types(core).count("sensors") == n + 1, 2)


def test_double_tap_on_his_back_summons(make_core, fake_robot):
    core = make_core(fake_robot)
    threading.Thread(target=core._sensor_loop, daemon=True).start()
    for touched in (True, False, True, False):
        fake_robot.state.touched = touched
        time.sleep(0.3)
    assert wait_for(lambda: not core._jobs.empty(), 1)
    assert core._jobs.get()[0] == "touch"


def test_single_tap_does_nothing(make_core, fake_robot):
    core = make_core(fake_robot)
    threading.Thread(target=core._sensor_loop, daemon=True).start()
    fake_robot.state.touched = True
    time.sleep(0.3)
    fake_robot.state.touched = False
    time.sleep(1.5)
    assert core._jobs.empty()


def test_long_press_summons(make_core, fake_robot):
    core = make_core(fake_robot)
    threading.Thread(target=core._sensor_loop, daemon=True).start()
    fake_robot.state.touched = True
    assert wait_for(lambda: not core._jobs.empty(), 3.5)


# ── Settings ────────────────────────────────────────────────────────────────

def test_settings_apply_live_and_persist(make_core, fake_robot, tmp_path):
    core = make_core(fake_robot)
    core.apply_settings({"omni_voice": "female-british-english", "vad_threshold": 0.7, "end_pause_s": 1.2, "follow_up_s": 3})
    assert core.voice.omni_voice == "female-british-english"
    assert core.listener.threshold == 0.7 and core.listener.end_pause_s == 1.2
    assert (tmp_path / "settings.json").exists()
    assert core.events[-1]["type"] == "settings"


@pytest.mark.parametrize("patch,field,expected", [
    ({"vad_threshold": 5}, "vad_threshold", 0.9),
    ({"end_pause_s": 0}, "end_pause_s", 0.2),
    ({"follow_up_s": 999}, "follow_up_s", 30.0),
    ({"omni_voice": "pirate"}, "omni_voice", "male-american-english"),
    ({"voice": "kazoo"}, "voice", "off"),
    ({"wake_words": []}, "wake_words", ["vector"]),
    ({"wake_words": ["  Buddy ", "", 3]}, "wake_words", ["buddy"]),
])
def test_settings_are_validated(make_core, fake_robot, patch, field, expected):
    core = make_core(fake_robot)
    core.apply_settings(patch)
    assert getattr(core.settings, field) == expected


def test_persona_edit_and_reset(make_core, fake_robot):
    core = make_core(fake_robot)
    core.apply_settings({"persona": "You are a toaster."})
    assert core.brain.persona == "You are a toaster." and core.settings.to_dict()["persona_edited"]
    core.apply_settings({"persona": None})
    assert "Vector" in core.brain.persona and not core.settings.to_dict()["persona_edited"]


def test_model_info(make_core, fake_robot, scripted, monkeypatch):
    core = make_core(fake_robot)
    monkeypatch.setattr(core.brain, "available", lambda: True)
    assert core.model_info()["turns"] == 0 and core.model_info()["think_s"] is None
    core._turn("typed", "Hi", {})
    info = core.model_info()
    assert info["id"] == "lfm3-omni" and info["available"] and info["turns"] == 1 and info["think_s"] >= 0


def test_sim_controls_only_reach_a_sim(make_core, fake_robot, fast_sim):
    make_core(fake_robot).command("sim", {"name": "picked_up", "value": True})   # ignored, no error
    core = make_core(fast_sim)
    core.command("sim", {"name": "picked_up", "value": True})
    assert fast_sim.sensors().picked_up


def test_snapshot_is_complete(make_core, fast_sim, monkeypatch):
    core = make_core(fast_sim)
    monkeypatch.setattr(core.brain, "available", lambda: False)
    snap = core.snapshot()
    for key in ("mode", "state", "settings", "model", "emotions", "turns", "ignored", "ready", "pose", "sensors"):
        assert key in snap
    assert snap["mode"] == "sim" and snap["pose"]["x"] == 0


# ── Pet features: tools, gestures, sleep, volume, timers, stop ───────────────

def speak_calls(scripted):
    return [c for c in scripted.calls if c["kind"] == "speak"]


def test_tool_result_goes_into_the_line(make_core, fake_robot, scripted):
    scripted.plan = [[act("calculate", 0, "17*23")]]
    scripted.speak = [say("sassy", "391. Obviously.")]
    core = make_core(fake_robot)
    core._turn("typed", "What's 17 times 23?", {})
    t = core.turns[-1]
    assert t.final["say"] == "391. Obviously."
    assert t.actions_done[0]["result"].endswith("= 391")
    line = speak_calls(scripted)[0]["messages"][-1]["content"]
    assert "391" in line and "must state clearly" in line
    assert "Tools" in [s.name for s in t.stages] and "Line with result" in [s.name for s in t.stages]


def test_always_one_line_per_turn(make_core, fake_robot, scripted):
    scripted.plan = [[act("forward", 5), act("calculate", 0, "2+2")]]
    scripted.speak = [say("sassy", "Four. Driving now.")]
    core = make_core(fake_robot)
    core._turn("typed", "what's 2+2, and drive forward", {})
    assert len(speak_calls(scripted)) == 1


def test_timer_set_check_cancel(make_core, fake_robot, scripted):
    core = make_core(fake_robot)
    scripted.plan = [[act("set_timer", 300, "pasta")]]
    core._turn("typed", "Set a pasta timer for five minutes", {})
    assert [t.label for t in core.timers.active()] == ["pasta"]
    assert core.turns[-1].actions_done[0]["result"] == "timer set for pasta: 5 minutes"
    assert "Timers running: pasta" in core._context()
    scripted.plan = [[act("check_timers")]]
    core._turn("typed", "How long left?", {})
    assert core.turns[-1].actions_done[0]["result"] in ("pasta: 5 minutes left", "pasta: 4 minutes 59 seconds left")
    scripted.plan = [[act("cancel_timer", 0, "pasta")]]
    core._turn("typed", "Cancel it", {})
    assert core.timers.active() == [] and "cancelled the pasta timer" in core.turns[-1].actions_done[0]["result"]


def test_timer_without_duration_asks(make_core, fake_robot, scripted):
    scripted.plan = [[act("set_timer", 0, "")]]
    core = make_core(fake_robot)
    core._turn("typed", "Set a timer", {})
    assert core.timers.active() == [] and "ask how long" in core.turns[-1].actions_done[0]["result"]


def test_timer_rings_out_loud(running, fake_robot, scripted):
    core = running(fake_robot)
    core.timers.set(0.2, "tea")
    assert wait_for(lambda: any(e["type"] == "reply" and e["source"] == "timer" for e in core.events), 3)
    line = next(e for e in core.events if e["type"] == "reply" and e["source"] == "timer")["say"]
    assert "tea" in line or "Time's up" in line
    assert any(e["type"] == "timers" for e in core.events)


def test_remember_then_use_it(make_core, fake_robot, scripted):
    core = make_core(fake_robot)
    scripted.plan = [[act("remember", 0, "Their name is Sam")]]
    core._turn("typed", "My name is Sam, remember it", {})
    assert core.memory.facts == ["Their name is Sam"]
    core._turn("typed", "What's my name?", {})
    system = speak_calls(scripted)[-1]["messages"][0]["content"]
    assert "WHAT YOU REMEMBER ABOUT THE USER" in system and "Their name is Sam" in system
    scripted.plan = [[act("forget", 0, "name")]]
    core._turn("typed", "Forget my name", {})
    assert core.memory.facts == []


def test_memory_survives_restart(make_core, fake_robot, scripted, tmp_path):
    scripted.plan = [[act("remember", 0, "They hate mornings")]]
    make_core(fake_robot)._turn("typed", "Remember I hate mornings", {})
    assert make_core(fake_robot).memory.facts == ["They hate mornings"]


def test_forget_fact_from_the_lab(make_core, fake_robot):
    core = make_core(fake_robot)
    core.memory.remember("a"), core.memory.remember("b")
    core.command("forget_fact", {"index": 0})
    assert core.memory.facts == ["b"] and core.events[-1] == {"type": "memory", "memory": ["b"]}


@pytest.mark.parametrize("do,said,expected", [
    ("flip_coin", "flip a coin", "the coin landed on"), ("roll_dice", "roll a die", "on a 6-sided die"),
    ("pick_number", "pick a number", "(from 1 to 10)"), ("pick_number", "pick a number up to 100", "(from 1 to 100)")])
def test_chance_tools(make_core, fake_robot, scripted, do, said, expected):
    scripted.plan = [[act(do, 42)]]          # the model's 42 loses to the 100 the user said
    if "100" not in said:
        scripted.plan = [[act(do)]]
    core = make_core(fake_robot)
    core._turn("typed", said, {})
    assert expected in core.turns[-1].actions_done[0]["result"]


def test_volume(make_core, fake_robot, scripted):
    calls = []
    fake_robot.set_volume = calls.append
    core = make_core(fake_robot)
    scripted.plan = [[act("volume_up")]]
    core._turn("typed", "Louder", {})
    assert core.settings.volume == 1.0 and calls == [1.0] and core.voice.volume == 1.0
    scripted.plan = [[act("volume_up")]]
    core._turn("typed", "Even louder", {})
    assert core.settings.volume == 1.0
    scripted.plan = [[act("volume_down")]] * 1
    core._turn("typed", "Quieter", {})
    assert core.settings.volume == 0.75


@pytest.mark.parametrize("do,expected", [
    ("nod", [("head", 30), ("head", 0), ("head", 30), ("head", 10)]),
    ("wave", [("lift", 1.0), ("lift", 0.4), ("lift", 1.0), ("lift", 0.0)]),
    ("shake_head", [("turn", 20), ("turn", -40), ("turn", 20)]),
    ("spin", [("turn", 360)]),
    ("look_around", [("turn", 60), ("turn", -120), ("turn", 60)]),
])
def test_gestures(make_core, fake_robot, do, expected):
    from src.core import Turn
    core = make_core(fake_robot)
    core._act([act(do)], Turn(id=1, at=0, source="typed", text=""))
    assert fake_robot.motions() == expected


def test_wheel_gestures_blocked_when_picked_up(make_core, fake_robot):
    from src.core import Turn
    fake_robot.state.picked_up = True
    core = make_core(fake_robot)
    t = Turn(id=1, at=0, source="typed", text="")
    core._act([act("spin"), act("shake_head"), act("nod"), act("go_home")], t)
    assert fake_robot.motions() == [("head", 30), ("head", 0), ("head", 30), ("head", 10)]
    assert [a.get("skipped") for a in t.actions_done] == ["picked up", "picked up", None, "picked up"]


def test_go_home_on_sim(make_core, fast_sim, scripted):
    fast_sim.drive(100)
    scripted.plan = [[act("go_home")]]
    core = make_core(fast_sim)
    core._turn("typed", "Go back to your charger", {})
    s = fast_sim.sensors()
    assert s.on_charger and s.charging and fast_sim.pose().y == pytest.approx(-150, abs=2)
    assert "sitting on your charger" in core._context()


def test_sleep_and_wake(running, fake_robot, scripted):
    core = running(fake_robot)
    scripted.plan = [[act("sleep")]]
    core.command("text", {"text": "Go to sleep"})
    assert wait_for(lambda: core.sleeping and core.state == "sleeping")
    assert core.follow_until == 0 and ("trigger", expressions.trigger_for("sleepy")) in fake_robot.calls
    core.command("text", {"text": "Wake up"})
    assert wait_for(lambda: len(core.turns) == 2 and not core._busy)
    assert not core.sleeping
    system = speak_calls(scripted)[-1]["messages"][0]["content"]
    assert "just got woken up" in system


def test_touch_wakes_him(running, fake_robot, scripted):
    core = running(fake_robot)
    core.sleeping = True
    core.command("touch", {})
    assert wait_for(lambda: not core.sleeping and any(e.get("source") == "touch" for e in core.events))


def test_context_has_the_real_clock(make_core, fake_robot):
    import re as _re
    assert _re.match(r"It is \w+day \d+ \w+ \d{4}, \d{1,2}:\d{2} [ap]m\.", make_core(fake_robot)._context())


def test_stop_while_moving_aborts_immediately(make_core, fake_robot, scripted):
    import numpy as np
    core = make_core(fake_robot)
    core.ear = FakeEar("Vector, stop!")
    core._turn_running = True
    threading.Thread(target=core._ear_worker, daemon=True).start()
    core._on_utterance(np.zeros(8000, np.float32), {})
    assert wait_for(lambda: core._abort.is_set())
    assert ("stop",) in fake_robot.calls and core._jobs.empty()
    assert any(e["type"] == "stopped" for e in core.events)


def test_stop_when_idle_is_just_a_turn(make_core, fake_robot, scripted):
    import numpy as np
    core = make_core(fake_robot)
    core.ear = FakeEar("Vector, stop!")
    threading.Thread(target=core._ear_worker, daemon=True).start()
    core._on_utterance(np.zeros(8000, np.float32), {})
    assert wait_for(lambda: not core._jobs.empty())
    assert not core._abort.is_set()


def test_again_uses_the_previous_request(make_core, fake_robot, scripted):
    scripted.plan = [[act("turn_left", 90)], [act("turn_left", 90)]]
    core = make_core(fake_robot)
    core._turn("typed", "Turn left", {})
    core._turn("typed", "Again", {})
    body_plan = [c for c in scripted.calls if c.get("which") == "body"][-1]["messages"][-1]["content"]
    assert body_plan == '(Previous request: "Turn left" It did: turn_left 90.) Again'


def test_snapshot_has_pet_state(make_core, fake_robot, monkeypatch):
    core = make_core(fake_robot)
    monkeypatch.setattr(core.brain, "available", lambda: True)
    core.timers.set(60, "x")
    core.memory.remember("They like cats")
    snap = core.snapshot()
    assert snap["timers"][0]["label"] == "x" and snap["memory"] == ["They like cats"] and snap["sleeping"] is False


def test_say_that_again_repeats_exactly_without_the_model(make_core, fake_robot, scripted):
    scripted.speak = [say("sassy", "Bold of you to assume I care.")]
    core = make_core(fake_robot)
    core._turn("typed", "Do you care about me?", {})
    calls = len(scripted.calls)
    core._turn("typed", "Sorry, can you say that again?", {})
    assert core.turns[-1].final["say"] == "Bold of you to assume I care." and len(scripted.calls) == calls


def test_own_line_echo_is_cut_from_the_transcript(make_core, fake_robot):
    core = make_core(fake_robot)
    core._last_said = "Yes?"
    assert core._strip_own_echo("Yes? Turn left.") == "Turn left."
    assert core._strip_own_echo("yes, turn left") == "turn left"
    assert core._strip_own_echo("Yes?") == ""
    assert core._strip_own_echo("Yesterday was long.") == "Yesterday was long."
    core._last_said = "What now?"
    assert core._strip_own_echo("What now? Anything.") == "Anything."
    assert core._strip_own_echo("What is that?") == "What is that?"


def test_what_was_my_last_question_is_answered_from_the_conversation(running, fake_robot, scripted):
    core = running(fake_robot)
    scripted.speak = [{"emotion": "curious", "say": "New Delhi."},
                      {"emotion": "sassy", "say": "You asked about the capital of India. Keep up."}]
    core._jobs.put(("voice", "what's the capital of India?", {}))
    assert wait_for(lambda: len(core.turns) == 1 and not core._busy)
    core._jobs.put(("voice", "what was my last question?", {}))
    assert wait_for(lambda: len(core.turns) == 2 and not core._busy)
    user = [c for c in scripted.calls if c["kind"] == "speak"][-1]["messages"][-1]["content"]
    assert 'their last question was: "what\'s the capital of India?"' in user


def test_his_name_anywhere_in_the_window_skips_the_check(running, fake_robot, scripted):
    core = running(fake_robot)
    core._jobs.put(("voice", "how's it going", {}))
    assert wait_for(lambda: core.turns and core.state == "following" and not core._busy)
    meta = {}
    assert core._gate("What is my noise question vector?", meta) is not None and not meta.get("unnamed")


def test_before_that_steps_back(running, fake_robot, scripted):
    core = running(fake_robot)
    for q in ("what's two plus two?", "what's the capital of India?", "what was my last question?",
              "and what did I ask before that?"):
        core._jobs.put(("voice", q, {}))
        assert wait_for(lambda: core.turns and core.turns[-1].text == q and not core._busy)
    notes = [c["messages"][-1]["content"] for c in scripted.calls
             if c["kind"] == "speak" and "their last question was" in c["messages"][-1]["content"]]
    assert 'their last question was: "what\'s the capital of India?"' in notes[0]
    assert 'their last question was: "what\'s two plus two?"' in notes[-1]
