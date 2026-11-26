"""The lfm3-omni harness with a scripted model: two planners + feel in parallel, then one
speak that knows everything; tool evidence; guards; retries; fallbacks."""

from __future__ import annotations

import json
import time

import pytest
from PIL import Image

from src.agent import LOOK_NOTE, MAX_WORDS, SPEAK_SHOTS
from src.brain import Brain
from tests.conftest import act


@pytest.fixture
def brain(scripted):
    b = Brain(persona=open("prompts/persona.txt").read())
    b.chat = scripted
    return b


def speaks(scripted):
    return [c for c in scripted.calls if c["kind"] == "speak"]


# ── Plan ────────────────────────────────────────────────────────────────────

def test_plan_runs_body_tools_and_feel(brain, scripted):
    scripted.plan = [[act("forward", 5), act("set_timer", 60, "tea")]]
    scripted.feel = ["excited"]
    r = brain.plan("Move forward and set a one minute tea timer")
    assert sorted(c.get("which", c["kind"]) for c in scripted.calls) == ["body", "feel", "tools"]
    assert [a["do"] for a in r.actions] == ["set_timer", "forward"]       # tools first, then the body
    assert r.emotion == "excited" and r.say == ""
    assert [s["name"] for s in r.steps] == ["plan body", "plan tools", "feel"]


def test_plan_calls_run_in_parallel(brain, scripted):
    real = scripted.__call__

    def slow(*a):
        time.sleep(0.2)
        return real(*a)

    brain.chat = slow
    started = time.time()
    brain.plan("Hi")
    assert time.time() - started < 0.45


def test_planners_are_cold(brain, scripted):
    brain.plan("Turn left")
    assert all(c["temperature"] == 0.0 for c in scripted.calls if c["kind"] in ("plan", "feel"))


def test_unknown_actions_dropped_and_capped(brain, scripted):
    scripted.plan = [[act("fly"), act("forward", 5), act("lift_up"), act("dance"), act("back", 2), act("turn_left", 9),
                      act("nod")]]
    r = brain.plan("do lots")
    assert [a["do"] for a in r.actions] == ["forward", "lift_up", "dance", "back", "turn_left"]


def test_one_look(brain, scripted):
    scripted.plan = [[act("look"), act("look"), act("head_up")]]
    assert [a["do"] for a in brain.plan("look look").actions] == ["look", "head_up"]


@pytest.mark.parametrize("said,tool,kept", [
    ("Flip a coin", "flip_coin", True),
    ("Turn around", "flip_coin", False),          # a coin nobody asked for
    ("Back up a bit", "volume_up", False),
    ("I can barely hear you", "volume_up", True),
    ("Set a timer for 5 minutes", "set_timer", True),
    ("Do a little dance", "calculate", False),
    ("What's 6 times 7?", "calculate", True),
    ("Roll a die", "roll_dice", True),
    ("My name is Priya", "remember", True),
    ("Forget my name", "forget", True),
])
def test_tool_needs_evidence_in_what_was_said(brain, scripted, said, tool, kept):
    scripted.plan = [[act(tool)]]
    assert bool(brain.plan(said).actions) is kept


def test_previous_request_shown_only_when_referred_to(brain, scripted):
    scripted.plan = [[act("turn_left", 90)], [], []]
    brain.plan("Turn left")
    brain.plan("Again")
    again = [c for c in scripted.calls if c.get("which") == "body"][-1]["messages"][-1]["content"]
    assert again.startswith('(Previous request: "Turn left" It did: turn_left 90.)') and again.endswith("Again")
    brain.plan("Tell me a joke")
    fresh = [c for c in scripted.calls if c.get("which") == "body"][-1]["messages"][-1]["content"]
    assert fresh == "Tell me a joke"


def test_plan_garbage_means_no_actions(brain, scripted):
    from tests.conftest import fake_response

    def broken(messages, schema, *a):
        if "actions" in schema["properties"]:
            return "not json", fake_response("not json")
        return scripted(messages, schema, *a)

    brain.chat = broken
    assert brain.plan("Move!").actions == []


# ── Speak ───────────────────────────────────────────────────────────────────

def test_speak_once_with_feel_emotion(brain, scripted):
    scripted.speak = [{"emotion": "sassy", "say": "Fine."}]
    r = brain.speak("Hi", emotion="greeting")
    assert (r.emotion, r.say) == ("greeting", "Fine.") and len(speaks(scripted)) == 1


def test_speak_knows_what_the_body_does(brain, scripted):
    brain.speak("Come here", doing="drive forward 5 cm")
    content = speaks(scripted)[0]["messages"][-1]["content"]
    assert "Your body is doing this right now: drive forward 5 cm" in content


def test_speak_states_results(brain, scripted):
    scripted.speak = [{"emotion": "neutral", "say": "391. Easy."}]
    r = brain.speak("17 times 23?", results=["17*23 = 391"])
    assert "391" in speaks(scripted)[0]["messages"][-1]["content"] and r.say == "391. Easy."


def test_memory_results_are_not_recited(brain, scripted):
    brain.speak("I'm learning guitar", results=["remembered: They are learning guitar"])
    content = speaks(scripted)[0]["messages"][-1]["content"]
    assert "You saved this to memory: They are learning guitar" in content and "must state" not in content


def test_memory_is_in_the_system_prompt(brain, scripted):
    brain.speak("What's my name?", memory=["Their name is Priya"])
    assert "Their name is Priya" in speaks(scripted)[0]["messages"][0]["content"]


@pytest.mark.parametrize("bad,why", [
    ({"emotion": "happy", "say": "Move forward a little"}, "repeated the user"),
    ({"emotion": "happy", "say": "As an AI language model I cannot."}, "broke character"),
    ({"emotion": "happy", "say": "It's 3:14 pm."}, "made up a time"),
    ({"emotion": "happy", "say": ""}, "said nothing"),
    ({"emotion": "happy", "say": '{"emotion": "x", "say": "nested"}'}, "wrapped JSON"),
    ({"emotion": "happy", "say": SPEAK_SHOTS[0][2]}, "copied an example"),
])
def test_guard_retries_once_with_a_nudge(brain, scripted, bad, why):
    scripted.speak = [bad, {"emotion": "sassy", "say": "Fine, rolling."}]
    r = brain.speak("Move forward a little", context="It is Thursday 26 November 2026, 7:05 pm.")
    assert r.say == "Fine, rolling."
    calls = speaks(scripted)
    assert len(calls) == 2 and calls[1]["temperature"] > calls[0]["temperature"]
    assert any(why in m["content"] for m in calls[1]["messages"] if m["role"] == "system")
    assert r.steps[0]["guard"].startswith(why)


def test_calling_the_user_vector_is_repaired_without_a_retry(brain, scripted):
    scripted.speak = [{"emotion": "greeting", "say": "Good morning, Vector. Try to be interesting."}]
    r = brain.speak("Good morning!")
    assert r.say == "Good morning. Try to be interesting." and len(speaks(scripted)) == 1


def test_wrong_measurement_is_retried_with_the_truth(brain, scripted):
    scripted.speak = [{"emotion": "sassy", "say": "Fifty-five degrees of sarcasm."},
                      {"emotion": "sassy", "say": "Forty-five degrees, precisely."}]
    r = brain.speak("Rotate 45 degrees right", doing="turn right 45 degrees")
    assert r.say == "Forty-five degrees, precisely."
    nudge = [m["content"] for m in speaks(scripted)[1]["messages"] if m["role"] == "system"][-1]
    assert "what actually happened: turn right 45 degrees" in nudge


def test_the_real_time_is_allowed(brain, scripted):
    scripted.speak = [{"emotion": "neutral", "say": "It's 7:05. Late, for you."}]
    r = brain.speak("What time is it?", context="It is Thursday 26 November 2026, 7:05 pm.")
    assert r.say.startswith("It's 7:05") and len(speaks(scripted)) == 1


def test_denying_the_action_is_caught(brain, scripted):
    scripted.speak = [{"emotion": "sassy", "say": "Nothing to show, nothing to explain."},
                      {"emotion": "excited", "say": "Witness greatness."}]
    assert brain.speak("Dance!", doing="dance").say == "Witness greatness."


def test_unstated_result_is_retried_then_said_plainly(brain, scripted):
    scripted.speak = [{"emotion": "neutral", "say": "Done."}, {"emotion": "neutral", "say": "All set."}]
    r = brain.speak("Set a timer for ten minutes", results=["timer set: 10 minutes"])
    assert r.say == "Timer set: 10 minutes."


def test_number_words_count_as_stating_the_result(brain, scripted):
    scripted.speak = [{"emotion": "neutral", "say": "Ten minutes on the clock."}]
    assert brain.speak("timer", results=["timer set: 10 minutes"]).say == "Ten minutes on the clock."


def test_made_up_weather_gets_an_honest_fallback(brain, scripted):
    scripted.speak = [{"emotion": "happy", "say": "Sunny and warm."}, {"emotion": "happy", "say": "Rain later."}]
    r = brain.speak("What's the weather like?")
    assert "internet" in r.say.lower()


def test_two_bad_drafts_give_a_safe_line(brain, scripted):
    scripted.speak = [{"emotion": "happy", "say": "Move forward"}, {"emotion": "happy", "say": "Move forward."}]
    r = brain.speak("Move forward")
    assert (r.say, r.emotion) == ("Hm. Say that again?", "confused")


def test_bad_drafts_while_moving_still_acknowledge(brain, scripted):
    scripted.speak = [{"emotion": "happy", "say": "Spin"}, {"emotion": "happy", "say": "Spin."}]
    assert brain.speak("Spin", doing="spin a full 360 degrees").say == "Fine. Spin a full 360 degrees."


def test_long_line_trimmed(brain, scripted):
    scripted.speak = [{"emotion": "neutral", "say": " ".join(["This sentence has exactly eight words in it."] * 8)}]
    r = brain.speak("Talk")
    assert len(r.say.split()) <= MAX_WORDS and r.say.endswith(".")


def test_broken_json_recovered(brain, scripted):
    scripted.speak = ['{"emotion": "sassy", "say": "Half a thou']
    r = brain.speak("Hi")
    assert r.say == "Half a thou" and not r.valid


def test_picture_pass(brain, scripted):
    scripted.speak = [{"emotion": "curious", "say": "A cup."}]
    r = brain.speak("What is this?", frame=Image.new("RGB", (800, 600)), emotion="neutral")
    call = speaks(scripted)[0]
    user = call["messages"][-1]
    assert call["images"] and LOOK_NOTE in user["content"] and user["images"][0][:2] == b"\xff\xd8"
    assert r.emotion == "curious"          # a picture can change the face


def test_speak_never_sees_the_body_rules(brain, scripted):
    brain.speak("Hi")
    system = speaks(scripted)[0]["messages"][0]["content"]
    assert "turn_left" not in system and "HOW YOU TALK" in system and 'never "Vector"' in system


def test_history_has_only_emotion_and_line(brain, scripted):
    scripted.speak = [{"emotion": "happy", "say": "Wiggle wiggle."}]
    brain.remember("Dance", brain.speak("Dance"))
    brain.speak("Again")
    past = [m for m in speaks(scripted)[-1]["messages"] if m["role"] == "assistant"][-1]["content"]
    assert set(json.loads(past)) == {"emotion", "say"}


def test_history_capped(brain, scripted):
    for i in range(30):
        brain.remember(f"m{i}", brain.speak(f"m{i}"))
    assert len(brain.history) == 10 and brain.history[0][0] == "m20"


def test_reset_forgets_previous_request(brain, scripted):
    brain.plan("Turn left")
    brain.reset()
    assert brain.agent.last is None and brain.history == []


@pytest.mark.parametrize("user,bad", [
    ("Shut the fuck up.", "Shut up. I'm not going anywhere."),
    ("Get the fuck out of here.", "Get out. I'm not staying."),
    ("I want you to leave right now.", "Leave now. I'm not staying."),
])
def test_parroting_the_user_is_retried(brain, scripted, user, bad):
    scripted.speak = [{"emotion": "angry", "say": bad}, {"emotion": "sassy", "say": "Charming. Try a full sentence."}]
    r = brain.speak(user)
    assert r.say == "Charming. Try a full sentence." and r.steps[0]["guard"].startswith("repeated their words")


@pytest.mark.parametrize("user,ok", [
    ("Good morning!", "Good morning. Try to be interesting."),
    ("Turn left.", "Turning left, as ordered."),
    ("What's my name?", "Priya. Obviously."),
])
def test_normal_replies_are_not_parroting(brain, scripted, user, ok):
    scripted.speak = [{"emotion": "neutral", "say": ok}]
    assert brain.speak(user).say == ok and len(speaks(scripted)) == 1


def test_repeating_himself_is_retried(brain, scripted):
    brain.history = [("Hi", json.dumps({"emotion": "angry", "say": "You're a badass. Stop talking back."}))]
    scripted.speak = [{"emotion": "angry", "say": "I mean, you're a badass. Stop talking back."},
                      {"emotion": "sassy", "say": "Language. My sensors are sensitive."}]
    r = brain.speak("What do you mean?")
    assert r.say == "Language. My sensors are sensitive." and "same thing" in r.steps[0]["guard"]


def test_impossible_promises_are_retried(brain, scripted):
    scripted.speak = [{"emotion": "neutral", "say": "Five minutes. I'll brew it for you."},
                      {"emotion": "neutral", "say": "Five minutes. The kettle is your problem."}]
    r = brain.speak("Set a timer for my tea", results=["timer set for tea: 5 minutes"])
    assert r.say == "Five minutes. The kettle is your problem."


def test_a_failed_line_never_hides_a_result(brain, scripted):
    """Two bad drafts with a timer set: the fallback states the timer, not a chatty comeback."""
    scripted.speak = [{"emotion": "neutral", "say": "Shut up."}, {"emotion": "neutral", "say": "Shut up."}]
    r = brain.speak("shut up and set a timer for five minutes", results=["timer set: 5 minutes"])
    assert r.say == "Timer set: 5 minutes."


def test_chat_fallback_is_a_comeback_not_say_that_again(brain, scripted):
    scripted.speak = [{"emotion": "angry", "say": "Shut up."}, {"emotion": "angry", "say": "Shut up!"}]
    r = brain.speak("Shut the fuck up already")
    from src.agent import _COMEBACKS
    assert r.say in _COMEBACKS


@pytest.mark.parametrize("line", ["Three minutes. I'll start the tea.", "Let me boil the kettle.", "I'll put on some coffee."])
def test_kitchen_promises_are_caught(line):
    from src.agent import _IMPOSSIBLE
    assert _IMPOSSIBLE.search(line)
