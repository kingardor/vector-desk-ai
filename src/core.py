"""The orchestrator: ears → wake gate → brain (→ eyes → brain) → voice + body.

One turn at a time, on one worker thread. Every stage is timed and kept in a `Turn` record,
which is what the Lab's turn list and latency waterfall draw.

Fixes against the old app.py, each found in the code sweep:
- mute flushed nothing, so speech piled up while muted and played back afterwards: audio is
  now dropped at the listener while muted or while Vector talks (half duplex).
- "listening" after a bare wake word never timed out: it's a one-sentence window with a deadline.
  Only a bare "Vector?" or a tap opens it. An open window after every reply turned room chatter
  ("Okay.", "Uh-huh.", "Set.") into requests, and each answer reopened it.
- an attentive-animation thread was spawned per utterance, overlapping each other: one, only
  when he's actually addressed.
- the thinking animation loop was joined with a 5 s timeout after every reply, adding up to
  5 s of dead air: the eyes dim instead.
- action threads were never joined and timed motors had no `finally` stop: motion is
  sequential, bounded (`robot.base`), checked against the cliff/picked-up sensors before every
  step, and abortable.
"""

from __future__ import annotations

import io
import json
import itertools
import logging
import queue
import random
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
from PIL import Image

from src import expressions
from src.audio.asr import Ear
from src.audio.listener import Listener
from src.audio.voice import Voice
from src.audio.wake import WakeMatcher, tokens
from src.brain import BODY, TOOLS, Brain, Reply
from src import tools
from src.robot import Robot
from src.settings import DATA_DIR, Settings

log = logging.getLogger("core")

#: A tap on his back (or the Talk view's face) with nothing said gets one of these.
TOUCH_LINES = [
    ("sassy", "Oh, so now you want to talk."),
    ("curious", "You poked me. I'm awake. What do you want?"),
    ("sassy", "My sensors are not a snooze button. What is it?"),
    ("surprised", "Human contact detected. State your purpose."),
    ("love", "Touch detected. Affection protocols, activating."),
]
SUMMONED_LINES = [("curious", "Yes?"), ("sassy", "What now?"), ("curious", "I'm listening.")]
TIMER_LINES = ["Your {label}timer is done.", "Time's up{for_label}.", "Ding. That's your {label}timer.",
               "Hey. Your {label}timer just went off."]
STOP_WORDS = re.compile(r"^\W*(?:(?:hey|ok|okay)\W+)?(?:(?:vector|victor)\W+)?"
                        r"(?:stop|halt|freeze|wait|stop it|stop moving|stop that|enough|cancel that)\W*$", re.I)
SLEEP_EYE = (0.62, 0.15)
THINKING_EYE = (0.85, 0.3)
MAX_TURNS_KEPT = 60
MAX_IGNORED_KEPT = 12
#: In the conversation window, a sentence without his name less likely than this to be for him
#: is room talk. On 32 labelled follow-ups: no real reply dropped (with `_ALWAYS_FOR_HIM`),
#: 2 of 13 asides let in ("Can you send me that link on Slack?" sounds like it's for him).
#: At 0.3, "Honey, did you feed the cat?" got in after a vague line of his, and his answer to
#: it then made the next real replies look like they weren't for him.
ADDRESSED_MIN = 0.4
#: Backchannel and filler: never a request, even inside the window ("Okay.", "Uh-huh.", "Set.").
_FILLER = {"okay", "ok", "k", "uh", "huh", "uh-huh", "mhm", "mm", "mmm", "hmm", "hm", "um", "yeah", "yep", "yup",
           "right", "cool", "nice", "wow", "oh", "ah", "aha", "lol", "haha", "ha", "alright", "sure", "set",
           "got", "it", "i", "see", "so", "well", "fine", "great", "good"}
#: One-word sentences that do mean something to him after he speaks.
_SHORT_OK = {"yes", "no", "nope", "why", "what", "how", "when", "where", "who", "really", "again", "more",
             "anything", "nothing", "please", "thanks", "stop", "louder", "quieter", "faster", "slower", "left",
             "right", "up", "down", "spin", "dance", "seriously", "explain"}
#: Ends the conversation: answer it, then his name is needed again.
_ENDS = re.compile(r"^\W*(?:(?:ok(?:ay)?|alright|thanks|thank you)\W+)*(?:that'?s (?:all|it|enough)|never ?mind|"
                   r"bye|good ?bye|see you|good ?night|later|stop listening|leave me alone|we'?re done|i'?m done)\b", re.I)
#: Always taken in the window, whatever the check says: about his last line, or "why?".
_ALWAYS_FOR_HIM = re.compile(r"^\W*(?:why|how come)\b", re.I)


@dataclass
class Stage:
    name: str
    kind: str          # pause | stt | llm | say | move
    start: float       # seconds from the turn's origin
    seconds: float


@dataclass
class Turn:
    id: int
    at: float
    source: str                         # voice | push | typed | touch
    text: str
    heard: str = ""                     # voice: the raw transcript, before the name and any echo were cut
    stages: list[Stage] = field(default_factory=list)
    first: dict | None = None
    final: dict | None = None
    looked: bool = False
    spoken: dict | None = None
    actions_done: list[dict] = field(default_factory=list)
    total_s: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _is_filler(text: str) -> bool:
    """Backchannel or a stray word: never a request on its own, even mid-conversation."""
    words = re.findall(r"[a-z']+", text.lower().replace("-", " "))
    if not words:
        return True
    if all(w in _FILLER or w == "huh" for w in words):
        return True
    return len(words) == 1 and words[0] not in _SHORT_OK


def _asks_meaning(text: str) -> bool:
    from src.agent import _ASKS_MEANING
    return bool(_ASKS_MEANING.search(text))


class Core:
    def __init__(self, robot: Robot, settings: Settings, emit: Callable[[dict], None],
                 audio_send: Callable[[str, object], bool], ollama_host: str | None = None,
                 memory_path=None) -> None:
        self.robot = robot
        self.settings = settings
        self._emit = emit
        self.brain = Brain(persona=settings.persona_text(), host=ollama_host)
        self.voice = Voice(robot, audio_send, omni_voice=settings.omni_voice, model=self.brain.model)
        self.ear = Ear(self.brain.client, self.brain.model)
        self.wake = WakeMatcher(settings.wake_words)
        self.listener = Listener(self._on_utterance, self._on_listener_event,
                                 threshold=settings.vad_threshold, end_pause_s=settings.end_pause_s)

        self.memory = tools.Memory(memory_path or DATA_DIR / "memory.json")
        self.timers = tools.Timers(on_done=lambda t: self._jobs.put(("timer", t.label, {})),
                                   on_change=lambda: self._emit({"type": "timers", "timers": self.timer_list()}))
        self.sleeping = False
        self._last_said = ""
        self._history_steps = 0             # how far back "what did I ask before that?" has gone
        self.follow_kind = "summons"        # summons: one sentence after "Yes?"; conversation: until quiet
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="core")
        self.voice.volume = settings.volume

        self.turns: list[Turn] = []
        self.ignored: list[dict] = []
        self.looks: dict[int, bytes] = {}
        self.state = "starting"
        self.muted = False
        self.follow_until = 0.0
        self.ready = "loading"

        self._ids = itertools.count(1)
        self._jobs: queue.Queue = queue.Queue()
        self._ear_jobs: queue.Queue = queue.Queue()
        self._abort = threading.Event()
        self._busy = False
        self._turn_running = False
        #: Half duplex: the mic is closed only while he is talking, so he never hears himself,
        #: but you can speak again as soon as he's done (even while he's still moving).
        self._speaking = False
        robot.on_change = lambda change: self._emit({"type": "robot", **change})

    # ── Lifecycle ───────────────────────────────────────────────────────────

    def start(self) -> None:
        self.robot.connect()
        expressions.resolve_triggers(self.robot.animation_triggers())
        self.robot.set_eyes(*expressions.IDLE_EYE)
        for target, name in ((self._turn_worker, "turns"), (self._ear_worker, "ear"),
                             (self._sensor_loop, "sensors"), (self._warm_up, "warm-up")):
            threading.Thread(target=target, name=name, daemon=True).start()
        self._set_state("idle")

    def stop(self) -> None:
        self._abort.set()
        self.robot.disconnect()

    def _warm_up(self) -> None:
        """Load the model and touch each of its three jobs, so the first real turn doesn't pay."""
        try:
            self.brain.warm_up()
            self.ear.warm_up()
            if self.settings.voice == "omni":
                self.voice.warm_up()
            self.ready = "ready"
        except Exception as e:  # noqa: BLE001 — Ollama down, model not pulled
            self.ready = f"error: {e}"[:160]
            log.warning("warm-up failed: %s", e)
        self._emit({"type": "ready", "ready": self.ready, "model": self.model_info()})

    # ── Snapshot for a newly connected page ─────────────────────────────────

    def snapshot(self) -> dict:
        pose = self.robot.pose()
        return {
            "type": "snapshot",
            "mode": self.robot.kind,
            "state": self.state,
            "muted": self.muted,
            "follow_until": self.follow_until,
            "settings": self.settings.to_dict(),
            "model": self.model_info(),
            "timers": self.timer_list(),
            "memory": self.memory.facts,
            "sleeping": self.sleeping,
            "emotions": expressions.ui_table(),
            "turns": [t.to_dict() for t in self.turns[-30:]],
            "ignored": self.ignored,
            "ready": self.ready,
            "voice_status": self.voice.status(),
            "pose": pose.to_dict() if pose else None,
            "sensors": self.robot.sensors().to_dict(),
            "live_camera": bool(getattr(self.robot, "has_live_camera", lambda: True)()),
        }

    def timer_list(self) -> list[dict]:
        return [t.to_dict() for t in self.timers.active()]

    def model_info(self) -> dict:
        """For the Lab: is the model there, and how fast has it been on real turns."""
        think = [t.first["seconds"] for t in self.turns if t.first]
        heard = [t.spoken["first_audio_s"] for t in self.turns if t.spoken and t.spoken.get("first_audio_s")]
        med = lambda xs: round(statistics.median(xs), 2) if xs else None  # noqa: E731
        return {"id": self.brain.model, "available": self.brain.available(), "turns": len(self.turns),
                "think_s": med(think), "voice_s": med(heard)}

    # ── Commands from the page ──────────────────────────────────────────────

    def command(self, cmd: str, data: dict) -> None:
        if cmd == "text":
            text = str(data.get("text", "")).strip()[:500]
            if text:
                self._jobs.put(("typed", text, {}))
        elif cmd == "touch":
            self._jobs.put(("touch", "", {}))
        elif cmd == "mute":
            self.muted = bool(data.get("muted", not self.muted))
            self._update_listening()
            self._emit({"type": "mute", "muted": self.muted})
        elif cmd == "abort":
            self._abort.set()
            self.robot.stop()
        elif cmd == "reset":
            self.brain.reset()
            self._emit({"type": "reset"})
        elif cmd == "settings":
            self.apply_settings(data.get("patch") or {})
        elif cmd == "sim" and hasattr(self.robot, "set_sensor"):
            self.robot.set_sensor(str(data.get("name")), data.get("value"))
        elif cmd == "forget_fact":
            self.memory.remove(int(data.get("index", -1)))
            self._emit({"type": "memory", "memory": self.memory.facts})
        elif cmd == "cancel_timer":
            for t in self.timers.active():
                if t.id == data.get("id"):
                    self.timers.cancel(t.label or "")
        elif cmd == "ptt":
            (self.listener.ptt_start if data.get("on") else self.listener.ptt_stop)()

    def apply_settings(self, patch: dict) -> None:
        changed = self.settings.update(patch)
        s = self.settings
        if "omni_voice" in changed:
            self.voice.omni_voice = s.omni_voice
        if "volume" in changed:
            self._set_volume(s.volume)
        if "wake_words" in changed:
            self.wake = WakeMatcher(s.wake_words)
        if {"vad_threshold", "end_pause_s"} & set(changed):
            self.listener.configure(s.vad_threshold, s.end_pause_s)
        if "persona" in changed:
            self.brain.persona = s.persona_text()
        self._emit({"type": "settings", "settings": s.to_dict(), "voice_status": self.voice.status()})

    # ── Hearing ─────────────────────────────────────────────────────────────

    def _update_listening(self) -> None:
        self.listener.set_enabled(not self.muted and not self._speaking, hold=self._speaking and not self.muted)

    def _on_listener_event(self, event: str) -> None:
        if event == "hearing" and not self._busy:
            self._set_state("hearing")
        elif event == "idle" and self.state == "hearing":
            self._set_state(self._resting_state())

    def _on_utterance(self, audio: np.ndarray, meta: dict) -> None:
        # Called on the server's event loop: hand off to the ear thread.
        self._busy = True
        self._set_state("transcribing")
        self._ear_jobs.put((audio, meta))

    def _ear_worker(self) -> None:
        while True:
            audio, meta = self._ear_jobs.get()
            started = time.time()
            try:
                text = self.ear.transcribe(audio)
            except Exception as e:  # noqa: BLE001
                log.warning("transcription failed: %s", e)
                text = ""
            stt_s = time.time() - started
            meta = {**meta, "stt_s": round(stt_s, 3), "heard": text}
            if self._turn_running and STOP_WORDS.match(text):
                # "Vector, stop!" while he's moving or talking: act now, don't queue a turn.
                self._abort.set()
                self.robot.stop()
                self._emit({"type": "stopped", "text": text})
                self._busy = self._turn_running
                continue
            text = self._strip_own_echo(text)
            command = self._gate(text, meta)
            if command is None:
                self._busy = False
                self._set_state(self._resting_state())
                continue
            self._jobs.put(("voice", command, meta))

    def _strip_own_echo(self, text: str) -> str:
        """The listener keeps a little audio from while he spoke, so a transcript can open with his
        own last line ("Yes? Turn left."), especially from the robot's speaker. Cut it off."""
        said = re.findall(r"[a-z0-9']+", (self._last_said or "").lower())
        if not said or not text:
            return text
        m = re.match(r"^\W*" + r"\W+".join(map(re.escape, said)) + r"(?![a-z0-9'])\W*", text, re.I)
        return text[m.end():] if m else text

    def _gate(self, text: str, meta: dict) -> str | None:
        """Was this said to Vector? Returns the request, "" for a bare summons, None if not.

        A conversation starts with his name. After that it can carry on without it:
        - after a bare "Vector?" or a tap he answered "Yes?", so the next sentence is his;
        - after he answers, for `follow_up_s` seconds, the next sentence without his name is
          taken too, unless it's filler ("Okay.", "Uh-huh.") or, once the turn starts, the model
          judges it was said to someone else (see `_turn`). Each answer reopens the window,
          so a conversation keeps going until you stop talking or say "that's all"."""
        text = text.strip()
        if not text:
            return None
        if meta.get("push_to_talk"):
            return text
        command = self.wake.match(text)
        if command is None and time.time() < self.follow_until:
            if self.follow_kind == "summons":
                command = text
            elif not _is_filler(text):
                # His name anywhere ("What was my last question, Vector?") settles it; otherwise
                # it's checked against his last line when the turn starts.
                if not any(self.wake.is_name(t) for t in tokens(text)):
                    meta["unnamed"] = True
                command = text
            else:
                return None                     # filler: ignored, and the window stays open
        if command is not None:
            if not meta.get("unnamed"):
                self.follow_until = 0.0         # the turn's answer decides what comes next
            return command
        self._ignore(text, near=self.wake.nearest(text))
        return None

    def _ignore(self, text: str, near: float = 0.0) -> None:
        # Kept in memory only (never written to disk) so the Lab can show near misses.
        self.ignored.append({"text": text, "near": round(near, 2), "at": time.time()})
        del self.ignored[:-MAX_IGNORED_KEPT]
        self._emit({"type": "ignored", "ignored": self.ignored})

    def _resting_state(self) -> str:
        if self.muted:
            return "muted"
        if self.sleeping:
            return "sleeping"
        return "following" if time.time() < self.follow_until else "idle"

    # ── Turns ───────────────────────────────────────────────────────────────

    def _turn_worker(self) -> None:
        while True:
            source, text, meta = self._jobs.get()
            summons = source == "touch" or (source == "voice" and text == "")
            answered = False
            self._busy = self._turn_running = True
            self._abort.clear()
            try:
                if source == "timer":
                    self._timer_rang(text)
                elif summons:
                    self._wake_if_sleeping()
                    self._summoned(touch=source == "touch")
                else:
                    answered = self._turn(source, text, meta)
            except Exception as e:  # noqa: BLE001 — one bad turn must not kill the worker
                log.exception("turn failed")
                self._emit({"type": "error", "message": f"{type(e).__name__}: {e}"[:200]})
            finally:
                self.robot.set_eyes(*(SLEEP_EYE if self.sleeping else expressions.IDLE_EYE))
                self._speaking = False
                # "Yes?" waits for one sentence; an answer keeps the conversation open. Not after a
                # timer, while asleep, after "that's all", or when the sentence wasn't for him
                # (then the window he had stays as it was).
                if answered is None:
                    pass
                elif self.sleeping or not (summons or answered) or (answered and _ENDS.search(text)):
                    self.follow_until = 0.0
                else:
                    self.follow_kind = "summons" if summons else "conversation"
                    self.follow_until = time.time() + self.settings.follow_up_s
                self._busy = self._turn_running = False
                self._update_listening()
                self._set_state(self._resting_state())

    def _summoned(self, touch: bool) -> None:
        self._set_state("speaking")
        threading.Thread(target=self.robot.play_trigger, args=(expressions.trigger_for("attentive"),),
                         daemon=True).start()
        emotion, line = random.choice(TOUCH_LINES if touch else SUMMONED_LINES)
        self._emit({"type": "reply", "turn": None, "emotion": emotion, "say": line, "actions": [],
                    "you": None, "source": "touch" if touch else "voice"})
        self.robot.set_eyes(expressions.emotion(emotion).hue, expressions.emotion(emotion).sat)
        self._say(line, emotion)

    def _turn(self, source: str, text: str, meta: dict) -> None:
        origin = time.time()
        turn = Turn(id=next(self._ids), at=origin, source="push" if meta.get("push_to_talk") else source,
                    text=text, heard=meta.get("heard", ""))

        # Voice turns start when the user stopped talking: the end-of-speech pause and the
        # transcription already happened, so they're placed before this moment.
        if source == "voice":
            pause = 0.0 if meta.get("push_to_talk") else self.settings.end_pause_s
            stt = meta.get("stt_s", 0.0)
            turn.stages.append(Stage("End of speech", "pause", 0.0, pause))
            turn.stages.append(Stage("Transcribe", "stt", pause, stt))
            origin -= pause + stt
            turn.at = origin
        self._emit({"type": "turn_start", "id": turn.id, "text": text, "source": turn.source})

        def stage(name: str, kind: str, start: float, reply: Reply | None = None) -> None:
            if reply is not None and reply.steps:
                # The harness: plan, feel and speak ran side by side; a retry followed the speak.
                offset = {"plan body": 0.0, "plan tools": 0.0, "feel": 0.0, "speak": 0.0, "see": 0.0,
                          "say result": 0.0, "say doing": 0.0}
                speak_end = 0.0
                for step in reply.steps:
                    at = offset.get(step["name"], speak_end)
                    label = {"plan body": "Plan body", "plan tools": "Plan tools", "feel": "Pick face",
                             "speak": "Write line", "see": "Line from the picture", "say result": "Line with result",
                             "say doing": "Line for the moves"}.get(step["name"], "Rewrite line")
                    turn.stages.append(Stage(label, "llm", round(start - origin + at, 3), step["seconds"]))
                    if step["name"] not in ("plan body", "plan tools", "feel"):
                        speak_end = at + step["seconds"]
                return
            turn.stages.append(Stage(name, kind, round(start - origin, 3), round(time.time() - start, 3)))

        # No name, in the conversation window: was it for him? Asked alongside the plan, so it
        # costs no time; planning has no side effects, so a "no" just drops the turn.
        check = None
        if meta.get("unnamed") and not (_ALWAYS_FOR_HIM.search(text) or _ENDS.search(text) or _asks_meaning(text)):
            check = self._pool.submit(self.brain.addressed, self._last_said, text)
        prev_last = self.brain.agent.last

        woken = self._wake_if_sleeping() if check is None else False
        self._set_state("thinking")
        self.robot.set_eyes(*THINKING_EYE)
        t = time.time()
        repeat = self._ASKS_REPEAT.search(text) and self.turns
        first = self.brain.plan(text) if not repeat else Reply(self.turns[-1].final["emotion"], "", [], "{}", True, 0.0)
        if check is not None:
            try:
                chance = check.result(timeout=10)
            except Exception as e:  # noqa: BLE001 — if the check fails, assume it was for him
                log.warning("addressed check failed: %s", e)
                chance = 1.0
            if chance < ADDRESSED_MIN:
                log.info("not for him (%.2f): %r", chance, text)
                self.brain.agent.last = prev_last
                self._ignore(text)
                self.robot.set_eyes(*expressions.IDLE_EYE)
                return None
        stage("Plan", "llm", t, first)
        turn.first = first.to_dict()
        acts = first.actions

        # Tools run now, before he speaks, so their results can go into the line.
        results: list[str] = []
        t = time.time()
        for a in acts:
            if a["do"] in TOOLS or a["do"] == "wake_up":
                result = self._tool(a, text)
                turn.actions_done.append({**a, "result": result})
                self._emit({"type": "action", "turn": turn.id, "action": a, "result": result})
                if result:
                    results.append(result)
        results += self._facts_asked_for(text)
        if results:
            turn.stages.append(Stage("Tools", "tool", round(t - origin, 3), round(time.time() - t, 3)))

        body = [a for a in acts if a["do"] in BODY and a["do"] != "wake_up"]
        frame = None
        look_at = next((i for i, a in enumerate(body) if a["do"] == "look"), None)
        post = body
        if look_at is not None and not self._abort.is_set():
            # Do what came before the look ("turn around and look"), then take the picture.
            t = time.time()
            self._set_state("acting")
            self._act(body[:look_at], turn)
            if body[:look_at]:
                stage("Move", "move", t)
            self._set_state("looking")
            frame = self.robot.camera_frame()
            if frame is not None:
                turn.looked = True
                self.looks[turn.id] = _jpeg(frame)
                for old in [k for k in self.looks if k < turn.id - 20]:
                    del self.looks[old]
                self._emit({"type": "look", "turn": turn.id})
            post = [a for a in body[look_at + 1:] if a["do"] != "look"]

        t = time.time()
        self._set_state("thinking")
        if repeat:
            # "Say that again?": say exactly that again. Asking the model gets a new line, or worse.
            prev = self.turns[-1].final
            final = Reply(prev["emotion"], prev["say"], [], json.dumps({"emotion": prev["emotion"], "say": prev["say"]}),
                          True, 0.0)
        else:
            final = self.brain.speak(text, self._context(woken), self.memory.facts, results, frame,
                                     emotion=first.emotion, doing=describe(post))
        stage("Speak", "llm", t, final)
        final.actions = post
        turn.final = final.to_dict()
        self.brain.remember(text, final)

        emo = expressions.emotion(final.emotion)
        self._emit({"type": "reply", "turn": turn.id, "emotion": final.emotion, "say": final.say,
                    "actions": post, "you": text, "source": turn.source, "looked": turn.looked,
                    "tools": [a for a in turn.actions_done if "result" in a]})

        # Face, voice and moves together: he spins while he says he's spinning. The emotion's
        # animation only plays when there are no moves (both would drive the head and lift).
        # The robot's built-in voice is a behaviour like the moves, so it still goes first.
        self._set_state("speaking")
        self.robot.set_eyes(emo.hue, emo.sat)
        t = time.time()
        builtin = self.settings.voice == "vector" and self.robot.can_speak_builtin()
        mover = None
        if post and not builtin and not self._abort.is_set():
            mover = threading.Thread(target=self._act, args=(post, turn), name="moves", daemon=True)
            move_t = time.time()
            mover.start()
        anim = None
        if not post:
            anim = threading.Thread(target=self.robot.play_trigger,
                                    args=(expressions.trigger_for(final.emotion),), daemon=True)
            if builtin:
                anim.run()  # say_text is itself a behaviour: one at a time
                anim = None
            else:
                anim.start()
        spoken = self._say(final.say, final.emotion)
        if anim is not None:
            anim.join(timeout=12)
        turn.spoken = asdict(spoken)
        # Split so the waterfall shows when you actually hear him, not just when he's done.
        heard_at = spoken.first_audio_s or 0.0
        turn.stages.append(Stage("Voice starts", "say", round(t - origin, 3), round(heard_at, 3)))
        turn.stages.append(Stage("Speaking", "say", round(t - origin + heard_at, 3), round(time.time() - t - heard_at, 3)))

        if mover is not None:
            if mover.is_alive():
                self._set_state("acting")       # still moving after the line ended
            mover.join()
            stage("Move", "move", move_t)
        elif post and not self._abort.is_set():  # built-in voice: moves after the line
            t = time.time()
            self._set_state("acting")
            self._act(post, turn)
            stage("Move", "move", t)

        turn.total_s = round(time.time() - origin, 3)
        self.turns.append(turn)
        del self.turns[:-MAX_TURNS_KEPT]
        self._emit({"type": "turn", "turn": turn.to_dict(), "model": self.model_info()})
        return True

    def _say(self, text: str, emotion: str):
        self._last_said = text
        self._speaking = True
        self._update_listening()
        try:
            return self.voice.speak(text, emotion, self.settings.voice, self._abort)
        finally:
            self._speaking = False
            self._update_listening()

    #: Gestures, as sequences of primitive moves.
    GESTURES = {
        "nod": [("head", 30), ("head", 0), ("head", 30), ("head", 10)],
        "wave": [("lift", 1.0), ("lift", 0.4), ("lift", 1.0), ("lift", 0.0)],
        "shake_head": [("turn", 20), ("turn", -40), ("turn", 20)],
        "spin": [("turn", 360)],
        "look_around": [("turn", 60), ("turn", -120), ("turn", 60)],
    }
    #: Which wheel motion each action needs, for the safety check (None = no wheels).
    WHEELS = {"forward": "forward", "back": "back", "turn_left": "turn", "turn_right": "turn",
              "dance": "forward", "shake_head": "turn", "spin": "turn", "look_around": "turn", "go_home": "turn"}

    def _act(self, actions: list[dict], turn: Turn) -> None:
        for a in actions:
            if self._abort.is_set():
                break
            do = a["do"]
            # The model sometimes gives a direction AND a negative amount ("forward -5"):
            # the action names the direction, the amount is only ever a size.
            amount = abs(float(a.get("amount") or 0))
            motion = self.WHEELS.get(do)
            why = self.robot.blocked(motion) if motion else None
            if why:
                turn.actions_done.append({**a, "skipped": why})
                self._emit({"type": "action", "turn": turn.id, "action": a, "skipped": why})
                continue
            self._emit({"type": "action", "turn": turn.id, "action": a})
            if do == "forward":
                self.robot.drive(10 * (amount or 5))
            elif do == "back":
                self.robot.drive(-10 * (amount or 5))
            elif do == "turn_left":
                self.robot.turn(amount or 90)
            elif do == "turn_right":
                self.robot.turn(-(amount or 90))
            elif do == "head_up":
                self.robot.set_head(40)
            elif do == "head_down":
                self.robot.set_head(-20)
            elif do == "lift_up":
                self.robot.set_lift(1.0)
            elif do == "lift_down":
                self.robot.set_lift(0.0)
            elif do == "dance":
                self.robot.play_trigger(expressions.trigger_for("dance"))
            elif do in self.GESTURES:
                for kind, value in self.GESTURES[do]:
                    if self._abort.is_set():
                        break
                    {"head": self.robot.set_head, "lift": self.robot.set_lift, "turn": self.robot.turn}[kind](value)
            elif do == "go_home":
                if not self.robot.go_home():
                    a = {**a, "skipped": "couldn't reach the charger"}
            elif do == "sleep":
                self.sleeping = True
                self.robot.set_eyes(*SLEEP_EYE)
                self.robot.play_trigger(expressions.trigger_for("sleepy"))
                self._emit({"type": "sleep", "sleeping": True})
            turn.actions_done.append(a)

    # ── Tools ───────────────────────────────────────────────────────────────

    def _tool(self, a: dict, said: str = "") -> str:
        """Run one tool; the returned sentence is what he then tells the user.

        Numbers and names the user actually said beat the ones the model wrote: a small model
        copies values from its examples ("pick a number from 1 to 100" came back as 42)."""
        do, amount, text = a["do"], a.get("amount") or 0, a.get("text") or ""
        if do == "set_timer":
            heard = tools.parse_duration(said)
            seconds = heard or amount or tools.parse_duration(text)
            label = tools.strip_duration(text)
            timer, err = self.timers.set(seconds, label)
            if not timer:
                return f"couldn't set the timer: {err}; ask how long it should be" if err == "no duration given" \
                    else f"couldn't set the timer: {err}"
            return f"timer set{' for ' + timer.label if timer.label else ''}: {tools.say_duration(timer.seconds)}"
        if do == "cancel_timer":
            before = self.timers.active()
            gone = self.timers.cancel(text)
            if not gone and len(before) == 1 and not re.search(r"\ball\b", said, re.I):
                gone = self.timers.cancel("")     # "cancel my timer": the only one there is
            if not before:
                return "there were no timers to cancel"
            if not gone:
                return f"not sure which timer to cancel; running: {self.timers.describe()}"
            return "cancelled " + ", ".join(f"the {t.label} timer" if t.label else "the timer" for t in gone)
        if do == "check_timers":
            return self.timers.describe()
        if do == "remember":
            out = self.memory.remember(text)
            self._emit({"type": "memory", "memory": self.memory.facts})
            return out
        if do == "forget":
            out = self.memory.forget(text)
            if out.startswith("nothing matching") and said:
                out = self.memory.forget(re.sub(r"^\W*(please\W+)?forget\W+", "", said, flags=re.I))
            self._emit({"type": "memory", "memory": self.memory.facts})
            return out
        if do == "calculate":
            return tools.calculate(text)
        if do == "flip_coin":
            return tools.flip_coin()
        if do == "roll_dice":
            return tools.roll_dice(tools.biggest_number(said) or amount or tools.biggest_number(text) or 6)
        if do == "pick_number":
            return tools.pick_number(tools.biggest_number(said) or amount or tools.biggest_number(text) or 10)
        if do in ("volume_up", "volume_down"):
            step = 0.25 if do == "volume_up" else -0.25
            self.settings.update({"volume": self.settings.volume + step})
            self._set_volume(self.settings.volume)
            return f"volume is now {round(self.settings.volume * 100)}%"
        if do == "wake_up":
            return "" if self._wake_if_sleeping() is False else ""
        return ""

    _ASKS_REPEAT = re.compile(r"^\W*(?:sorry\W+|what\W+)?(?:can you |could you |please )?(?:say that again|say it again|"
                              r"repeat that|repeat yourself|come again|pardon|what did you (?:just )?say|"
                              r"(?:i )?didn'?t (?:catch|hear) (?:that|you))\b", re.I)
    #: "What was my last question?": answered from the conversation, not the model's memory of it.
    _ASKS_HISTORY = re.compile(r"\b(?:what (?:was|were|is) (?:my|the) (?:last|previous) (?:question|thing i (?:said|asked))|"
                               r"what did i (?:just )?(?:ask|say|tell you)|what was i (?:just )?(?:saying|asking)|"
                               r"what (?:were we|was i) (?:just )?talking about|(?:the one|the question|what about|and) before that)\b", re.I)
    _ASKS_TIME = re.compile(r"\b(what time|the time|time is it|what'?s the time|o'?clock)\b", re.I)
    _ASKS_DAY = re.compile(r"\b(what day|what'?s the date|today'?s date|which day|what date|day is it|date today)\b", re.I)
    _ASKS_BATTERY = re.compile(r"\b(battery|charge level|how charged|power level)\b", re.I)

    def _facts_asked_for(self, text: str) -> list[str]:
        """The clock, the date and the battery, when asked: stated facts, not the model's guess."""
        from datetime import datetime

        now, out = datetime.now(), []
        if self._ASKS_TIME.search(text):
            out.append(f"the time is {now.strftime('%I').lstrip('0')}:{now.strftime('%M %p').lower()}")
        if self._ASKS_DAY.search(text):
            out.append(f"today is {now.strftime('%A')} {now.day} {now.strftime('%B')}")
        if self._ASKS_HISTORY.search(text):
            # Questions about the conversation itself don't count; each "before that" in a row of
            # them steps one further back.
            before = len(re.findall(r"\bbefore (?:that|then|it)\b", text, re.I))
            chained = bool(self.turns) and bool(self._ASKS_HISTORY.search(self.turns[-1].text))
            self._history_steps = (self._history_steps if chained and before else 0) + before
            earlier = [t.text for t in self.turns if t.text and t.source != "touch" and not self._ASKS_HISTORY.search(t.text)]
            back = 1 + self._history_steps
            asked = earlier[-back] if len(earlier) >= back else None
            out.append(f'their last question was: "{asked}"' if asked else "they haven't asked you anything yet")
        if self._ASKS_BATTERY.search(text):
            s = self.robot.sensors()
            out.append(f"battery is at {round(s.battery * 100)}%{' and charging' if s.charging else ''}")
        return out

    def _set_volume(self, level: float) -> None:
        self.voice.volume = level
        self.robot.set_volume(level)
        self._emit({"type": "volume", "volume": level})

    def _wake_if_sleeping(self) -> bool:
        if not self.sleeping:
            return False
        self.sleeping = False
        self.robot.set_eyes(*expressions.IDLE_EYE)
        self._emit({"type": "sleep", "sleeping": False})
        return True

    def _timer_rang(self, label: str) -> None:
        self._wake_if_sleeping()
        self._set_state("speaking")
        line = random.choice(TIMER_LINES).format(label=f"{label} " if label else "",
                                                 for_label=f" for your {label}" if label else "")
        self._emit({"type": "reply", "turn": None, "emotion": "excited", "say": line, "actions": [],
                    "you": None, "source": "timer"})
        e = expressions.emotion("excited")
        self.robot.set_eyes(e.hue, e.sat)
        threading.Thread(target=self.robot.play_trigger, args=(expressions.trigger_for("excited"),),
                         daemon=True).start()
        self._say(line, "excited")

    def _context(self, woken: bool = False) -> str:
        s = self.robot.sensors()
        bits = [tools.now_phrase(),
                f"Battery {round(s.battery * 100)}%{' and charging' if s.charging else ''}."]
        if s.battery < 0.2 and not s.charging:
            bits.append("Your battery is LOW: you feel drained and want your charger.")
        if s.on_charger:
            bits.append("You are sitting on your charger.")
        if s.picked_up:
            bits.append("Someone is holding you up in the air.")
        if s.cliff:
            bits.append("You are at the edge of the desk.")
        if woken:
            bits.append("You were asleep and just got woken up.")
        timers = self.timers.active()
        if timers:
            bits.append(f"Timers running: {self.timers.describe()}.")
        return " ".join(bits)

    # ── Sensors ─────────────────────────────────────────────────────────────

    def _sensor_loop(self) -> None:
        """4 Hz. Stops motion if he's picked up or at an edge, and turns a double tap or a
        two-second press on his back into a summons."""
        last_sent = None
        last_battery = 0.0
        was, pressed_at, last_tap, fired = False, 0.0, 0.0, False
        while True:
            time.sleep(0.25)
            try:
                if hasattr(self.robot, "poll_battery") and time.time() - last_battery > 30:
                    self.robot.poll_battery()
                    last_battery = time.time()
                s = self.robot.sensors()
                if s.picked_up and self.state == "acting":
                    self.robot.stop()
                now = time.time()
                if s.touched and not was:
                    pressed_at, fired = now, False
                elif s.touched and not fired and now - pressed_at > 2.0:
                    fired = True
                    self._touch()
                elif not s.touched and was and not fired:
                    if now - last_tap < 1.2:
                        last_tap = 0.0
                        self._touch()
                    else:
                        last_tap = now
                was = s.touched
                d = s.to_dict()
                if d != last_sent:
                    last_sent = d
                    self._emit({"type": "sensors", "sensors": d})
            except Exception as e:  # noqa: BLE001
                log.warning("sensor loop: %s", e)

    def _touch(self) -> None:
        if not self._busy:
            self._jobs.put(("touch", "", {}))

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _set_state(self, state: str) -> None:
        self.state = state
        self._emit({"type": "state", "state": state, "follow_until": self.follow_until, "muted": self.muted})


_DESCRIBE = {
    "forward": "drive forward {n} cm", "back": "back up {n} cm", "turn_left": "turn left {n} degrees",
    "turn_right": "turn right {n} degrees", "head_up": "look up", "head_down": "look down",
    "lift_up": "raise your arm", "lift_down": "lower your arm", "dance": "dance", "nod": "nod",
    "shake_head": "shake your head", "wave": "wave", "spin": "spin a full 360 degrees", "look_around": "look around",
    "go_home": "drive back to your charger", "sleep": "go to sleep",
}
_DEFAULT_AMOUNT = {"forward": 5, "back": 5, "turn_left": 90, "turn_right": 90}


def describe(actions: list[dict]) -> str:
    """Body actions in words for the speak step: "drive forward 5 cm, then raise your arm"."""
    parts = [_DESCRIBE[a["do"]].format(n=f"{a.get('amount') or _DEFAULT_AMOUNT.get(a['do'], 0):g}")
             for a in actions if a["do"] in _DESCRIBE]
    return ", then ".join(parts)


def _jpeg(frame: Image.Image) -> bytes:
    buf = io.BytesIO()
    frame.convert("RGB").save(buf, format="JPEG", quality=82)
    return buf.getvalue()
