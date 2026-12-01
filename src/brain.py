"""Vector's brain: lfm3-omni through Ollama. The same model is his ears (src/audio/asr.py)
and his voice (src/audio/voice.py); here it thinks, through the agent harness in src/agent.py.

Every call is constrained by Ollama's `format` to a JSON schema, so the shape of an answer is
guaranteed and only its content is the model's. (The old brain had the model write bracket
tokens inline, "[sassy] [forward 2] Fine.", and regexed them back out; an invented token or a
missing emotion broke the turn.)

Looking is a real loop: a `look` action takes the camera frame and asks again with the picture.
(Before, `[look]` grabbed a frame and never sent it anywhere.) History is text only: pictures
are not resent every turn.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field

import ollama
from PIL import Image

from src.expressions import EMOTIONS

log = logging.getLogger("brain")

#: The one model. Overridable for experiments, but everything here is tuned for it.
MODEL = os.environ.get("VECTOR_MODEL", "lfm3-omni")

#: What the body can do. `look` takes a picture; the rest move him.
BODY = ("forward", "back", "turn_left", "turn_right", "head_up", "head_down", "lift_up", "lift_down",
        "dance", "nod", "shake_head", "wave", "spin", "look_around", "go_home", "sleep", "wake_up", "look")
#: Tools whose results go into what he says (src/tools.py).
TOOLS = ("set_timer", "cancel_timer", "check_timers", "remember", "forget", "calculate",
         "flip_coin", "roll_dice", "pick_number", "volume_up", "volume_down")
ACTIONS = BODY + TOOLS

MAX_HISTORY_TURNS = 10


@dataclass
class Reply:
    emotion: str
    say: str
    actions: list[dict]
    raw: str
    valid: bool
    seconds: float
    tokens: int = 0
    load_s: float = 0.0
    #: The harness's individual calls, for the Lab: [{name, raw, seconds, tokens}].
    steps: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"emotion": self.emotion, "say": self.say, "actions": self.actions, "raw": self.raw,
                "valid": self.valid, "seconds": self.seconds, "tokens": self.tokens, "load_s": self.load_s,
                "steps": self.steps}


@dataclass
class Brain:
    persona: str
    model: str = MODEL
    host: str | None = None
    #: 0.55: cooler than usual for chat. At 0.7 a 2B model rambles and contradicts itself.
    temperature: float = 0.55
    history: list[tuple[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.client = ollama.Client(host=self.host) if self.host else ollama.Client()
        from src.agent import Agent

        self.agent = Agent(self)

    # ── Model ───────────────────────────────────────────────────────────────

    def available(self) -> bool:
        """Is the model pulled? False also when Ollama isn't running."""
        try:
            names = {m.model for m in self.client.list().models}
        except Exception:  # noqa: BLE001
            return False
        return self.model in names or f"{self.model}:latest" in names

    def warm_up(self) -> None:
        self.client.generate(model=self.model, prompt="", keep_alive="30m")

    # ── Thinking (src/agent.py does the work) ───────────────────────────────

    def plan(self, text: str) -> Reply:
        """What to do (body + tools) and which face. No line yet."""
        return self.agent.plan(text)

    def speak(self, text: str, context: str = "", memory: list[str] | None = None,
              results: list[str] | None = None, frame: Image.Image | None = None,
              emotion: str | None = None, doing: str = "") -> Reply:
        """The line, knowing tool results, the camera picture and what the body is doing."""
        return self.agent.speak(text, context, memory, results or [], frame, emotion, doing)

    def remember(self, text: str, final: Reply) -> None:
        stored = json.dumps({"emotion": final.emotion, "say": final.say, "actions": final.actions})
        self.history.append((text, stored))
        del self.history[:-MAX_HISTORY_TURNS]

    def reset(self) -> None:
        self.history.clear()
        self.agent.last = None

    def addressed(self, last: str, heard: str) -> float:
        """How likely an unnamed sentence, heard right after he spoke, was said to him (0..1).
        Read from the model's probability of "true", not its yes/no: as a plain answer it turned
        down a quarter of real replies; as a probability, a low threshold separates them."""
        res = self.client.chat(
            model=self.model, keep_alive="30m", format=ADDRESSED_SCHEMA, logprobs=True, top_logprobs=5,
            options={"temperature": 0.0, "num_predict": 12},
            messages=[{"role": "system", "content": ADDRESSED_PROMPT},
                      {"role": "user", "content": f'Vector said: "{last}"\nThen the person said: "{heard}"'}])
        for lp in getattr(res, "logprobs", None) or []:
            odds = {t.token.strip(): math.exp(t.logprob) for t in (lp.top_logprobs or [])}
            yes, no = odds.get("true", 0.0), odds.get("false", 0.0)
            if yes or no:
                return yes / (yes + no)
        try:                                            # no logprobs: fall back to the answer itself
            return 1.0 if json.loads(res.message.content or "{}").get("to_vector") else 0.0
        except (json.JSONDecodeError, AttributeError):
            return 1.0

    def chat(self, messages: list[dict], schema: dict, temperature: float, num_predict: int):
        """One constrained call. Returns (raw text, Ollama response)."""
        kwargs = dict(model=self.model, messages=messages, format=schema, keep_alive="30m",
                      options={"temperature": temperature, "num_predict": num_predict})
        res = self.client.chat(**kwargs)
        return (res.message.content or "").strip(), res


#: For `Brain.addressed`. Measured on 28 labelled follow-ups (replies vs. room talk).
ADDRESSED_PROMPT = """Vector is a small desk robot. People near the desk may talk to Vector or to each other, or to someone on the phone.
Vector just said something, and then a person said something without using his name. Decide if the person was talking TO VECTOR (replying to him, asking him something, or telling him to do something), or to someone else.
Answer JSON: {"to_vector": true} or {"to_vector": false}."""
ADDRESSED_SCHEMA = {"type": "object", "properties": {"to_vector": {"type": "boolean"}}, "required": ["to_vector"]}


def parse(raw: str) -> Reply:
    """Validate a reply's JSON. Anything off-schema degrades to a neutral spoken reply rather
    than failing the turn: with a length cap the model can be cut off mid-string."""
    try:
        data = json.loads(raw)
        emotion = data.get("emotion") if data.get("emotion") in EMOTIONS else "neutral"
        say = " ".join(str(data.get("say", "")).split())
        actions = []
        for a in data.get("actions") or []:
            if isinstance(a, dict) and a.get("do") in ACTIONS:
                actions.append(clean_action(a))
        return Reply(emotion, say, actions[:4], raw, True, 0.0)
    except (json.JSONDecodeError, AttributeError):
        # Usually a reply cut off at NUM_PREDICT mid-string: keep what was said so far.
        say = raw
        # A small model sometimes nests a whole reply inside "say"; unwrap until plain text.
        for _ in range(3):
            m = _SAY.search(say)
            if not m:
                break
            say = _unescape(m.group(1))
        say = " ".join(say.replace("{", " ").replace("}", " ").split())[:300]
        e = _EMOTION.search(raw)
        emotion = e.group(1) if e and e.group(1) in EMOTIONS else "neutral"
        return Reply(emotion, say, [], raw, False, 0.0)


def clean_action(a: dict) -> dict:
    try:
        amount = abs(float(a.get("amount") or 0))
    except (TypeError, ValueError):
        amount = 0.0
    return {"do": a["do"], "amount": amount, "text": " ".join(str(a.get("text") or "").split())[:120]}


def _unescape(fragment: str) -> str:
    try:
        return json.loads(f'"{fragment.rstrip(chr(92))}"')
    except json.JSONDecodeError:
        return fragment.replace('\\"', '"')


_SAY = re.compile(r'"say"\s*:\s*"((?:[^"\\]|\\.)*)')
_EMOTION = re.compile(r'"emotion"\s*:\s*"(\w+)"')


def _jpeg(frame: Image.Image) -> bytes:
    buf = io.BytesIO()
    img = frame.convert("RGB")
    img.thumbnail((640, 640))
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()
