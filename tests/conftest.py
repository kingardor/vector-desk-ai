"""Shared fixtures. Nothing here needs a robot, a microphone or Ollama; the `live` tests
(tests/test_live_actions.py) do need Ollama and are skipped without it."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from src.robot import sim as sim_mod
from src.robot.base import Robot, Sensors


@pytest.fixture
def fast_sim(monkeypatch):
    """A SimRobot that moves ~50x faster than the real one, so motion tests take milliseconds."""
    monkeypatch.setattr(sim_mod, "DRIVE_MMPS", 6000.0)
    monkeypatch.setattr(sim_mod, "TURN_DPS", 9000.0)
    monkeypatch.setattr(sim_mod, "HEAD_DPS", 5000.0)
    monkeypatch.setattr(sim_mod, "LIFT_PER_S", 100.0)
    monkeypatch.setattr(sim_mod, "TICK", 0.001)
    monkeypatch.setattr(sim_mod, "ANIM_SCALE", 0.01)
    robot = sim_mod.SimRobot()
    robot.changes = []
    robot.on_change = robot.changes.append
    return robot


class FakeRobot(Robot):
    """Records every call, in order. Sensors are plain attributes the test can flip."""

    kind = "fake"

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple] = []
        self.state = Sensors()
        self.frame = None
        self.on_call = None  # optional hook(name, args) to change state mid-sequence

    def _rec(self, *call):
        self.calls.append(call)
        if self.on_call:
            self.on_call(*call)

    def connect(self): self._rec("connect")
    def sensors(self): return self.state
    def camera_frame(self):
        self._rec("camera")
        return self.frame
    def animation_triggers(self): return []
    def play_trigger(self, name): self._rec("trigger", name)
    def set_eyes(self, hue, saturation): self._rec("eyes", round(hue, 2), round(saturation, 2))
    def drive(self, mm): self._rec("drive", mm)
    def turn(self, degrees): self._rec("turn", degrees)
    def set_head(self, degrees): self._rec("head", degrees)
    def set_lift(self, height): self._rec("lift", height)
    def stop(self): self._rec("stop")

    def motions(self):
        return [c for c in self.calls if c[0] in ("drive", "turn", "head", "lift", "trigger", "stop", "camera")]


@pytest.fixture
def fake_robot():
    return FakeRobot()


def fake_response(raw: str):
    return SimpleNamespace(message=SimpleNamespace(content=raw), eval_count=7, load_duration=0)


class ScriptedChat:
    """Stands in for Brain.chat. Answers by which schema is asked for, from queues the test
    fills, and records every call (messages included) for assertions."""

    def __init__(self) -> None:
        self.plan: list[dict] = []
        self.feel: list[str] = []
        self.speak: list[dict] = []
        self.single: list[dict] = []
        self.calls: list[dict] = []
        self._lock = threading.Lock()
        self._plan_uses = 0   # the body and tool planners share one scripted plan per turn

    def __call__(self, messages, schema, temperature, num_predict):
        props = schema["properties"]
        with self._lock:
            if "actions" in props and "say" not in props:
                from src.brain import BODY, TOOLS
                enum = set(props["actions"]["items"]["properties"]["do"]["enum"])
                allowed = BODY if enum <= set(BODY) else TOOLS
                item = self.plan[0] if self.plan else []
                self._plan_uses += 1
                if self._plan_uses == 2:
                    self._plan_uses = 0
                    if self.plan:
                        self.plan.pop(0)
                part = [a for a in (item or []) if a["do"] in allowed]
                self.calls.append({"kind": "plan", "which": "body" if allowed is BODY else "tools",
                                   "messages": messages, "temperature": temperature, "images": False})
                raw = json.dumps({"actions": part})
                return raw, fake_response(raw)
            elif list(props) == ["emotion"]:
                kind, q = "feel", self.feel
            elif "say" in props and "actions" not in props:
                kind, q = "speak", self.speak
            else:
                kind, q = "single", self.single
            self.calls.append({"kind": kind, "messages": messages, "temperature": temperature,
                               "images": any("images" in m for m in messages)})
            item = q.pop(0) if q else None
        if kind == "plan":
            raw = json.dumps({"actions": item or []})
        elif kind == "feel":
            raw = json.dumps({"emotion": item or "neutral"})
        elif isinstance(item, str):
            raw = item  # a raw (possibly broken) model output
        else:
            raw = json.dumps(item or {"emotion": "neutral", "say": "Okay."})
        return raw, fake_response(raw)

    def kinds(self):
        return [c["kind"] for c in self.calls]


@pytest.fixture
def scripted():
    return ScriptedChat()


def act(do: str, amount: float = 0, text: str = "") -> dict:
    return {"do": do, "amount": amount, "text": text}


@pytest.fixture
def make_core(monkeypatch, tmp_path, scripted):
    """Build a Core around any robot, with settings saved to a temp file, voice off, and the
    brain answering from `scripted`. Events land in core.events."""
    from src import settings as settings_mod
    from src.core import Core
    from src.settings import Settings

    monkeypatch.setattr(settings_mod, "PATH", tmp_path / "settings.json")

    def build(robot, **overrides):
        s = Settings(voice="off", **overrides)
        events: list[dict] = []
        core = Core(robot, s, events.append, lambda kind, payload: False, memory_path=tmp_path / "memory.json")
        core.events = events
        core.brain.chat = scripted
        return core

    return build
