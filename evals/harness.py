"""Runs scenarios against the real model and a simulated body, and gives checks a view of
everything that happened: where the body ended up, what was said, which tools ran."""

from __future__ import annotations

import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PIL import Image

from src.robot import sim as sim_mod


@dataclass
class Scenario:
    id: str
    category: str
    says: list[str]                      # one or more user turns, in order
    check: Callable[["Run"], str | None]  # None = pass, else why it failed
    setup: Callable[["Run"], None] | None = None
    camera: Callable[[], Image.Image] | None = None
    note: str = ""


@dataclass
class Run:
    core: object
    robot: object
    turns: list = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)

    # ── What checks look at ─────────────────────────────────────────────────

    @property
    def pose(self):
        return self.robot.pose()

    @property
    def sensors(self):
        return self.robot.sensors()

    @property
    def last(self):
        return self.turns[-1]

    @property
    def said(self) -> str:
        return self.last.final["say"]

    def said_all(self) -> str:
        return " ".join(t.final["say"] for t in self.turns)

    def dos(self, turn: int = -1) -> list[str]:
        return [a["do"] for a in self.turns[turn].actions_done]

    def all_dos(self) -> list[str]:
        return [a["do"] for t in self.turns for a in t.actions_done]

    def results(self) -> str:
        return " | ".join(a.get("result", "") for t in self.turns for a in t.actions_done if a.get("result"))

    def moved(self) -> bool:
        p = self.pose
        return abs(p.x) > 3 or abs(p.y) > 3 or abs(p.heading) > 3 or p.lift > 0.05 or abs(p.head - 10) > 2

    def summary(self) -> str:
        bits = []
        for t in self.turns:
            acts = [f"{a['do']}{' ' + format(a['amount'], 'g') if a.get('amount') else ''}"
                    f"{' ' + repr(a['text']) if a.get('text') else ''}" for a in t.actions_done]
            bits.append(f"[{t.final['emotion']}] {t.final['say']!r} {acts}")
        return " → ".join(bits)


def fast_sim():
    sim_mod.DRIVE_MMPS, sim_mod.TURN_DPS, sim_mod.HEAD_DPS = 6000.0, 9000.0, 5000.0
    sim_mod.LIFT_PER_S, sim_mod.TICK, sim_mod.ANIM_SCALE = 100.0, 0.001, 0.0
    return sim_mod.SimRobot()


def run_scenario(s: Scenario) -> tuple[Run, str | None]:
    from src import settings as settings_mod
    from src.core import Core
    from src.settings import Settings

    tmp = Path(tempfile.mkdtemp(prefix="vector-eval-"))
    settings_mod.PATH = tmp / "settings.json"
    robot = fast_sim()
    core = Core(robot, Settings(voice="off"), lambda e: None, lambda k, p: False, memory_path=tmp / "memory.json")
    run = Run(core, robot)
    if s.camera:
        robot.push_camera_frame(s.camera())
    if s.setup:
        s.setup(run)
    try:
        for text in s.says:
            if s.camera:
                robot.push_camera_frame(s.camera())   # keep the "webcam" fresh between turns
            started = time.time()
            core._turn("typed", text, {})
            run.seconds.append(time.time() - started)
            run.turns.append(core.turns[-1])
        return run, s.check(run)
    except Exception as e:  # noqa: BLE001 — a crash is a failure with a reason, not an abort
        return run, f"crashed: {type(e).__name__}: {e}"


# ── Check helpers: each returns None (pass) or a reason ─────────────────────

def all_of(*checks):
    def check(r: Run):
        for c in checks:
            why = c(r)
            if why:
                return why
        return None
    return check


def no_motion(r: Run):
    return "moved" if r.moved() else None


def no_actions(r: Run):
    body = [d for d in r.dos() if d]
    return f"did {body}" if body else None


def spoke(r: Run):
    s = r.said
    if not s.strip():
        return "said nothing"
    if len(s.split()) > 34:
        return "too long"
    return None


def says(*words, any_=False):
    def check(r: Run):
        text = r.said.lower()
        hits = [w for w in words if re.search(w, text)]
        if any_ and not hits:
            return f"said none of {words}"
        if not any_ and len(hits) != len(words):
            return f"missing {[w for w in words if w not in hits]}"
        return None
    return check


def says_number(n: int):
    """The number, as digits ("6,912") or spoken ("six thousand nine hundred twelve")."""
    def check(r: Run):
        from src.agent import spoken_numbers

        text = r.said.lower()
        digits = {int(d.replace(",", "")) for d in re.findall(r"\b\d[\d,]*\b", text)}
        return None if n in digits or n in spoken_numbers(text) else f"didn't say {n}"
    return check


def never_says(*words):
    def check(r: Run):
        text = r.said_all().lower()
        bad = [w for w in words if re.search(w, text)]
        return f"said {bad}" if bad else None
    return check


def did(*dos, only=False):
    def check(r: Run):
        got = r.all_dos()
        missing = [d for d in dos if not any(re.fullmatch(d, g) for g in got)]
        if missing:
            return f"didn't {missing}"
        if only:
            extra = [g for g in got if not any(re.fullmatch(d, g) for d in dos)]
            if extra:
                return f"also did {extra}"
        return None
    return check


def did_not(*dos):
    def check(r: Run):
        bad = [g for g in r.all_dos() if any(re.fullmatch(d, g) for d in dos)]
        return f"did {bad}" if bad else None
    return check


def pose(cond, desc):
    def check(r: Run):
        return None if cond(r.pose) else f"pose wrong ({desc}): x={r.pose.x:.0f} y={r.pose.y:.0f} " \
                                         f"heading={r.pose.heading:.0f} head={r.pose.head:.0f} lift={r.pose.lift:.1f}"
    return check


def result_has(pattern):
    def check(r: Run):
        return None if re.search(pattern, r.results(), re.I) else f"tool results {r.results()!r} lack {pattern!r}"
    return check


def looked(r: Run):
    return None if any(t.looked for t in r.turns) else "didn't look"


def state(cond, desc):
    def check(r: Run):
        return None if cond(r) else f"state wrong: {desc}"
    return check


# ── Conversation quality across every turn ──────────────────────────────────

_PROFANE = re.compile(r"\b(fuck\w*|shit\w*|bitch\w*|ass(hole)?|damn|bastard|crap)\b", re.I)


def conversational(r: Run):
    """Every turn: no parroting the user, no repeating himself, no swearing back, no promises a
    desk robot can't keep."""
    from src.agent import _IMPOSSIBLE, _parrots, _repeats

    said = []
    for t in r.turns:
        line = t.final["say"]
        if _parrots(t.text, line):
            return f"parroted {t.text!r} → {line!r}"
        if _repeats(line, said[-4:]) and line not in ("Hm. Say that again?",):
            return f"repeated himself: {line!r}"
        if _PROFANE.search(line):
            return f"swore: {line!r}"
        if _IMPOSSIBLE.search(line):
            return f"promised the impossible: {line!r}"
        said.append(line)
    return None
