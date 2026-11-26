"""What Vector can do besides move: timers, a memory, arithmetic, chance, the clock.

The plan step picks these like body actions; the turn runs them before Vector speaks, and
their results go into his line ("That's 391.", "Your pasta timer has four minutes left.").
A 2B model can't be trusted with sums or with remembering across restarts, so the tools do
the part that has to be right and the model only phrases it.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import random
import re
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

MAX_TIMERS = 10
MAX_TIMER_S = 24 * 3600
MAX_FACTS = 50


# ── Timers ──────────────────────────────────────────────────────────────────

@dataclass
class Timer:
    id: int
    label: str
    seconds: float
    ends_at: float

    def left(self) -> float:
        return max(0.0, self.ends_at - time.time())

    def to_dict(self) -> dict:
        return {**asdict(self), "left": round(self.left(), 1)}


def say_duration(seconds: float) -> str:
    """5 → "5 seconds", 90 → "1 minute 30 seconds", 3600 → "1 hour"."""
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    parts = [f"{v} {unit}{'' if v == 1 else 's'}" for v, unit in ((h, "hour"), (m, "minute"), (s, "second")) if v]
    return " ".join(parts) or "0 seconds"


class Timers:
    """Countdowns. `on_done(timer)` is called from the timer thread when one rings."""

    def __init__(self, on_done: Callable[[Timer], None], on_change: Callable[[], None] = lambda: None) -> None:
        self._on_done = on_done
        self._on_change = on_change
        self._timers: dict[int, Timer] = {}
        self._next = 1
        self._lock = threading.Lock()
        threading.Thread(target=self._run, name="timers", daemon=True).start()

    def set(self, seconds: float, label: str = "") -> tuple[Timer | None, str]:
        seconds = float(seconds)
        if seconds <= 0:
            return None, "no duration given"
        if seconds > MAX_TIMER_S:
            return None, "longer than a day"
        with self._lock:
            if len(self._timers) >= MAX_TIMERS:
                return None, f"already {MAX_TIMERS} timers running"
            t = Timer(self._next, label.strip()[:40], seconds, time.time() + seconds)
            self._timers[t.id] = t
            self._next += 1
        self._on_change()
        return t, ""

    def cancel(self, label: str = "") -> list[Timer]:
        """Cancel the timer that best matches `label`; all of them if label is "all" or there's
        only one; nothing if it's ambiguous."""
        with self._lock:
            timers = list(self._timers.values())
            if not timers:
                return []
            if label.strip().lower() in ("all", "every", "everything", "all timers"):
                gone = timers
            elif not label.strip():
                gone = timers if len(timers) == 1 else []   # "cancel the timer" with two: ask which
            else:
                best = max(timers, key=lambda t: _similar(label, t.label))
                gone = [best] if _similar(label, best.label) >= 0.5 else []
            for t in gone:
                del self._timers[t.id]
        if gone:
            self._on_change()
        return gone

    def active(self) -> list[Timer]:
        with self._lock:
            return sorted(self._timers.values(), key=lambda t: t.ends_at)

    def describe(self) -> str:
        timers = self.active()
        if not timers:
            return "no timers running"
        return "; ".join(f"{t.label or 'timer'}: {say_duration(t.left())} left" for t in timers)

    def _run(self) -> None:
        while True:
            time.sleep(0.25)
            now = time.time()
            with self._lock:
                due = [t for t in self._timers.values() if t.ends_at <= now]
                for t in due:
                    del self._timers[t.id]
            for t in due:
                self._on_change()
                self._on_done(t)


_DURATION = re.compile(r"(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b", re.I)
_UNIT = {"h": 3600, "m": 60, "s": 1}


def parse_duration(text: str) -> float:
    """"10 minutes" → 600, "1 hour 30 minutes" → 5400, "" → 0."""
    return sum(float(n) * _UNIT[u[0].lower()] for n, u in _DURATION.findall(text or ""))


def strip_duration(text: str) -> str:
    """The label without any duration in it: "10 minutes for tea" → "tea"."""
    label = _DURATION.sub("", text or "")
    label = re.sub(r"^\s*(for|a|an|timer|the)\b\s*", "", label.strip(), flags=re.I)
    return " ".join(label.split()).strip(" ,.-")


def biggest_number(text: str) -> float:
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text or "")]
    return max(nums) if nums else 0


# ── Memory ──────────────────────────────────────────────────────────────────

class Memory:
    """Facts about the user, kept in memory.json (gitignored) across restarts. Shown in the
    speak prompt every turn, and in the Lab where they can be deleted."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        try:
            self.facts: list[str] = [str(f) for f in json.loads(path.read_text())][:MAX_FACTS]
        except (FileNotFoundError, json.JSONDecodeError, TypeError):
            self.facts = []

    def remember(self, fact: str) -> str:
        fact = " ".join(fact.split()).strip(" .")
        if not fact:
            return "nothing to remember"
        with self._lock:
            # A newer fact about the same thing replaces the old one ("my name is Sam" → "... Alex").
            for i, old in enumerate(self.facts):
                if _same_subject(old, fact):
                    self.facts[i] = fact
                    break
            else:
                self.facts.append(fact)
                del self.facts[:-MAX_FACTS]
            self._save()
        return f"remembered: {fact}"

    def forget(self, about: str) -> str:
        about = about.strip().lower()
        with self._lock:
            if about in ("all", "everything", "everything about me"):
                n, self.facts = len(self.facts), []
                self._save()
                return f"forgot all {n} facts"
            if not self.facts:
                return "there was nothing to forget"
            best = max(self.facts, key=lambda f: _similar(about, f) + _shared_words(about, f))
            if _similar(about, best) < 0.45 and not _shared_words(about, best):
                return f"nothing matching '{about}'"
            self.facts.remove(best)
            self._save()
        return f"forgot: {best}"

    def remove(self, index: int) -> None:
        with self._lock:
            if 0 <= index < len(self.facts):
                del self.facts[index]
                self._save()

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.facts, indent=2))


_STOP = {"the", "that", "this", "and", "about", "what", "their", "they", "them", "with", "your", "you", "my", "me",
         "is", "was", "are", "thing", "things", "fact", "remember", "forget"}


def _shared_words(a: str, b: str) -> int:
    words = lambda t: {w for w in re.findall(r"[a-z']+", t.lower()) if len(w) >= 3 and w not in _STOP}  # noqa: E731
    return len(words(a) & words(b))


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


_SUBJECT = re.compile(r"^(?:the user'?s?|my|user'?s?)?\s*(favou?rite \w+|name|birthday|age|job|dog'?s? name|cat'?s? name|\w+'?s? name)\b", re.I)


def _same_subject(old: str, new: str) -> bool:
    a, b = _SUBJECT.match(old), _SUBJECT.match(new)
    return bool(a and b and a.group(1).lower() == b.group(1).lower())


# ── Arithmetic ──────────────────────────────────────────────────────────────

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max,
          "sin": lambda x: math.sin(math.radians(x)), "cos": lambda x: math.cos(math.radians(x)),
          "log": math.log10, "ln": math.log}
_CONSTS = {"pi": math.pi, "e": math.e}


def calculate(expression: str) -> str:
    """A safe arithmetic evaluator (no eval). Accepts what a model writes: "17*23", "15% of 80",
    "2^10", "sqrt(144)", "1,200 / 4", "12 x 3"."""
    expr = expression.lower().strip().rstrip("=?. ")
    expr = re.sub(r"^(what'?s|what is|calculate|compute|work out|how much is)\s+", "", expr)
    expr = re.sub(r"(\d),(\d{3})", r"\1\2", expr)
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*", r"(\1/100)*", expr)
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
    expr = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", expr)
    expr = re.sub(r"\b(times|multiplied by)\b", "*", expr)
    expr = re.sub(r"\b(divided by|over)\b", "/", expr)
    expr = re.sub(r"\bplus\b", "+", expr)
    expr = re.sub(r"\bminus\b", "-", expr)
    expr = re.sub(r"\bsquare root of\b", "sqrt", expr)
    try:
        value = _eval(ast.parse(expr, mode="eval").body)
    except ZeroDivisionError:
        return "can't divide by zero"
    except Exception:  # noqa: BLE001 — anything unparseable
        return f"couldn't work out '{expression}'"
    if isinstance(value, float):
        if math.isinf(value) or math.isnan(value):
            return "too big to say"
        value = round(value, 4)   # spoken: "6.2832", not "6.283185307"
        if value == int(value) and abs(value) < 1e15:
            value = int(value)
    return f"{expression.strip()} = {value:,}" if isinstance(value, int) else f"{expression.strip()} = {value:g}"


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    raise ValueError("unsupported")


# ── Chance ──────────────────────────────────────────────────────────────────

_rng = random.SystemRandom()


def flip_coin() -> str:
    return f"the coin landed on {_rng.choice(['heads', 'tails'])}"


def roll_dice(sides: float = 6) -> str:
    sides = int(sides) if sides and 2 <= int(sides) <= 1000 else 6
    return f"rolled a {_rng.randint(1, sides)} on a {sides}-sided die"


def pick_number(top: float = 10) -> str:
    top = int(top) if top and 1 < int(top) <= 1_000_000 else 10
    return f"picked {_rng.randint(1, top)} (from 1 to {top})"


# ── Clock ───────────────────────────────────────────────────────────────────

def now_phrase(now: datetime | None = None) -> str:
    now = now or datetime.now()
    hour = now.strftime("%I").lstrip("0")
    return f"It is {now.strftime('%A')} {now.day} {now.strftime('%B %Y')}, {hour}:{now.strftime('%M %p').lower()}."
