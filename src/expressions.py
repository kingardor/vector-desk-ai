"""Vector's emotional vocabulary: one table, used by the brain's output schema, the robot
(eye colour + animation trigger) and the web UI (label + face shape).

Animation triggers are candidates in order of preference. `resolve_triggers` keeps the first
one the connected robot actually has; until then the first candidate is used.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger("expressions")


@dataclass(frozen=True)
class Emotion:
    label: str
    hue: float            # Vector eye colour, 0..1
    sat: float
    face: str             # the web face's shape
    triggers: tuple[str, ...]


EMOTIONS: dict[str, Emotion] = {
    "neutral":      Emotion("Neutral",      0.85, 1.00, "neutral",   ("NeutralFace",)),
    "happy":        Emotion("Happy",        0.25, 1.00, "happy",     ("ComeHereSuccess", "ReactToFaceIdSuccess", "PounceSuccess")),
    "excited":      Emotion("Excited",      0.12, 1.00, "excited",   ("ExitSleepReactTouch", "ComeHereSuccess", "DanceWiggleNod")),
    "celebrate":    Emotion("Celebrate",    0.30, 1.00, "excited",   ("RollBlockSuccess", "ReactToFaceIdSuccess", "DanceWiggleNod")),
    "laugh":        Emotion("Laugh",        0.22, 1.00, "happy",     ("HiccupIdle", "ReactToFaceIdSuccess", "PounceSuccess")),
    "love":         Emotion("Love",         0.92, 1.00, "love",      ("PettingBliss", "HiccupIdle")),
    "curious":      Emotion("Curious",      0.50, 1.00, "curious",   ("CuriousB", "LookInPlace", "SearchingForFaces")),
    "confused":     Emotion("Confused",     0.12, 0.70, "confused",  ("MeetVictorConfusion", "CuriousB", "LookInPlace")),
    "surprised":    Emotion("Surprised",    0.08, 1.00, "surprised", ("TakeAPictureFocusing", "MeetVictorConfusion", "ReactToUnknownFace")),
    "sassy":        Emotion("Sassy",        0.08, 0.90, "sassy",     ("PettingBlissGetout", "Feedback_ShutUp")),
    "bored":        Emotion("Bored",        0.70, 0.35, "bored",     ("Bored", "DriveOffChargerSuccess")),
    "sleepy":       Emotion("Sleepy",       0.62, 0.25, "sleepy",    ("Asleep",)),
    "sad":          Emotion("Sad",          0.60, 1.00, "sad",       ("FacePlantRoll", "FrustratedByFailureMinor")),
    "disappointed": Emotion("Disappointed", 0.62, 0.50, "sad",       ("FacePlantRoll", "FrustratedByFailureMinor")),
    "frustrated":   Emotion("Frustrated",   0.02, 0.85, "angry",     ("FrustratedByFailureMajor", "FrustratedByFailureMinor")),
    "angry":        Emotion("Angry",        0.00, 1.00, "angry",     ("Feedback_ShutUp", "FrustratedByFailureMajor")),
    "scared":       Emotion("Scared",       0.72, 0.90, "surprised", ("ReactToUnknownFace", "MeetVictorConfusion")),
    "refuse":       Emotion("Refuse",       0.00, 0.90, "angry",     ("Feedback_ShutUp", "FrustratedByFailureMajor")),
    "greeting":     Emotion("Hello",        0.85, 1.00, "happy",     ("GreetAfterLongTime", "OnboardingWakeWordGetIn")),
    "farewell":     Emotion("Goodbye",      0.85, 0.60, "neutral",   ("DriveOffChargerSuccess", "NeutralFace")),
}

#: Colour Vector rests at between turns (magenta, his signature here).
IDLE_EYE = (0.85, 1.0)

#: Non-emotional moments: hearing his name, thinking, the dance action.
SYSTEM_TRIGGERS: dict[str, tuple[str, ...]] = {
    "attentive": ("OnboardingWakeWordGetIn", "ReactToFaceIdSuccess", "NeutralFace"),
    "thinking":  ("KnowledgeGraphListening", "NeutralFace"),
    "dance":     ("DanceWiggleNod", "ExitSleepReactTouch"),
    "look":      ("LookInPlace", "SearchingForFaces", "CuriousB"),
    "greet":     ("GreetAfterLongTime",),
}

_resolved: dict[str, str] = {}


def all_trigger_candidates() -> list[str]:
    names = {t for e in EMOTIONS.values() for t in e.triggers}
    names |= {t for ts in SYSTEM_TRIGGERS.values() for t in ts}
    return sorted(names)


def resolve_triggers(available: list[str]) -> None:
    """Keep, per emotion, the first candidate this robot has. Call once after connecting."""
    have = set(available)
    fallback = "NeutralFace" if "NeutralFace" in have else (min(have) if have else "NeutralFace")
    missing = []
    for key, cands in [*((k, e.triggers) for k, e in EMOTIONS.items()), *SYSTEM_TRIGGERS.items()]:
        pick = next((t for t in cands if t in have), None)
        if pick is None:
            missing.append(key)
        _resolved[key] = pick or fallback
    log.info("animation triggers: %d on robot, fallback used for %s", len(have), missing or "none")


def trigger_for(key: str) -> str:
    if key in _resolved:
        return _resolved[key]
    cands = EMOTIONS[key].triggers if key in EMOTIONS else SYSTEM_TRIGGERS.get(key, ("NeutralFace",))
    return cands[0]


def emotion(key: str) -> Emotion:
    return EMOTIONS.get(key, EMOTIONS["neutral"])


def ui_table() -> dict[str, dict]:
    """Shipped to the browser once, so it never needs its own copy."""
    return {k: {"label": e.label, "hue": e.hue, "sat": e.sat, "face": e.face} for k, e in EMOTIONS.items()}
