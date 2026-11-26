"""The one surface the rest of the app drives a robot through.

Two implementations: `VectorRobot` (the real thing, over the wire-pod SDK) and `SimRobot`
(no hardware: the same calls move a simulated body the web UI draws). Every method blocks
until the robot has finished, and none of them raise for an ordinary failure: a robot that
fumbles an animation should not end the conversation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Callable

from PIL import Image

#: Hard limits, applied here rather than trusted to the model.
MAX_DRIVE_MM = 300
MAX_TURN_DEG = 360
HEAD_MIN_DEG, HEAD_MAX_DEG = -22.0, 45.0


@dataclass
class Sensors:
    battery: float = 1.0          # 0..1 (Vector only reports low/nominal/full; mapped)
    charging: bool = False
    on_charger: bool = False
    touched: bool = False
    picked_up: bool = False
    cliff: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Pose:
    """What the UI draws. x/y in mm on the desk, heading in degrees (0 = facing up)."""

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    head: float = 10.0            # degrees, -22..45
    lift: float = 0.0             # 0..1
    eye_hue: float = 0.85
    eye_sat: float = 1.0
    animation: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Robot(ABC):
    kind: str = "robot"

    def __init__(self) -> None:
        #: Called with a dict whenever the body visibly changes. Set by the app.
        self.on_change: Callable[[dict], None] = lambda _: None

    # Lifecycle
    @abstractmethod
    def connect(self) -> None: ...
    def disconnect(self) -> None: ...

    # Senses
    @abstractmethod
    def sensors(self) -> Sensors: ...
    @abstractmethod
    def camera_frame(self) -> Image.Image | None: ...
    def pose(self) -> Pose | None:
        return None

    # Expression
    @abstractmethod
    def animation_triggers(self) -> list[str]: ...
    @abstractmethod
    def play_trigger(self, name: str) -> None: ...
    @abstractmethod
    def set_eyes(self, hue: float, saturation: float) -> None: ...

    # Voice
    def can_speak_builtin(self) -> bool:
        return False
    def say_builtin(self, text: str) -> None:  # noqa: B027 — optional
        pass
    def play_wav(self, path: str) -> bool:
        """Play a 16 kHz mono 16-bit WAV through the robot's speaker. False if it can't."""
        return False

    def set_volume(self, level: float) -> None:  # noqa: B027 — optional
        """0..1."""

    def go_home(self) -> bool:
        """Drive back onto the charger. False if it couldn't."""
        return False

    # Motion. All bounded by the constants above.
    @abstractmethod
    def drive(self, mm: float) -> None: ...
    @abstractmethod
    def turn(self, degrees: float) -> None: ...
    @abstractmethod
    def set_head(self, degrees: float) -> None: ...
    @abstractmethod
    def set_lift(self, height: float) -> None: ...
    @abstractmethod
    def stop(self) -> None: ...

    def blocked(self, motion: str) -> str | None:
        """Why this wheel motion must not run now, or None. `motion` is forward | back | turn.

        Picked up: no wheel motion at all. At a cliff (the sensors are at the front): no driving
        forward, but turning and reversing are allowed, because that is how he gets away from
        the edge."""
        s = self.sensors()
        if s.picked_up:
            return "picked up"
        if s.cliff and motion == "forward":
            return "cliff"
        return None


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))
