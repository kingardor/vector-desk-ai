"""Robot drivers. `make_robot("vector" | "sim")`."""

from .base import Pose, Robot, Sensors


def make_robot(kind: str, serial: str | None = None) -> Robot:
    if kind == "sim":
        from .sim import SimRobot

        return SimRobot()
    from .vector import VectorRobot

    return VectorRobot(serial=serial)


__all__ = ["Pose", "Robot", "Sensors", "make_robot"]
