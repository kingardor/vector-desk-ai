"""Print every animation trigger the connected Vector has (to tune src/expressions.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.robot.vector import VectorRobot  # noqa: E402

bot = VectorRobot()
bot.connect()
triggers = sorted(bot.animation_triggers())
for i, t in enumerate(triggers, 1):
    print(f"{i:4}. {t}")
print(f"\n{len(triggers)} triggers")
bot.disconnect()
