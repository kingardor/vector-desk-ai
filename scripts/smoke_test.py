"""Check the robot before running the app: connect, animate, speak, grab a camera frame.

    .venv/bin/python scripts/smoke_test.py                          (WirePod must be running)
    docker compose run --rm vector python scripts/smoke_test.py     frame lands in ./data/
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.robot.vector import VectorRobot  # noqa: E402

bot = VectorRobot()
print("connecting…")
bot.connect()
print(f"connected · {len(bot.animation_triggers())} animation triggers · sensors {bot.sensors()}")
bot.say_builtin("I am alive. Systems online.")
time.sleep(1)
frame = bot.camera_frame()
if frame is not None:
    out = Path(os.environ.get("VECTOR_DATA_DIR") or "/tmp") / "vector_frame.jpg"
    frame.save(out)
    print(f"camera frame {frame.size} → {out}")
else:
    print("WARNING: no camera frame")
bot.disconnect()
print("ok")
