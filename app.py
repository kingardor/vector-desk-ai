"""Vector Desk AI.

    python app.py            # the real robot, via WirePod
    python app.py --sim      # no robot: a simulated Vector, same brain, ears and voice
    process-compose up sim | robot           # everything: Ollama, WirePod check, this app in Docker

Then open http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import logging
import os

import uvicorn

from src.core import Core
from src.robot import make_robot
from src.server import Hub, create_app
from src.settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Vector Desk AI")
    parser.add_argument("--sim", action="store_true", default=os.environ.get("VECTOR_SIM") == "1",
                        help="run without a robot (simulated Vector)")
    parser.add_argument("--serial", default=os.environ.get("ANKI_ROBOT_SERIAL"),
                        help="robot serial, if more than one is configured")
    parser.add_argument("--host", default=os.environ.get("VECTOR_BIND", "127.0.0.1"),
                        help="bind address; 0.0.0.0 exposes the robot and mic to your network")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)-10s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "huggingface_hub", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.host not in ("127.0.0.1", "localhost") and not os.environ.get("VECTOR_IN_DOCKER"):
        logging.warning("listening on %s: anyone on this network can open the UI", args.host)

    hub = Hub()
    robot = make_robot("sim" if args.sim else "vector", serial=args.serial)
    core = Core(robot, Settings.load(), hub.emit, hub.audio_send, ollama_host=os.environ.get("OLLAMA_HOST"))
    app = create_app(core, hub)
    print(f"Vector Desk AI ({'simulator' if args.sim else 'robot'}) → http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
