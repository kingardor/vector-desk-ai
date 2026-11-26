"""HTTP + WebSocket front for the web UI.

- `/ws`           JSON both ways: events out, commands in.
- `/audio`        the microphone in (binary 16 kHz int16), Vector's voice out (binary int16
                  chunks between `voice_start` / `voice_end` JSON messages, simulator only).
- `/camera.mjpeg` live camera. One encoder thread shared by every viewer (the old endpoint
                  JPEG-encoded per client, inside the event loop).
- `/look/{id}.jpg` the exact frame the brain was shown for a turn.
- `POST /sim/camera` webcam frames from the browser, giving the simulated robot eyes.

Binds to 127.0.0.1 by default. WebSockets refuse a foreign `Origin`, so another website open
in the same browser can't drive the robot or listen to the mic.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

log = logging.getLogger("server")
WEB = Path(__file__).resolve().parents[1] / "web"


class Hub:
    """Owns the event loop side: page sockets, the audio socket, thread-safe emit."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.pages: set[WebSocket] = set()
        self.audio: WebSocket | None = None
        self._audio_q: asyncio.Queue | None = None

    def emit(self, event: dict) -> None:
        if self.loop is None:
            return
        self.loop.call_soon_threadsafe(self._broadcast, event)

    def _broadcast(self, event: dict) -> None:
        text = json.dumps(event, default=str)
        for ws in list(self.pages):
            asyncio.ensure_future(self._send(ws, text))

    async def _send(self, ws: WebSocket, text: str) -> None:
        try:
            await ws.send_text(text)
        except Exception:  # noqa: BLE001 — closed underneath us
            self.pages.discard(ws)

    def audio_send(self, kind: str, payload) -> bool:
        """From the voice thread. Order is kept by a single queue drained by the socket."""
        if self.loop is None or self.audio is None or self._audio_q is None:
            return False
        self.loop.call_soon_threadsafe(self._audio_q.put_nowait, (kind, payload))
        return True


class CameraPump:
    """Encodes the robot's camera at up to 8 fps while somebody is watching."""

    def __init__(self, robot) -> None:
        self._robot = robot
        self.jpeg: bytes = b""
        self.seq = 0
        self.viewers = 0
        self._last_frame = None
        threading.Thread(target=self._run, name="camera", daemon=True).start()

    def _run(self) -> None:
        while True:
            time.sleep(0.125)
            if self.viewers <= 0:
                continue
            try:
                frame = self._robot.camera_frame()
            except Exception:  # noqa: BLE001
                frame = None
            if frame is None or frame is self._last_frame:
                continue
            self._last_frame = frame
            buf = io.BytesIO()
            frame.convert("RGB").save(buf, format="JPEG", quality=75)
            self.jpeg, self.seq = buf.getvalue(), self.seq + 1


def _same_origin(ws: WebSocket) -> bool:
    origin = ws.headers.get("origin")
    if not origin:
        return True  # non-browser clients
    return urlparse(origin).netloc == ws.headers.get("host")


def create_app(core, hub: Hub) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        hub.loop = asyncio.get_running_loop()
        hub._audio_q = asyncio.Queue()
        # Connecting to the robot and loading models can take a while: not on the event loop.
        threading.Thread(target=core.start, name="core-start", daemon=True).start()
        yield
        core.stop()

    app = FastAPI(title="Vector Desk AI", docs_url=None, redoc_url=None, lifespan=lifespan)
    camera = CameraPump(core.robot)

    @app.middleware("http")
    async def _revalidate(request: Request, call_next):
        # The UI is a few small local files: always revalidate so an edit shows on reload.
        response = await call_next(request)
        if request.url.path.endswith((".js", ".css", ".html", ".svg", "/")):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/api/state")
    async def state() -> JSONResponse:
        snap = await asyncio.to_thread(core.snapshot)  # asks Ollama which models are installed
        return JSONResponse(json.loads(json.dumps(snap, default=str)))

    @app.websocket("/ws")
    async def ws_events(ws: WebSocket) -> None:
        if not _same_origin(ws):
            await ws.close(code=4403)
            return
        await ws.accept()
        hub.pages.add(ws)
        await ws.send_text(json.dumps(await asyncio.to_thread(core.snapshot), default=str))
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                if isinstance(msg, dict) and "cmd" in msg:
                    await asyncio.to_thread(core.command, str(msg["cmd"]), msg)
        except (WebSocketDisconnect, json.JSONDecodeError):
            pass
        finally:
            hub.pages.discard(ws)

    @app.websocket("/audio")
    async def ws_audio(ws: WebSocket) -> None:
        if not _same_origin(ws):
            await ws.close(code=4403)
            return
        await ws.accept()
        if hub.audio is not None:  # one microphone at a time: the newest tab wins
            try:
                await hub.audio.close(code=4000)
            except Exception:  # noqa: BLE001
                pass
        hub.audio = ws

        async def sender() -> None:
            while True:
                kind, payload = await hub._audio_q.get()
                if isinstance(payload, bytes):
                    await ws.send_bytes(payload)
                else:
                    await ws.send_text(json.dumps({"type": kind, **payload}))

        task = asyncio.create_task(sender())
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    core.listener.feed(msg["bytes"])
                elif msg.get("text"):
                    data = json.loads(msg["text"])
                    if data.get("type") == "ptt":
                        core.command("ptt", data)
        except (WebSocketDisconnect, RuntimeError, json.JSONDecodeError):
            pass
        finally:
            task.cancel()
            if hub.audio is ws:
                hub.audio = None

    @app.get("/camera.mjpeg")
    async def camera_stream() -> StreamingResponse:
        async def frames():
            camera.viewers += 1
            seq = -1
            try:
                while True:
                    if camera.seq != seq and camera.jpeg:
                        seq = camera.seq
                        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + camera.jpeg + b"\r\n")
                    await asyncio.sleep(0.05)
            finally:
                camera.viewers -= 1

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/look/{turn_id}.jpg")
    async def look(turn_id: int) -> Response:
        data = core.looks.get(turn_id)
        if data is None:
            return Response(status_code=404)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    @app.post("/sim/camera")
    async def sim_camera(request: Request) -> Response:
        if not hasattr(core.robot, "push_camera_frame"):
            return Response(status_code=404)
        body = await request.body()
        if len(body) > 2_000_000:
            return Response(status_code=413)
        try:
            core.robot.push_camera_frame(Image.open(io.BytesIO(body)))
        except Exception:  # noqa: BLE001 — not an image
            return Response(status_code=400)
        return Response(status_code=204)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/", StaticFiles(directory=WEB), name="web")
    return app
