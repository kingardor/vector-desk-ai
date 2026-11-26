"""HTTP and WebSocket surface: pages, state, origin checks, commands, mic in, camera upload."""

from __future__ import annotations

import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from src.server import CameraPump, Hub, create_app


@pytest.fixture
def stack(make_core, fast_sim, monkeypatch):
    hub = Hub()
    core = make_core(fast_sim)
    core._emit = hub.emit
    core.start = lambda: None                       # no robot connect / model warm-up in tests
    monkeypatch.setattr(core.brain, "available", lambda: True)
    app = create_app(core, hub)
    with TestClient(app) as client:
        yield client, core, hub


def jpeg(size=(64, 36), color=(255, 0, 0)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def test_index_and_assets(stack):
    client, *_ = stack
    r = client.get("/")
    assert r.status_code == 200 and "Vector" in r.text and r.headers["cache-control"] == "no-cache"
    for path in ("/app.js", "/style.css", "/icons.svg", "/mic-worklet.js", "/fonts/Geist.woff2", "/img/avatar.jpg"):
        assert client.get(path).status_code == 200, path


def test_ui_has_no_external_requests(stack):
    client, *_ = stack
    import re
    text = client.get("/").text + client.get("/style.css").text + client.get("/app.js").text
    urls = re.findall(r"https?://[^\s'\"`)]+", text)
    assert urls == [], urls      # fonts, icons and scripts are all bundled


def test_state(stack):
    client, core, _ = stack
    d = client.get("/api/state").json()
    assert d["mode"] == "sim" and d["model"]["id"] == "lfm3-omni" and d["model"]["available"]


def test_ws_rejects_foreign_origin(stack):
    client, *_ = stack
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_text()


def test_audio_ws_rejects_foreign_origin(stack):
    client, *_ = stack
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/audio", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_text()


def test_ws_same_origin_gets_snapshot_and_takes_commands(stack):
    client, core, _ = stack
    with client.websocket_connect("/ws", headers={"origin": "http://testserver"}) as ws:
        snap = json.loads(ws.receive_text())
        assert snap["type"] == "snapshot"
        ws.send_text(json.dumps({"cmd": "sim", "name": "picked_up", "value": True}))
        # the change comes back as a broadcast event
        for _ in range(20):
            ev = json.loads(ws.receive_text())
            if ev["type"] in ("robot", "sensors") and ev.get("sensors", {}).get("picked_up"):
                break
        else:
            pytest.fail("no sensor event")
    assert core.robot.sensors().picked_up


def test_ws_text_command_queues_a_turn(stack):
    client, core, _ = stack
    with client.websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"cmd": "text", "text": "Hi Vector"}))
        ws.send_text("not json")           # ignored, socket closes cleanly
    assert core._jobs.get(timeout=2)[:2] == ("typed", "Hi Vector")


def test_audio_ws_feeds_the_listener_and_ptt(stack, monkeypatch):
    client, core, hub = stack
    fed, ptt = [], []
    monkeypatch.setattr(core.listener, "feed", fed.append)
    monkeypatch.setattr(core.listener, "ptt_start", lambda: ptt.append("on"))
    monkeypatch.setattr(core.listener, "ptt_stop", lambda: ptt.append("off"))
    with client.websocket_connect("/audio") as ws:
        ws.send_bytes(b"\x00\x01" * 512)
        ws.send_text(json.dumps({"type": "ptt", "on": True}))
        ws.send_text(json.dumps({"type": "ptt", "on": False}))
        ws.send_bytes(b"\x00\x00" * 10)
        ws.close()
    assert fed[0] == b"\x00\x01" * 512 and ptt == ["on", "off"]


def test_voice_goes_out_on_the_audio_socket(stack):
    client, core, hub = stack
    with client.websocket_connect("/audio") as ws:
        assert hub.audio_send("voice_start", {"rate": 24000})
        hub.audio_send("voice_chunk", b"\x01\x02")
        hub.audio_send("voice_end", {"aborted": False})
        assert json.loads(ws.receive_text()) == {"type": "voice_start", "rate": 24000}
        assert ws.receive_bytes() == b"\x01\x02"
        assert json.loads(ws.receive_text())["type"] == "voice_end"


def test_audio_send_without_a_browser(stack):
    _, _, hub = stack
    assert hub.audio_send("voice_start", {"rate": 1}) is False


def test_sim_camera_upload(stack):
    client, core, _ = stack
    assert client.post("/sim/camera", content=jpeg()).status_code == 204
    assert core.robot.has_live_camera() and core.robot.camera_frame().getpixel((3, 3))[0] > 200


def test_sim_camera_rejects_junk_and_huge(stack):
    client, *_ = stack
    assert client.post("/sim/camera", content=b"hello").status_code == 400
    assert client.post("/sim/camera", content=b"\xff" * 2_100_000).status_code == 413


def test_sim_camera_not_available_on_a_real_robot(make_core, fake_robot):
    hub, core = Hub(), make_core(fake_robot)
    core.start = lambda: None
    with TestClient(create_app(core, hub)) as client:
        assert client.post("/sim/camera", content=jpeg()).status_code == 404


def test_look_frames(stack):
    client, core, _ = stack
    assert client.get("/look/7.jpg").status_code == 404
    core.looks[7] = jpeg()
    r = client.get("/look/7.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"


def test_camera_pump_encodes_only_for_viewers(fast_sim):
    import time
    pump = CameraPump(fast_sim)
    time.sleep(0.3)
    assert pump.seq == 0                    # nobody watching: no work
    pump.viewers = 1
    for _ in range(40):
        if pump.seq:
            break
        time.sleep(0.05)
    assert pump.seq >= 1 and pump.jpeg[:2] == b"\xff\xd8"
    seq = pump.seq
    time.sleep(0.4)
    assert pump.seq == seq                  # same placeholder frame: not re-encoded
