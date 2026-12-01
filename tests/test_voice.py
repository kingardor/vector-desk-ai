"""Voice out: engine choice and fallbacks, the browser stream, the robot speaker path."""

from __future__ import annotations

import os
import threading
import wave

import numpy as np
import pytest

from src.audio import voice as voice_mod
from src.audio.voice import Voice


class SpeakerRobot:
    kind = "vector"

    def __init__(self, ok=True, builtin=True):
        self.ok, self.builtin = ok, builtin
        self.played, self.said = [], []

    def can_speak_builtin(self):
        return self.builtin

    def say_builtin(self, text):
        self.said.append(text)

    def play_wav(self, path):
        with wave.open(path) as w:
            self.played.append((w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes(), path))
        return self.ok


class SimLike(SpeakerRobot):
    kind = "sim"

    def __init__(self):
        super().__init__(builtin=False)


@pytest.fixture
def omni(monkeypatch):
    """Fake lfm3-omni speech: 0.5 s of tone per sentence at 24 kHz, recording each request."""
    asked = []

    def fake(self, text):
        asked.append(text)
        return 24000, (0.2 * np.sin(np.arange(12000) / 10)).astype(np.float32)

    monkeypatch.setattr(Voice, "_omni", fake)
    return asked


def browser():
    sent = []
    return sent, (lambda kind, payload: sent.append((kind, payload)) or True)


def test_off_says_nothing(omni):
    sent, send = browser()
    v = Voice(SimLike(), send)
    assert v.speak("Hello", "happy", "off", threading.Event()).engine == "off"
    assert sent == [] and omni == []


def test_empty_text_says_nothing(omni):
    sent, send = browser()
    assert Voice(SimLike(), send).speak("   ", "happy", "omni", threading.Event()).engine == "off"


def test_sim_streams_to_browser_sentence_by_sentence(omni, monkeypatch):
    monkeypatch.setattr(voice_mod.time, "sleep", lambda s: None)
    sent, send = browser()
    v = Voice(SimLike(), send)
    abort = threading.Event()
    sp = v.speak("First one. Second one! Third?", "happy", "omni", abort)
    kinds = [k for k, _ in sent]
    assert kinds == ["voice_start", "voice_chunk", "voice_chunk", "voice_chunk", "voice_end"]
    assert sent[0][1] == {"rate": 24000, "volume": 0.75}
    assert omni == ["First one.", "Second one!", "Third?"]
    assert isinstance(sent[1][1], bytes) and len(sent[1][1]) == 12000 * 2   # int16
    assert sp.audio_s == pytest.approx(1.5) and sp.first_audio_s is not None


def test_abort_stops_between_sentences(omni):
    sent, send = browser()
    v = Voice(SimLike(), send)
    abort = threading.Event()
    original_send = send

    def send_then_abort(kind, payload):
        if kind == "voice_chunk":
            abort.set()
        return original_send(kind, payload)

    v._browser = voice_mod.BrowserSink(send_then_abort)
    v.speak("One. Two. Three.", "happy", "omni", abort)
    assert [k for k, _ in sent].count("voice_chunk") == 1
    assert sent[-1] == ("voice_end", {"aborted": True})
    assert len(omni) <= 2


def test_no_browser_connected_is_reported(omni):
    v = Voice(SimLike(), lambda kind, payload: False)
    sp = v.speak("Hello.", "happy", "omni", threading.Event())
    assert sp.error == "no browser connected for audio"


def test_robot_gets_16k_wav_and_file_is_cleaned_up(omni):
    robot = SpeakerRobot()
    Voice(robot, browser()[1]).speak("Hello there.", "happy", "omni", threading.Event())
    rate, ch, width, frames, path = robot.played[0]
    assert (rate, ch, width) == (16000, 1, 2)
    assert frames == pytest.approx(8000, abs=2)     # 0.5 s resampled from 24 kHz
    assert not os.path.exists(path)


def test_robot_speaker_failure_is_reported(omni):
    sp = Voice(SpeakerRobot(ok=False), browser()[1]).speak("Hi.", "happy", "omni", threading.Event())
    assert sp.error == "robot speaker failed"


def test_vector_builtin_voice(omni):
    robot = SpeakerRobot()
    sp = Voice(robot, browser()[1]).speak("Hi  there", "happy", "vector", threading.Event())
    assert robot.said == ["Hi there"] and sp.engine == "vector" and omni == []


def test_vector_voice_falls_back_in_sim(omni, monkeypatch):
    monkeypatch.setattr(voice_mod.time, "sleep", lambda s: None)
    sent, send = browser()
    sp = Voice(SimLike(), send).speak("Hi.", "happy", "vector", threading.Event())
    assert sp.engine == "omni" and omni == ["Hi."]


def test_status_reports_builtin_only_on_robot():
    assert Voice(SimLike(), browser()[1]).status()["vector"] == "real robot only"
    assert Voice(SpeakerRobot(), browser()[1]).status()["vector"] is None


def test_engine_exception_does_not_raise(monkeypatch):
    def boom(self, text):
        raise ConnectionError("ollama down")
    monkeypatch.setattr(Voice, "_omni", boom)
    sp = Voice(SimLike(), browser()[1]).speak("Hi.", "happy", "omni", threading.Event())
    assert "ollama down" in sp.error


def test_omni_wav_parsing(monkeypatch):
    import io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes((np.ones(2400) * 1000).astype(np.int16).tobytes())
    raw = bytearray(buf.getvalue())
    raw[40:44] = b"\xff\xff\xff\xff"      # streamed WAV: bogus length, as Ollama sends it

    class Resp:
        def read(self):
            return bytes(raw)

    monkeypatch.setattr(voice_mod.urllib.request, "urlopen", lambda req, timeout: Resp())
    rate, pcm = Voice(SimLike(), browser()[1])._omni("x")
    assert rate == 24000 and len(pcm) == 2400 and pcm[0] == pytest.approx(1000 / 32768)


def test_clip_padding_is_trimmed():
    """lfm3-omni pads each clip with silence; the mic stays shut until playback ends."""
    from src.audio.voice import trim_silence
    rate = 24000
    tone = (0.3 * np.sin(np.arange(rate // 2) / 5)).astype(np.float32)
    padded = np.concatenate([np.zeros(rate // 4, np.float32), tone, np.zeros(rate // 4, np.float32)])
    out = trim_silence(padded, rate)
    keep = int(voice_mod.KEEP_SILENCE_S * rate)
    assert abs(len(out) - (len(tone) + 2 * keep)) <= 2
    assert len(trim_silence(np.zeros(100, np.float32), rate)) == 100     # all silence: left alone
