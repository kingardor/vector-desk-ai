"""Vector's voice, switchable in the Lab:

- `omni`:   lfm3-omni's speech through Ollama (`/v1/audio/speech`), sentence by sentence.
- `vector`: the robot's own built-in voice (`say_text`). Real robot only.
- `off`:    captions only.

Where the sound comes out depends on the robot: the real Vector plays it on his speaker
(16 kHz WAV through `stream_wav_file`); the simulator streams it to the browser.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

from .asr import wav_bytes

log = logging.getLogger("voice")

ENGINES = ("omni", "vector", "off")
#: lfm3-omni's English voices.
OMNI_VOICES = ("male-american-english", "male-british-english", "female-american-english",
               "female-british-english")
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")


@dataclass
class Spoken:
    engine: str
    first_audio_s: float | None = None
    audio_s: float = 0.0
    total_s: float = 0.0
    error: str | None = None


#: Silence kept at each end of a clip. lfm3-omni pads clips with 0.15-0.3 s each side; the mic
#: stays closed until playback ends, so trailing padding was time a quick reply got clipped in.
KEEP_SILENCE_S = 0.08


def trim_silence(pcm: np.ndarray, rate: int, keep_s: float = KEEP_SILENCE_S) -> np.ndarray:
    """Cut leading and trailing near-silence (under 2% of the peak), keeping `keep_s` each side."""
    if not len(pcm):
        return pcm
    loud = np.nonzero(np.abs(pcm) > 0.02 * float(np.abs(pcm).max()))[0]
    if not len(loud):
        return pcm
    keep = int(keep_s * rate)
    return pcm[max(0, loud[0] - keep): loud[-1] + 1 + keep]


class BrowserSink:
    """Streams int16 chunks to the browser via `send(kind, payload)` and waits out playback."""

    def __init__(self, send: Callable[[str, object], bool]) -> None:
        self._send = send
        self.volume = 0.75

    def play(self, chunks: Iterator[np.ndarray], rate: int, abort: threading.Event, spoken: Spoken,
             started: float) -> None:
        if not self._send("voice_start", {"rate": rate, "volume": self.volume}):
            spoken.error = "no browser connected for audio"
        sent = 0.0
        play_start = None
        for chunk in chunks:
            if abort.is_set():
                break
            if spoken.first_audio_s is None:
                spoken.first_audio_s = time.time() - started
                play_start = time.time()
            self._send("voice_chunk", (np.clip(chunk, -1, 1) * 32767).astype(np.int16).tobytes())
            sent += len(chunk) / rate
        self._send("voice_end", {"aborted": abort.is_set()})
        spoken.audio_s = round(sent, 2)
        if play_start is not None and not abort.is_set():
            # The browser schedules chunks back to back from the first one's arrival.
            remaining = play_start + sent + 0.2 - time.time()
            abort.wait(max(0.0, remaining))


class RobotSink:
    def __init__(self, robot) -> None:
        self._robot = robot

    def play(self, chunks: Iterator[np.ndarray], rate: int, abort: threading.Event, spoken: Spoken,
             started: float) -> None:
        parts = list(chunks)
        audio = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        spoken.first_audio_s = time.time() - started
        spoken.audio_s = round(len(audio) / rate, 2)
        if abort.is_set() or not len(audio):
            return
        # Vector's speaker takes 8-16 kHz mono 16-bit.
        if rate != 16000:
            n = int(len(audio) * 16000 / rate)
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
        fd, path = tempfile.mkstemp(suffix=".wav")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(wav_bytes(audio, 16000))
            if not self._robot.play_wav(path):
                spoken.error = "robot speaker failed"
        finally:
            os.unlink(path)


class Voice:
    def __init__(self, robot, browser_send: Callable[[str, object], bool], omni_voice: str = OMNI_VOICES[0],
                 model: str = "lfm3-omni") -> None:
        self._robot = robot
        self._browser = BrowserSink(browser_send)
        self._robot_sink = RobotSink(robot)
        self.omni_voice = omni_voice
        self.model = model
        self.volume = 0.75
        self._lock = threading.Lock()

    def status(self) -> dict[str, str | None]:
        """None = usable, else why not. Shown next to each option in the Lab."""
        return {"omni": None, "vector": None if self._robot.can_speak_builtin() else "real robot only", "off": None}

    def warm_up(self) -> None:
        self._omni("Ready.")

    def speak(self, text: str, emotion: str, engine: str, abort: threading.Event) -> Spoken:
        text = " ".join(text.split())
        started = time.time()
        if not text or engine == "off":
            return Spoken(engine="off")
        if engine == "vector" and not self._robot.can_speak_builtin():
            engine = "omni"
        spoken = Spoken(engine=engine)
        with self._lock:
            try:
                if engine == "vector":
                    spoken.first_audio_s = 0.0
                    self._robot.say_builtin(text)
                else:
                    rate, chunks = self._chunks(text, abort)
                    sink = self._robot_sink if self._robot.kind != "sim" else self._browser
                    self._browser.volume = self.volume
                    sink.play(chunks, rate, abort, spoken, started)
            except Exception as e:  # noqa: BLE001 — a voice failure must not lose the reply
                spoken.error = f"{type(e).__name__}: {e}"[:160]
                log.warning("voice %s failed: %s", engine, e)
        spoken.total_s = round(time.time() - started, 2)
        return spoken

    def _chunks(self, text: str, abort: threading.Event) -> tuple[int, Iterator[np.ndarray]]:
        # lfm3-omni returns a whole WAV per request, so go sentence by sentence: the first one
        # starts playing while the rest are still being made.
        sentences = [x for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()] or [text]
        first_rate, first = self._omni(sentences[0])

        def rest() -> Iterator[np.ndarray]:
            yield first
            for sentence in sentences[1:]:
                if abort.is_set():
                    return
                yield self._omni(sentence)[1]

        return first_rate, rest()

    def _omni(self, text: str) -> tuple[int, np.ndarray]:
        body = json.dumps({"model": self.model, "input": text, "voice": self.omni_voice,
                           "response_format": "wav"}).encode()
        req = urllib.request.Request(f"{OLLAMA}/v1/audio/speech", body, {"Content-Type": "application/json"})
        raw = urllib.request.urlopen(req, timeout=60).read()
        # Streamed WAV: the header's length fields are placeholders, so trust the bytes instead.
        rate = int.from_bytes(raw[24:28], "little") or 24000
        pcm = np.frombuffer(raw[44 : 44 + (len(raw) - 44) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768
        return rate, trim_silence(pcm, rate)
