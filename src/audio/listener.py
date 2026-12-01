"""Turns a stream of microphone audio into utterances.

The browser sends 16 kHz mono int16 PCM in whatever chunk size it likes; this re-slices it
into Silero's 512-sample windows (veronica-harness `AudioSession`), keeps a short pre-roll so
the first syllable isn't clipped (the old endpointer started the clip at the VAD trigger and
regularly lost the "V" of "Vector"), and hands a finished utterance to `on_utterance`.

Two ways in: hands-free (VAD decides where speech starts and ends) and push-to-talk (the
user's key or button decides; VAD is only used to reject a press with nobody talking).
While Vector is speaking, or the mic is muted, audio is dropped on the floor, not queued, so
nothing stale is waiting when listening resumes. One exception, only while he speaks (never
while muted): the last half second is held in memory, so a reply that starts the moment he
stops ("Yes?" → "Anything.") keeps its first syllable instead of arriving as "Thing.". It only
becomes part of an utterance if speech is detected right after listening resumes.
"""

from __future__ import annotations

import collections
import time
from typing import Callable

import numpy as np

from .vad import FRAME_SAMPLES, SAMPLE_RATE, Vad

FRAME_BYTES = FRAME_SAMPLES * 2
PREROLL_FRAMES = 10                 # 320 ms
RESUME_FRAMES = 16                  # 512 ms heard while Vector spoke, offered when listening resumes
MIN_SPEECH_S = 0.3
MAX_UTTERANCE_S = 15.0


class Listener:
    def __init__(
        self,
        on_utterance: Callable[[np.ndarray, dict], None],
        on_event: Callable[[str], None],
        threshold: float = 0.5,
        end_pause_s: float = 0.6,
    ) -> None:
        self._on_utterance = on_utterance
        self._on_event = on_event
        self.configure(threshold, end_pause_s)
        self._leftover = b""
        self._preroll: collections.deque[np.ndarray] = collections.deque(maxlen=PREROLL_FRAMES)
        self._buf: list[np.ndarray] = []
        self._collecting = False
        self._ptt = False
        self._speech_seen = False
        self.enabled = True          # false while muted or while Vector talks
        self._hold = False           # while disabled: keep the tail (Vector talking), or nothing (muted)
        self._tail: collections.deque[np.ndarray] = collections.deque(maxlen=RESUME_FRAMES)
        self._resume_left = 0        # frames left in which the held tail may still start an utterance

    def configure(self, threshold: float, end_pause_s: float) -> None:
        self.threshold = threshold
        self.end_pause_s = end_pause_s
        self._vad = Vad(threshold=threshold, min_silence_ms=int(end_pause_s * 1000))

    def set_enabled(self, enabled: bool, hold: bool = False) -> None:
        """`hold`: while disabled, keep the last half second (Vector is talking). Never when muted."""
        if not enabled:
            self._hold = hold
            if not hold:
                self._tail.clear()
        if enabled == self.enabled:
            return
        self.enabled = enabled
        if not enabled:
            self._drop()
            self._tail.clear()
        elif self._hold and self._tail:
            # Listening resumes: if the user is already talking, the utterance starts in the tail.
            self._preroll = collections.deque(self._tail, maxlen=PREROLL_FRAMES + RESUME_FRAMES)
            self._resume_left = RESUME_FRAMES
            self._tail.clear()
            self._hold = False

    def _drop(self) -> None:
        self._vad.reset()
        self._leftover = b""
        self._preroll = collections.deque(maxlen=PREROLL_FRAMES)
        self._resume_left = 0
        self._buf = []
        if self._collecting:
            self._on_event("idle")
        self._collecting = False
        self._ptt = False

    # ── Push-to-talk ────────────────────────────────────────────────────────

    def ptt_start(self) -> None:
        if not self.enabled:
            return
        self._vad.reset()
        self._ptt = True
        self._collecting = True
        self._speech_seen = False
        self._buf = list(self._preroll)
        self._on_event("hearing")

    def ptt_stop(self) -> None:
        if not self._ptt:
            return
        self._ptt = False
        self._finish(push_to_talk=True)

    # ── Audio in ────────────────────────────────────────────────────────────

    def feed(self, chunk: bytes) -> None:
        if not self.enabled and not self._hold:
            return
        data = self._leftover + chunk
        n = len(data) - len(data) % FRAME_BYTES
        self._leftover = data[n:]
        for i in range(0, n, FRAME_BYTES):
            frame = np.frombuffer(data[i : i + FRAME_BYTES], dtype=np.int16).astype(np.float32) / 32768.0
            if self.enabled:
                self._frame(frame)
            else:
                self._tail.append(frame)    # held, not listened to: see set_enabled

    def _frame(self, frame: np.ndarray) -> None:
        result = self._vad.process(frame)
        if self._ptt:
            self._buf.append(frame)
            if result and "start" in result:
                self._speech_seen = True
            if len(self._buf) * FRAME_SAMPLES > MAX_UTTERANCE_S * SAMPLE_RATE:
                self.ptt_stop()
            return

        if not self._collecting:
            self._preroll.append(frame)
            if result and "start" in result:
                self._collecting = True
                self._speech_seen = True
                self._buf = list(self._preroll)
                self._resume_left = 0
                self._on_event("hearing")
            elif self._resume_left:
                self._resume_left -= 1
                if not self._resume_left:       # nobody was mid-sentence: back to the normal pre-roll
                    self._preroll = collections.deque(list(self._preroll)[-PREROLL_FRAMES:], maxlen=PREROLL_FRAMES)
            return

        self._buf.append(frame)
        too_long = len(self._buf) * FRAME_SAMPLES > MAX_UTTERANCE_S * SAMPLE_RATE
        if (result and "end" in result) or too_long:
            self._finish(push_to_talk=False)

    def _finish(self, push_to_talk: bool) -> None:
        audio = np.concatenate(self._buf) if self._buf else np.zeros(0, np.float32)
        speech = self._speech_seen
        self._buf = []
        self._collecting = False
        self._preroll = collections.deque(maxlen=PREROLL_FRAMES)
        self._resume_left = 0
        self._vad.reset()
        if not speech or len(audio) < MIN_SPEECH_S * SAMPLE_RATE:
            self._on_event("idle")
            return
        self._on_utterance(audio, {"ended_at": time.time(), "push_to_talk": push_to_talk,
                                   "seconds": round(len(audio) / SAMPLE_RATE, 2)})
