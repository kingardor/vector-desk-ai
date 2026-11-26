"""Silero VAD, ONNX backend, via the `silero-vad` package's streaming `VADIterator`.

From veronica-harness: one ONNX session per process, but a shallow copy with fresh recurrent
state per stream. Silero keeps its state on the model object, so two streams sharing one model
would interleave each other's history; the InferenceSession itself is stateless and is shared.
"""

from __future__ import annotations

import copy
import threading

import numpy as np
from silero_vad import VADIterator, load_silero_vad

FRAME_SAMPLES = 512  # Silero's native window at 16 kHz (32 ms)
SAMPLE_RATE = 16000

_BASE = None
_LOCK = threading.Lock()


def _stream_model():  # noqa: ANN202 — silero's OnnxWrapper
    global _BASE
    with _LOCK:
        if _BASE is None:
            _BASE = load_silero_vad(onnx=True)
    model = copy.copy(_BASE)
    model.reset_states()
    return model


class Vad:
    def __init__(self, threshold: float = 0.5, min_silence_ms: int = 600, speech_pad_ms: int = 30) -> None:
        self._iterator = VADIterator(
            _stream_model(),
            threshold=threshold,
            sampling_rate=SAMPLE_RATE,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )
        self.in_speech = False

    def reset(self) -> None:
        self._iterator.reset_states()
        self.in_speech = False

    def process(self, frame: np.ndarray) -> dict | None:
        """One 512-sample float32 frame. Returns {'start': n} / {'end': n} on a boundary."""
        result = self._iterator(frame, return_seconds=False)
        if result is not None:
            self.in_speech = "start" in result
        return result
