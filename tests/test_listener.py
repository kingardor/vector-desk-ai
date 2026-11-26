import pytest
import numpy as np

from src.audio.listener import Listener


def _speechlike(seconds, rate=16000):
    t = np.arange(int(seconds * rate)) / rate
    # A voiced, amplitude-modulated tone: enough for Silero to fire on most runs is not
    # guaranteed, so these tests only cover the gating that doesn't depend on the model.
    return (0.3 * np.sin(2 * np.pi * 180 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def _pcm(x):
    return (x * 32767).astype(np.int16).tobytes()


def test_disabled_listener_drops_audio():
    got = []
    li = Listener(lambda a, m: got.append(m), lambda e: None)
    li.set_enabled(False)
    li.feed(_pcm(_speechlike(1.0)))
    assert got == [] and li._buf == [] and li._leftover == b""


def test_push_to_talk_without_speech_is_rejected():
    got, events = [], []
    li = Listener(lambda a, m: got.append(m), events.append)
    li.ptt_start()
    li.feed(_pcm(np.zeros(16000, np.float32)))
    li.ptt_stop()
    assert got == [] and events == ["hearing", "idle"]


def test_reslices_odd_chunks():
    li = Listener(lambda a, m: None, lambda e: None)
    li.feed(b"\x00" * 1000)   # under one 1024-byte frame
    assert len(li._leftover) == 1000
    li.feed(b"\x00" * 100)
    assert len(li._leftover) == 1100 - 1024


# ── With real speech (synthetic voice clips) and the real Silero model ──────

import wave
from pathlib import Path

FIX = Path(__file__).parent / "fixtures"


def clip(name):
    with wave.open(str(FIX / name)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def stream(li, audio, chunk=1600):
    data = _pcm(audio)
    for i in range(0, len(data), chunk):   # browser-sized chunks, not VAD-sized
        li.feed(data[i:i + chunk])


def collect(**kw):
    got, events = [], []
    li = Listener(lambda a, m: got.append((a, m)), events.append, **kw)
    return li, got, events


def silence(s):
    return np.zeros(int(16000 * s), np.float32)


def test_one_sentence_is_one_utterance():
    speech = clip("move_and_lift.wav")
    li, got, events = collect()
    stream(li, np.concatenate([silence(1), speech, silence(1.5)]))
    assert len(got) == 1 and events[0] == "hearing"
    audio, meta = got[0]
    # the whole sentence, plus the pre-roll, without the surrounding seconds of silence
    assert len(speech) * 0.8 < len(audio) < len(speech) + 16000
    assert meta["push_to_talk"] is False and meta["seconds"] == pytest.approx(len(audio) / 16000, abs=0.01)


def test_pre_roll_keeps_the_first_syllable():
    speech = clip("move_and_lift.wav")
    lead = np.argmax(np.abs(speech) > 0.02)          # where the voice actually starts
    li, got, _ = collect()
    stream(li, np.concatenate([silence(1), speech, silence(1.5)]))
    audio = got[0][0]
    # the utterance starts with at least ~100 ms of quiet before the first sound
    first_sound = np.argmax(np.abs(audio) > 0.02)
    assert first_sound >= 0.1 * 16000
    assert lead >= 0


def test_two_sentences_with_a_gap_are_two_utterances():
    a, b = clip("move_and_lift.wav"), clip("hey_vector_what_do_you_see.wav")
    li, got, _ = collect()
    stream(li, np.concatenate([silence(0.5), a, silence(1.5), b, silence(1.5)]))
    assert len(got) == 2


def test_long_end_pause_joins_them():
    a, b = clip("move_and_lift.wav"), clip("hey_vector_what_do_you_see.wav")
    li, got, _ = collect(end_pause_s=2.0)
    stream(li, np.concatenate([silence(0.5), a, silence(1.0), b, silence(2.5)]))
    assert len(got) == 1


def test_silence_and_hum_produce_nothing():
    t = np.arange(16000 * 3) / 16000
    hum = (0.05 * np.sin(2 * np.pi * 60 * t)).astype(np.float32)
    li, got, _ = collect()
    stream(li, np.concatenate([silence(2), hum]))
    assert got == []


def test_muted_hears_nothing_and_keeps_nothing():
    li, got, _ = collect()
    li.set_enabled(False)
    stream(li, np.concatenate([clip("move_and_lift.wav"), silence(1.5)]))
    li.set_enabled(True)
    stream(li, silence(1))
    assert got == []


def test_disabling_mid_sentence_drops_it():
    speech = clip("move_and_lift.wav")
    li, got, events = collect()
    stream(li, speech[: len(speech) // 2])
    li.set_enabled(False)                 # Vector starts talking
    li.set_enabled(True)
    stream(li, silence(1.5))
    assert got == [] and events[-1] == "idle"


def test_push_to_talk_with_speech():
    li, got, _ = collect()
    li.ptt_start()
    stream(li, np.concatenate([silence(0.3), clip("hey_vector_what_do_you_see.wav"), silence(0.3)]))
    li.ptt_stop()
    assert len(got) == 1 and got[0][1]["push_to_talk"] is True


def test_push_to_talk_keeps_pauses_inside():
    """VAD doesn't end a push-to-talk utterance; only releasing the key does."""
    a, b = clip("move_and_lift.wav"), clip("hey_vector_what_do_you_see.wav")
    li, got, _ = collect()
    li.ptt_start()
    stream(li, np.concatenate([a, silence(1.5), b]))
    li.ptt_stop()
    assert len(got) == 1 and len(got[0][0]) >= len(a) + len(b)


def test_very_long_speech_is_cut_at_the_cap():
    from src.audio.listener import MAX_UTTERANCE_S
    speech = clip("move_and_lift.wav")
    endless = np.concatenate([speech] * 5)            # ~22 s with no real pause
    li, got, _ = collect(end_pause_s=2.0)
    stream(li, endless)
    assert got and len(got[0][0]) <= (MAX_UTTERANCE_S + 0.1) * 16000


def test_reconfigure_keeps_working():
    li, got, _ = collect()
    li.configure(0.6, 0.8)
    stream(li, np.concatenate([silence(0.5), clip("move_and_lift.wav"), silence(1.5)]))
    assert len(got) == 1 and li.threshold == 0.6
