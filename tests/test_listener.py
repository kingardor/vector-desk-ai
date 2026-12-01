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


# ── Listening resumes after Vector speaks ───────────────────────────────────

def _has_voice_start(audio, speech, lead):
    """Is the very start of the voice (its first 32 ms) inside the utterance? Found by normalised
    cross-correlation: the int16 round trip changes samples by a hair, so no exact search."""
    seg = speech[lead:lead + 512].astype(np.float64)
    a = audio.astype(np.float64)
    if len(a) < len(seg):
        return False
    dots = np.correlate(a, seg, mode="valid")
    energy = np.sqrt(np.convolve(a * a, np.ones(len(seg)), mode="valid")) * np.linalg.norm(seg)
    return float(np.max(dots / np.maximum(energy, 1e-12))) > 0.99


def test_reply_started_while_he_spoke_keeps_its_first_syllable():
    """He says "Yes?", the user answers the moment he stops: the start of the answer arrived
    while the mic was closed. The held tail puts it back ("Anything", not "Thing")."""
    speech = clip("move_and_lift.wav")
    lead = int(np.argmax(np.abs(speech) > 0.02))
    cut = lead + int(0.25 * 16000)                     # the first 250 ms of the voice came in while he spoke
    li, got, _ = collect()
    li.set_enabled(False, hold=True)                   # Vector talking
    stream(li, np.concatenate([silence(0.5), speech[:cut]]))
    li.set_enabled(True)                               # he stopped
    stream(li, np.concatenate([speech[cut:], silence(1.5)]))
    assert len(got) == 1 and _has_voice_start(got[0][0], speech, lead)


def test_without_hold_the_start_is_lost():
    """The old behaviour, and still what happens when muted: the first part is gone."""
    speech = clip("move_and_lift.wav")
    lead = int(np.argmax(np.abs(speech) > 0.02))
    cut = lead + int(0.25 * 16000)
    li, got, _ = collect()
    li.set_enabled(False)
    stream(li, np.concatenate([silence(0.5), speech[:cut]]))
    li.set_enabled(True)
    stream(li, np.concatenate([speech[cut:], silence(1.5)]))
    assert len(got) == 1 and not _has_voice_start(got[0][0], speech, lead)


def test_held_tail_alone_never_becomes_an_utterance():
    """What was heard while he spoke (his own voice, say) is only used if the user is talking
    when listening resumes."""
    li, got, _ = collect()
    li.set_enabled(False, hold=True)
    stream(li, clip("move_and_lift.wav"))
    li.set_enabled(True)
    stream(li, silence(2))
    assert got == []
    from src.audio.listener import PREROLL_FRAMES
    assert li._preroll.maxlen == PREROLL_FRAMES        # back to the normal pre-roll


def test_muting_while_he_speaks_drops_the_tail():
    li, got, _ = collect()
    li.set_enabled(False, hold=True)
    stream(li, clip("move_and_lift.wav"))
    li.set_enabled(False, hold=False)                  # muted mid-line
    assert len(li._tail) == 0
    stream(li, clip("move_and_lift.wav"))
    assert len(li._tail) == 0
