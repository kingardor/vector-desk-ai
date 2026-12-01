"""Speech eval: does Vector hear the right thing, and only when he's addressed?

    docker compose run --rm vector python -m evals.speech               # all voices × conditions
    docker compose run --rm vector python -m evals.speech --voices 2    # quicker

A corpus of things you'd say to (and near) a desk robot is spoken by lfm3-omni's four English
voices (cached in evals/.cache), then put through the real pipeline: noise and level changes →
the Listener (Silero VAD, browser-sized chunks) → the lfm3-omni ear → the wake matcher.

Reported per condition:
  segmented   the sentence came out as exactly one utterance with words in it (noise-only
              segments, which the ear now returns as empty, don't count)
  WER         word error rate of the transcript
  wake hit    addressed sentences that woke him (with the command intact: command WER)
  false wake  sentences NOT addressed to him that woke him anyway (should be 0)
  ear         transcription time
"""

from __future__ import annotations

import argparse
import os
import hashlib
import json
import re
import statistics
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

from src.audio.asr import Ear
from src.audio.listener import Listener
from src.audio.wake import WakeMatcher

CACHE = Path(__file__).parent / ".cache"
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OUT = Path(__file__).parent / "results"
VOICES = ["male-american-english", "female-american-english", "male-british-english", "female-british-english"]

#: (sentence, addressed?, the command he should act on)
CORPUS = [
    ("Vector, move forward a little.", True, "move forward a little"),
    ("Hey Vector, what time is it?", True, "what time is it"),
    ("Vector, set a timer for five minutes.", True, "set a timer for five minutes"),
    ("Vector, what do you see?", True, "what do you see"),
    ("Okay Vector, turn left.", True, "turn left"),
    ("Vector, tell me a joke.", True, "tell me a joke"),
    ("Hey Vector, remember that my name is Priya.", True, "remember that my name is priya"),
    ("Vector, flip a coin.", True, "flip a coin"),
    ("Hi Vector, how are you today?", True, "how are you today"),
    ("Vector, what's fifteen percent of eighty?", True, "what's fifteen percent of eighty"),
    ("Vector, lift your arm and then wave.", True, "lift your arm and then wave"),
    ("Hey Vector, go back to your charger.", True, "go back to your charger"),
    ("I need to finish this report by Friday.", False, ""),
    ("Can you pass me the charger?", False, ""),
    ("Victoria said she would call later.", False, ""),
    ("The vector field points north here.", False, ""),
    ("We should get pizza tonight.", False, ""),
    ("I told Vector about it yesterday.", False, ""),
    ("Vector's battery seems fine to me.", False, ""),
    ("Honestly, the director loved the pitch.", False, ""),
]

RATE = 16000


def tts(text: str, voice: str) -> np.ndarray:
    key = hashlib.sha1(f"{voice}|{text}".encode()).hexdigest()[:16]
    path = CACHE / f"{key}.wav"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        body = json.dumps({"model": "lfm3-omni", "input": text, "voice": voice, "response_format": "wav"}).encode()
        req = urllib.request.Request(f"{OLLAMA}/v1/audio/speech", body, {"Content-Type": "application/json"})
        raw = urllib.request.urlopen(req, timeout=60).read()
        rate = int.from_bytes(raw[24:28], "little") or 24000
        pcm = np.frombuffer(raw[44: 44 + (len(raw) - 44) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768
        x = np.interp(np.arange(0, len(pcm), rate / RATE), np.arange(len(pcm)), pcm).astype(np.float32)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def _noise(n: int, rng) -> np.ndarray:
    """Pink-ish room noise: white noise through a gentle low-pass."""
    white = rng.standard_normal(n).astype(np.float32)
    return np.convolve(white, np.ones(8) / 8, mode="same").astype(np.float32)


def condition(speech: np.ndarray, name: str, rng) -> np.ndarray:
    lead, tail = int(0.8 * RATE), int(1.5 * RATE)
    x = np.concatenate([np.zeros(lead, np.float32), speech, np.zeros(tail, np.float32)])
    rms = float(np.sqrt(np.mean(speech ** 2))) or 1e-3
    if name == "clean":
        return x
    if name == "noisy":                      # 10 dB SNR room noise throughout
        n = _noise(len(x), rng)
        return x + n * (rms / 10 ** (10 / 20)) / (float(np.sqrt(np.mean(n ** 2))) or 1)
    if name == "quiet":                      # 20 dB quieter: across the room
        return x * 10 ** (-20 / 20)
    if name == "noise_first":                # 1.5 s of louder noise before speaking, then 15 dB SNR
        n = _noise(len(x) + int(1.5 * RATE), rng)
        n *= (rms / 10 ** (15 / 20)) / (float(np.sqrt(np.mean(n ** 2))) or 1)
        return np.concatenate([np.zeros(int(1.5 * RATE), np.float32), x]) + n
    raise ValueError(name)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


NUMS = {"5": "five", "15": "fifteen", "80": "eighty", "%": "percent"}


def norm(ws: list[str]) -> list[str]:
    return [NUMS.get(w, w) for w in ws]


def wer(ref: str, hyp: str) -> float:
    r, h = norm(words(ref.replace("%", " percent"))), norm(words(hyp.replace("%", " percent")))
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--voices", type=int, default=4)
    p.add_argument("--conditions", default="clean,noisy,quiet,noise_first")
    a = p.parse_args()
    import ollama

    ear = Ear(ollama.Client(), "lfm3-omni")
    wake = WakeMatcher(["vector"])
    rng = np.random.default_rng(7)
    rows = []
    voices = VOICES[: a.voices]
    print(f"{len(CORPUS)} sentences × {len(voices)} voices × {len(a.conditions.split(','))} conditions")
    for voice in voices:
        for text, addressed, command in CORPUS:
            speech = tts(text, voice)
            for cond in a.conditions.split(","):
                audio = condition(speech, cond, rng)
                utterances = []
                li = Listener(lambda u, m: utterances.append(u), lambda e: None)
                pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
                for i in range(0, len(pcm), 1600):
                    li.feed(pcm[i:i + 1600])
                started = time.time()
                heard = [ear.transcribe(u) for u in utterances]
                ear_s = (time.time() - started) / max(1, len(utterances))
                transcript = " ".join(h for h in heard if h)
                woke = [wake.match(h) for h in heard if h]
                woke = [w for w in woke if w is not None]
                rows.append({"voice": voice, "condition": cond, "text": text, "addressed": addressed,
                             "segments": sum(1 for h in heard if h), "vad_segments": len(utterances), "heard": transcript, "wer": wer(text, transcript),
                             "woke": bool(woke), "command": woke[0] if woke else None,
                             "command_wer": wer(command, woke[0]) if woke and addressed else None, "ear_s": ear_s})
                r = rows[-1]
                flag = "" if (r["woke"] == addressed and r["segments"] == 1) else "  ✗"
                print(f"{cond:11} {voice[:14]:14} {r['segments']} {r['wer']:.2f} {'W' if r['woke'] else '-'}  "
                      f"{text[:40]:40} → {transcript[:50]!r}{flag}")

    print(f"\n{'condition':12} {'segmented':>9} {'WER':>6} {'wake hit':>9} {'cmd WER':>8} {'false wake':>11} {'ear':>6}")
    for cond in a.conditions.split(","):
        rs = [r for r in rows if r["condition"] == cond]
        addr = [r for r in rs if r["addressed"]]
        other = [r for r in rs if not r["addressed"]]
        cmd = [r["command_wer"] for r in addr if r["command_wer"] is not None]
        print(f"{cond:12} {sum(r['segments'] == 1 for r in rs):>4}/{len(rs):<4} "
              f"{statistics.mean(r['wer'] for r in rs):>6.1%} "
              f"{sum(r['woke'] for r in addr):>4}/{len(addr):<4} "
              f"{(statistics.mean(cmd) if cmd else 0):>8.1%} "
              f"{sum(r['woke'] for r in other):>5}/{len(other):<5} "
              f"{statistics.mean(r['ear_s'] for r in rs):>5.2f}s")
    OUT.mkdir(exist_ok=True)
    path = OUT / f"speech-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(rows, indent=1))
    print(f"\n→ {path}")


if __name__ == "__main__":
    main()
