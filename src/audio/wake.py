"""Wake-word matching, adapted from veronica-harness.

Speech-to-text renders a spoken name differently almost every time ("Vector", "Victor",
"Vecter", "Vector's"), and a wake word that works four times in five is worse than none,
because the failures are silent. So a token is judged by similarity to each wake name, not
by a literal compare, and only near the start of the utterance: "Vector, lift your arm" is
an address, "I told Vector about it" is not.

Replaces the old substring test, which woke on any sentence containing "vector" anywhere,
including "vectorize" and a name mentioned in passing.

Pure and string-only: testable without audio, a model or a socket.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

#: 0.78 accepts "victor" and "vecter" (0.83 each) and rejects "doctor"/"factor" (0.67). Short
#: names sit close to ordinary words ("sector" also scores 0.83), so `_NEAR_MISSES`,
#: `WAKE_MAX_TOKEN_INDEX` and the filler rule do as much of the work as the threshold.
WAKE_SIMILARITY = 0.78
#: The name split across two tokens ("vec tor", "vic tor"): scored joined, against a higher floor.
WAKE_PAIR_SIMILARITY = 0.88
#: How far in the name may appear: "Vector, ...", "Hey Vector, ...", "OK so Vector ...".
WAKE_MAX_TOKEN_INDEX = 2
_PREFIXES = {"hey", "ok", "okay", "hi", "high", "hello", "yo", "um", "uh", "oh"}
#: Real words that score over the threshold and are never meant as his name.
_NEAR_MISSES = {"sector", "nectar", "lector", "rector", "hector", "director", "detector", "vectors", "victoria",
                "doctor", "factor", "actor", "victory"}

#: Sound classes for a consonant skeleton. Speech-to-text hears "Vector" as "Mecta", "Mekta",
#: "Vecta": different letters, same sounds (lips, k, t). Used only when the word is clearly
#: being used to address him (first word, followed by a comma).
_SOUND_CLASS = {**dict.fromkeys("bfmpvw", "L"), **dict.fromkeys("cgkqx", "K"), **dict.fromkeys("dt", "T"),
                **dict.fromkeys("lr", "R"), **dict.fromkeys("sz", "S"), **dict.fromkeys("jy", "J"),
                **dict.fromkeys("n", "N"), **dict.fromkeys("h", "H")}


def skeleton(word: str) -> str:
    out = ""
    for ch in word.lower():
        c = _SOUND_CLASS.get(ch)
        if c and not out.endswith(c):
            out += c
    return out

_TOKEN = re.compile(r"[a-z']+")
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})


def _normalise(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.translate(_APOSTROPHES))
    return "".join(ch for ch in folded if not unicodedata.combining(ch))


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(_normalise(text).lower())


class WakeMatcher:
    def __init__(self, names: list[str]) -> None:
        self.names = [n.lower().strip() for n in names if n.strip()] or ["vector"]

    def sounds_like(self, token: str) -> bool:
        """Same consonant skeleton as a wake name, allowing a dropped final R ("vecta")."""
        if token in _NEAR_MISSES or token.endswith("'s") or not 4 <= len(token) <= 8:
            return False
        sk = skeleton(token)
        return any(sk in (skeleton(n), skeleton(n).rstrip("R")) for n in self.names)

    def similarity(self, token: str) -> float:
        return max(SequenceMatcher(None, token, n).ratio() for n in self.names)

    def is_name(self, token: str) -> bool:
        if token in self.names:
            return True
        # A possessive is a reference, not an address: "Vector's battery is low".
        if token.endswith("'s") or token in _NEAR_MISSES:
            return False
        if len(token) < 4 or all(abs(len(token) - len(n)) > 2 for n in self.names):
            return False
        return self.similarity(token) >= WAKE_SIMILARITY

    def is_pair(self, a: str, b: str) -> bool:
        if self.is_name(a) or self.is_name(b) or a in _PREFIXES:
            return False
        joined = a + b
        return any(abs(len(joined) - len(n)) <= 1 for n in self.names) and \
            self.similarity(joined) >= WAKE_PAIR_SIMILARITY

    def match(self, text: str) -> str | None:
        """The command with the name cut off, or None if he was not addressed.

        "" is meaningful: "Vector?" alone is a summons with nothing attached."""
        toks = tokens(text)
        index = last = None
        # Spoken straight to him: "Mecta, what do you see?" (a mishearing used as a name, before a comma).
        vocative = re.match(r"^\W*(?:(?:hey|hi|high|ok|okay|hello)\W+)?([A-Za-z']+)\s*[,:]", _normalise(text))
        for i, tok in enumerate(toks[: WAKE_MAX_TOKEN_INDEX + 1]):
            if self.is_name(tok) or (vocative and tok == vocative.group(1).lower() and self.sounds_like(tok)):
                index = last = i
                break
            if i + 1 < len(toks) and self.is_pair(tok, toks[i + 1]):
                index, last = i, i + 1
                break
            if tok not in _PREFIXES:
                break
        if index is None:
            return self._trailing(text)
        name = r"[^a-z']+".join(re.escape(t) for t in toks[index : last + 1])
        normal = _normalise(text)
        m = re.search(rf"\b{name}\b", normal, flags=re.IGNORECASE)
        if m is None:
            return ""
        # Cut from the original text (accents intact) at the offset covering the match.
        ends, total = [], 0
        for ch in text:
            total += len(_normalise(ch))
            ends.append(total)
        cut = next((i + 1 for i, e in enumerate(ends) if e >= m.end()), len(text))
        return text[cut:].lstrip(" ,.!?;:-").strip()

    def _trailing(self, text: str) -> str | None:
        """Called by name at the end: "What was my last question, Vector?". Only after a comma,
        so "I gave it to Vector." stays a mention, not an address."""
        m = re.search(r",\s*([A-Za-z']+)\W*$", _normalise(text))
        if m and self.is_name(m.group(1).lower()):
            return text[: m.start()].strip()
        return None

    def nearest(self, text: str) -> float:
        """Best similarity among the first few tokens. The Lab flags ignored speech that came
        close, which is how a threshold that's too strict shows itself."""
        toks = tokens(text)[: WAKE_MAX_TOKEN_INDEX + 2]
        return max((self.similarity(t) for t in toks if len(t) >= 3), default=0.0)
