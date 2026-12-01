"""Everything the Lab can change, saved to `settings.json` (gitignored) so it survives restarts."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from src.audio.voice import ENGINES, OMNI_VOICES

log = logging.getLogger("settings")

ROOT = Path(__file__).resolve().parents[1]
# settings.json and memory.json live here: the repo root by default, a volume in Docker.
DATA_DIR = Path(os.environ.get("VECTOR_DATA_DIR") or ROOT)
PATH = DATA_DIR / "settings.json"
PERSONA_PATH = ROOT / "prompts" / "persona.txt"


@dataclass
class Settings:
    voice: str = "omni"                   # omni (lfm3-omni) | vector (robot's own) | off
    omni_voice: str = OMNI_VOICES[0]
    volume: float = 0.75                  # 0..1
    wake_words: list[str] = field(default_factory=lambda: ["vector"])
    vad_threshold: float = 0.5            # Silero speech probability
    end_pause_s: float = 0.6              # silence that ends an utterance
    follow_up_s: float = 8.0              # after "Yes?" or an answer: how long you can go on without his name
    persona: str | None = None            # None = prompts/persona.txt

    def persona_text(self) -> str:
        return self.persona if self.persona is not None else PERSONA_PATH.read_text()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["persona"] = self.persona_text()
        d["persona_edited"] = self.persona is not None
        return d

    def update(self, patch: dict) -> list[str]:
        """Apply a validated patch; returns the names that changed."""
        changed = []
        for f in fields(self):
            if f.name not in patch:
                continue
            value = patch[f.name]
            if f.name == "voice" and value not in ENGINES:
                continue
            if f.name == "omni_voice" and value not in OMNI_VOICES:
                continue
            if f.name == "wake_words":
                value = [w.strip().lower() for w in value if isinstance(w, str) and w.strip()][:8] or ["vector"]
            if f.name == "volume":
                value = round(min(1.0, max(0.0, float(value))), 2)
            if f.name == "vad_threshold":
                value = min(0.9, max(0.1, float(value)))
            if f.name == "end_pause_s":
                value = min(2.0, max(0.2, float(value)))
            if f.name == "follow_up_s":
                value = min(30.0, max(0.0, float(value)))
            if f.name == "persona" and value is not None:
                value = str(value)[:6000]
                if value.strip() == PERSONA_PATH.read_text().strip():
                    value = None
            if getattr(self, f.name) != value:
                setattr(self, f.name, value)
                changed.append(f.name)
        if changed:
            self.save()
        return changed

    def save(self) -> None:
        PATH.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls) -> "Settings":
        if not PATH.exists():
            return cls()
        try:
            data = json.loads(PATH.read_text())
            known = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in data.items() if k in known})
        except (json.JSONDecodeError, TypeError) as e:
            log.warning("settings.json unreadable, using defaults: %s", e)
            return cls()
