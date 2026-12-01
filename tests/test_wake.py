import pytest

from src.audio.wake import WakeMatcher

m = WakeMatcher(["vector"])


@pytest.mark.parametrize("text,command", [
    ("Vector, lift your arm.", "lift your arm."),
    ("Hey Victor what do you see", "what do you see"),
    ("Hey, vector?", ""),
    ("OK vector dance", "dance"),
    ("vec tor move forward", "move forward"),
])
def test_addressed(text, command):
    assert m.match(text) == command


@pytest.mark.parametrize("text", [
    "I told Vector about it",          # mentioned in passing
    "Vector's battery is low",          # possessive: about him, not to him
    "Better get going",
    "The sector is closed",
    "Doctor, help",
    "We need to vectorize this",       # the old substring test woke on this
    "",
])
def test_not_addressed(text):
    assert m.match(text) is None


def test_custom_names():
    assert WakeMatcher(["vector", "buddy"]).match("Buddy, turn left") == "turn left"


# ── Sound-alike names, only when used to address him ────────────────────────

@pytest.mark.parametrize("text,command", [
    ("Mecta, what do you see?", "what do you see?"),
    ("Mekta, set a timer.", "set a timer."),
    ("Vecta, what do you see?", "what do you see?"),
    ("High Vector, how are you?", "how are you?"),
])
def test_misheard_name_used_as_address(text, command):
    assert m.match(text) == command


@pytest.mark.parametrize("text", [
    "Victoria, call me.", "Hector, come here.", "Doctor, help", "Nectar, sweet",
    "Mecca is a city.",                 # sounds alike but isn't addressed
    "The mecta thing broke.",
])
def test_sound_alikes_that_are_not_him(text):
    assert m.match(text) is None


def test_called_by_name_at_the_end():
    m = WakeMatcher(["vector"])
    assert m.match("What was my last question, Vector?") == "What was my last question"
    assert m.match("Thanks for the help, Victor.") == "Thanks for the help"
    assert m.match("I gave it to Vector.") is None                # a mention, not an address
    assert m.match("We talked about it, sector.") is None
