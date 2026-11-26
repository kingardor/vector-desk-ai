from src.agent import _guard, _trim, persona_core
from src.brain import parse


def test_parse_valid():
    r = parse('{"emotion":"sassy","say":"Fine.","actions":[{"do":"forward","amount":5},{"do":"fly","amount":1}]}')
    assert r.valid and r.emotion == "sassy" and r.actions == [{"do": "forward", "amount": 5.0, "text": ""}]


def test_parse_unknown_emotion_is_neutral():
    assert parse('{"emotion":"smug","say":"Hi","actions":[]}').emotion == "neutral"


def test_parse_recovers_truncated_and_nested():
    raw = '{"emotion": "neutral", "say": "{ \\"emotion\\": \\"curious\\", \\"say\\": \\"A man with curly hair'
    r = parse(raw)
    assert not r.valid and r.say == "A man with curly hair"


def test_guard():
    assert _guard("Move forward a little", "Move forward a little.") == "repeated the user"
    assert _guard("Who are you?", "I am an AI assistant made by Liquid.") == "broke character"
    assert _guard("What time is it?", "It's 3:14.").startswith("made up a time")
    assert _guard("Hi", "") == "said nothing"
    assert _guard("Hi", "Another human. Wonderful.") is None


def test_trim_cuts_at_sentence():
    long = "One two three four five six seven eight nine ten. " * 5
    assert _trim(long).endswith(".") and len(_trim(long).split()) <= 32


def test_persona_core_drops_body_and_examples():
    core = persona_core(open("prompts/persona.txt").read())
    assert "HOW YOU TALK" in core and "YOUR BODY" not in core and "EXAMPLES" not in core


def test_spoken_numbers():
    from src.agent import spoken_numbers
    assert spoken_numbers("Eighty-two percent. Six thousand nine hundred twelve, three hundred and ninety-one") \
        == {82, 6912, 391}
    assert spoken_numbers("no numbers here") == set()


def test_unaddress():
    from src.agent import unaddress
    assert unaddress("Good morning, Vector. Be brief.") == "Good morning. Be brief."
    assert unaddress("Hey Vector, nice.") == "Hey, nice."
    assert unaddress("I am Vector, the boss.") == "I am Vector, the boss."
