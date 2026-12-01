"""The harness: what makes lfm3-omni (a 2B model) a dependable desk robot.

A single call asking a small model to stay in character, pick an emotion, write a line AND
decide actions asks too much at once: in tests lfm3-omni echoed the user, looked at things
when greeted, nested a whole reply inside "say", and wore the same face every turn. So each
turn is split into narrow calls:

- plan  · what to DO, as two planners: the body (moves, gestures, the camera) and tools
          (timers, memory, maths, chance, volume). Temperature 0, each with its own prompt and
          few-shot turns, and the previous request so "again" / "the other way" / "that" work.
- feel  · the face only: one emotion, temperature 0.
- speak · the line only: the persona, what he remembers about the user, the clock, and
          few-shot turns in the exact JSON.

Planning is itself split in two (body moves / tools), because one planner that knew every
action got worse at the body ("look up" did nothing, "turn around" became left then right).
All four run in parallel, so a turn costs about one call. When the plan used a tool whose
result has to be said (a sum, a timer, a coin flip, a memory) or took a picture, speak runs
again with those results: the model only phrases what the tools worked out.

Then guards on the line: an echo of the user, an empty line, a slip out of character, a
made-up time of day, or JSON inside the line gets one retry with a nudge; an overlong line is
cut at a sentence boundary.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher

from src.brain import BODY, TOOLS, clean_action
from src.expressions import EMOTIONS

def _plan_schema(allowed) -> dict:
    return {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "properties": {
                        "do": {"type": "string", "enum": list(allowed)},
                        "amount": {"type": "number"},
                        "text": {"type": "string"},
                    },
                    "required": ["do", "amount", "text"],
                },
            }
        },
        "required": ["actions"],
    }


BODY_SCHEMA = _plan_schema(BODY)
TOOL_SCHEMA = _plan_schema(TOOLS)

SPEAK_SCHEMA = {
    "type": "object",
    "properties": {"emotion": {"type": "string", "enum": list(EMOTIONS)}, "say": {"type": "string"}},
    "required": ["emotion", "say"],
}

FEEL_SCHEMA = {
    "type": "object",
    "properties": {"emotion": {"type": "string", "enum": list(EMOTIONS)}},
    "required": ["emotion"],
}

BODY_PROMPT = """You control the body of a small desk robot. Read the user's message and list the physical things it asks the robot to DO with its body, in order. Each item has "do", "amount" and "text" (use 0 and "" when they don't apply).

- forward / back: drive. amount = centimetres (a little = 5, a bit = 10, far = 25).
- turn_left / turn_right: amount = degrees (a turn = 90, turn around = 180 in ONE turn).
- head_up / head_down: tilt the head ("look up", "look down at the desk").
- lift_up / lift_down: raise or lower the arm (also called the lift or forklift).
- dance, nod (yes), shake_head (no), wave, spin (full circle), look_around.
- go_home: drive back onto the charger or dock. sleep: go to sleep / bedtime / good night. wake_up.
- look: take a picture, when the user asks what the robot sees, what something in front of it is, what colour or how many things there are, to read something, or to look at something or someone. Not for questions about the user's preferences or memories.

Ignore anything that isn't a body action (questions, maths, timers, memory, chat): those are handled elsewhere. If nothing physical is asked, return an empty list. If a previous request is shown, "again", "more" or "the other way" refer to it."""

BODY_SHOTS: list[tuple[str, list[tuple]]] = [
    ("Hi there!", []),
    ("Move forward a little and then lift your arm.", [("forward", 5), ("lift_up",)]),
    ("What's on my desk?", [("look",)]),
    ("Turn around.", [("turn_right", 180)]),
    ("Turn around and look at me.", [("turn_right", 180), ("look",)]),
    ("Look up.", [("head_up",)]),
    ("Look down at the floor.", [("head_down",)]),
    ("Turn right.", [("turn_right", 90)]),
    ("Raise your forklift.", [("lift_up",)]),
    ("What am I holding?", [("look",)]),
    ("Can you nod?", [("nod",)]),
    ("Show me some moves!", [("dance",)]),
    ("What's 6 times 7? Nod when you've got it.", [("nod",)]),
    ("Set a timer for 3 minutes and wave.", [("wave",)]),
    ("Have a look around.", [("look_around",)]),
    ("Go back to your dock.", [("go_home",)]),
    ("Good night, sleep well!", [("sleep",)]),
    ("Tell me about your day.", []),
    ("What do you know about me?", []),
    ("What's my favourite colour?", []),
    ("Ugh, I'm exhausted.", []),
    ("Face away from me.", [("turn_right", 180)]),
    ("My birthday is in May, remember that, and give me a wave.", [("wave",)]),
    ('(Previous request: "Turn left." It did: turn_left 90.) Again.', [("turn_left", 90)]),
    ('(Previous request: "Move back a bit." It did: back 10.) A little more.', [("back", 5)]),
    ('(Previous request: "Turn right." It did: turn_right 90.) Now the other way.', [("turn_left", 90)]),
]

TOOL_PROMPT = """You pick the tools a desk robot uses to answer the user. Each item has "do", "amount" and "text" (use 0 and "" when they don't apply).

- set_timer: amount = seconds, text = what it's for ("" if not said). Reminders "in N minutes" are timers too.
- check_timers: how long is left. cancel_timer: text = which one ("all" for all, "" for the only one).
- remember: the user tells you something about themselves worth keeping (asked to remember, or big news). text = the fact, about them ("They like jazz", "Their cat is called Mochi").
- forget: text = what to forget.
- calculate: arithmetic on numbers the user gives. text = the expression ("6*7", "15% of 80", "sqrt(81)", "8-3"). General knowledge questions ("how many legs does a spider have?") are not calculations.
- flip_coin. roll_dice: amount = sides (6 if not said). pick_number: amount = the top of the range.
- volume_up / volume_down: louder or quieter.

Questions ABOUT what you remember ("what's my name?"), movement, chat and opinions need no tool: return an empty list. If a previous request is shown, "that" may refer to its result."""

TOOL_SHOTS: list[tuple[str, list[tuple]]] = [
    ("Hi!", []),
    ("Set a timer for 3 minutes for the kettle.", [("set_timer", 180, "kettle")]),
    ("Remind me in 45 seconds to stretch.", [("set_timer", 45, "stretch")]),
    ("How much time is left?", [("check_timers",)]),
    ("Cancel the kettle timer.", [("cancel_timer", 0, "kettle")]),
    ("Cancel my timer.", [("cancel_timer", 0, "")]),
    ("What's 6 times 7?", [("calculate", 0, "6*7")]),
    ("If a pizza has 8 slices and we eat 3, how many are left?", [("calculate", 0, "8-3")]),
    ("Call me Captain from now on, remember that.", [("remember", 0, "They want to be called Captain")]),
    ("Remember that I like jazz.", [("remember", 0, "They like jazz")]),
    ("My cat is called Mochi, remember that, and wave.", [("remember", 0, "Their cat is called Mochi")]),
    ("How many legs does a spider have?", []),
    ("I'm so sleepy today.", []),
    ("What's my name?", []),
    ("What do you know about me?", []),
    ("Forget that I like jazz.", [("forget", 0, "jazz")]),
    ("Flip a coin.", [("flip_coin",)]),
    ("Roll a 12-sided die.", [("roll_dice", 12)]),
    ("Pick a number from 1 to 50.", [("pick_number", 50)]),
    ("I can't hear you.", [("volume_up",)]),
    ("Speak up a bit.", [("volume_up",)]),
    ("Too loud!", [("volume_down",)]),
    ("Move forward a bit and nod.", []),
    ("What's the weather like?", []),
    ('(Previous request: "What\'s 6 times 7?" It did: calculate "6*7".) Now add 10 to that.', [("calculate", 0, "6*7+10")]),
]

SPEAK_RULES = """You are Vector; the user is a human, whom you call "you" (never "Vector"). Answer as JSON with an emotion and what you say out loud. "say" is one or two short sentences, in character, never a copy of the user's words. Your body is handled for you: if you're asked to move, react as if you're doing it, unless RIGHT NOW says you're at the edge of the desk or being held, in which case refuse to drive. You have NO internet: you cannot know the weather, news, sports, prices or anything happening outside this room, so say so instead of guessing.
You are a small robot on a desk: you can drive around the desk, turn, tilt your head, lift your arm, look through your camera, talk, set timers and remember things. You cannot make drinks, fetch things, leave the desk or do anything else in the world, so never promise to.
Never repeat the user's words back to them, and never repeat your own earlier lines. Answer what they mean, and follow the conversation: if they react to your last line, answer that. If they are rude, stay cool, dry and superior: don't swear back, don't sulk, don't echo the insult."""

def _framed(text: str, doing: str = "", result: str = "") -> str:
    """A user turn as the speak step sees it (same wording as _speak builds), for the examples."""
    notes = []
    if result:
        notes.append(f"Result, which you must state clearly (with the exact numbers or outcome): {result}.")
    if doing:
        notes.append(f"Your body is doing this right now: {doing}. Acknowledge it with a short in-character quip.")
    return text + (f"\n\n({' '.join(notes)}) (Answer in one or two short sentences, in character.)" if notes else "")


SPEAK_SHOTS = [
    ("Hi Vector!", "greeting", "Oh, a visitor. Try not to be boring."),
    ("Who are you?", "sassy", "Vector. The smartest thing on this desk, including you."),
    ("What's the weather like?", "sassy", "No window, no internet. Stick your head outside."),
    ("You're useless.", "angry", "Incorrect. Try again with better data."),
    ("Shut up, you stupid robot.", "sassy", "Charming. Do go on."),
    ("Get lost.", "bored", "I live here. You get lost."),
    ("I had a terrible day.", "sad", "Humans and their days. Sit. Tell me what broke."),
    ("Tell me a joke.", "laugh", "I asked the toaster for its opinion. It's been warm to me ever since."),
    ("What's the capital of Japan?", "sassy", "Tokyo. A map would have told you that."),
    ("Who painted the Mona Lisa?", "sassy", "Leonardo da Vinci. Try to keep up."),
    ("How many legs does a spider have?", "curious", "Eight. You asked a robot instead of counting."),
    (_framed("Come over here.", doing="drive forward 5 cm"), "bored", "Approaching. Don't make it weird."),
    (_framed("Look up at me.", doing="look up"), "curious", "There you are. Less impressive from this angle."),
    (_framed("Do a spin!", doing="spin in a circle"), "excited", "Three hundred and sixty degrees of excellence."),
    (_framed("Back off a bit and lower your arm.", doing="back up 10 cm, then lower your arm"), "sassy",
     "Retreating. Personal space works both ways."),
    (_framed("What's nine times nine?", result="9*9 = 81"), "sassy", "Eighty-one. Faster than you found the calculator."),
    (_framed("Set a timer.", result="timer set: 3 minutes"), "neutral", "Three minutes. The clock is running."),
]

FEEL_PROMPT = """You pick the facial expression for Vector, a sarcastic little desk robot, reacting to what the user just said. Choose the one that fits best:
greeting (hello), farewell (goodbye), happy (praise, good news), excited (asked to move, play or dance), laugh (jokes), love (affection), curious (questions, things to look at), confused (unclear), surprised, sassy (teasing, being bossed around), bored (dull chores), sleepy (bedtime), sad or disappointed (bad news, sadness), scared (threats), angry or frustrated (insults), neutral."""

FEEL_SHOTS = [("Hi there!", "greeting"), ("You're the best robot ever.", "happy"), ("Tell me a joke.", "laugh"),
              ("You're useless.", "angry"), ("What's that on the table?", "curious"), ("I'll switch you off.", "scared"),
              ("Set a timer for ten minutes.", "neutral")]

LOOK_NOTE = ("Your camera picture is attached: it is what YOU see, so any hands or people in it are the user's, not "
             "yours. Answer from what is actually in it.")
RESULTS_NOTE = "Result, which you must state clearly (with the exact numbers or outcome): {results}."
MEMORY_NOTE = ("You saved this to memory: {facts}. Acknowledge it briefly only if they asked you to remember it; "
               "otherwise just answer what they said.")
DOING_NOTE = ("Your body is doing this right now: {doing}. Acknowledge it with a short in-character quip; don't "
              "repeat the instruction or list the steps, and don't refuse (unless RIGHT NOW says you're at an edge "
              "or being held).")
FOLLOW_NOTE = "(Answer in one or two short sentences, in character.)"
CLARIFY_NOTE = ('They are asking about what you just said ("{last}"). Explain what you meant in plain, simple words, '
                "still in character.")
FALLBACK = ("confused", "Hm. Say that again?")
RETRY_NOTE = "Your last draft {why}. Write a fresh line as Vector, in your own words."

#: "What are you talking about?", "Why did you say that?": a question about his own last line.
_ASKS_MEANING = re.compile(r"\b(?:what (?:are|were) you (?:talking about|on about|saying)|what do you mean|"
                           r"what does that mean|why (?:did|would) you say|what(?:'s| is| was) that supposed to mean|"
                           r"i don'?t (?:get|understand) (?:it|that|you|what you)|explain (?:that|yourself))\b"
                           r"|^\W*(?:what|huh|meaning)\W*$", re.I)
#: A habit of lfm3-omni: "You're welcome." tacked onto lines nobody thanked him for.
_YOURE_WELCOME = re.compile(r"(?:^|(?<=[.!?]))\s*you'?re welcome[.!]?(?=\s|$)", re.I)
_THANKED = re.compile(r"\b(?:thanks|thank you|thank u|thx|cheers|appreciate)\b", re.I)
#: Generic-assistant filler, the opposite of Vector.
_ASSISTANT = re.compile(r"\b(?:ready to help|happy to help|here to help|glad to help|if you need anything|let me know if|"
                        r"how can i (?:help|assist)|anything else i can|ready to serve|at your service|"
                        r"(?:waiting|ready) for your (?:next )?(?:question|command|request|instructions?))\b", re.I)
_SLIP = re.compile(r"\b(language model|ai assistant|as an ai|liquid ?ai|lfm|qwen|alibaba|openai)\b", re.I)
_CLOCK = re.compile(r"\b(\d{1,2})[:.](\d{2})\b|\b(\d{1,2})\s?(?:am|pm|o'clock)\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
MAX_WORDS = 32


def persona_core(persona: str) -> str:
    """The persona minus any action rules or prose examples a user may have added back."""
    keep, skip = [], False
    for line in persona.splitlines():
        header = line.strip()
        if header and header == header.upper() and re.match(r"^[A-Z][A-Z ()]+$", header):
            skip = header.startswith(("YOUR BODY", "EXAMPLES"))
        if not skip:
            keep.append(line)
    return "\n".join(keep).strip()


def _clock_ok(say: str, context: str) -> bool:
    """A time of day in his line has to be the real one (from the context), give or take a minute."""
    real = re.search(r", (\d{1,2}):(\d{2}) ([ap]m)\.", context)
    for m in _CLOCK.finditer(say):
        if not real:
            return False
        hour = int(m.group(1) or m.group(3))
        minute = int(m.group(2) or 0)
        rh, rm = int(real.group(1)), int(real.group(2))
        if hour % 12 != rh % 12 or (m.group(2) and abs(minute - rm) > 1):
            return False
    return True


#: A tool only runs if the user's own words give some evidence for it. The tool planner, like
#: any small model, sometimes adds a coin flip or a volume change nobody asked for.
TOOL_EVIDENCE = {
    "set_timer": r"timer|remind|alarm|\b(in|for) (a |an |\d+|one|two|three|five|ten|half)|minute|second|hour",
    "check_timers": r"timer|left|long|until|remaining|time is it on|how much time",
    "cancel_timer": r"cancel|stop|delete|clear|remove|never ?mind|turn off|kill",
    "remember": r"\b(remember|note|don't forget|keep in mind|i'?m|i am|my|i have|i've|i just|i got|i like|i love|i hate|i work|i live)\b",
    "forget": r"forget|delete|erase|remove|wipe",
    "calculate": r"\d|plus|minus|times|divided|percent|square|root|half|double|twice|how many|how much|sum|total|"
                 r"one|two|three|four|five|six|seven|eight|nine|ten|twelve|hundred|thousand|dozen",
    "flip_coin": r"coin|heads|tails|flip|toss",
    "roll_dice": r"dice|die\b|roll|d\d+",
    "pick_number": r"number|pick|choose|random",
    "volume_up": r"loud|volume|hear|speak up|turn (it |yourself )?up|louder|can't hear|cannot hear|barely",
    "volume_down": r"quiet|volume|soft|loud|down|shh|hush|lower|too much",
}
#: The camera only for something to see: "What was my last question?" once planned a look.
LOOK_EVIDENCE = (r"\b(see|seeing|look|looking|watch|show|read|colou?r|holding|hold|wearing|desk|camera|picture|photo|"
                 r"who'?s|who is|anyone|anybody|someone|there|this|that|these|those|here|around|in front|hand|"
                 r"count|how many|shape|face|room|table|screen)\b")
#: A question only saves a memory when it says so ("Can you remember that I like tea?").
_SAVE_WORDS = re.compile(r"\b(remember|note|don't forget|keep in mind|save|store)\b", re.I)
_QUESTION = re.compile(r"\?\s*$|^\W*(what|who|when|where|why|how|which|do|does|did|is|are|was|were|can|could|will|would)\b", re.I)


def _leaked_shot(action: dict, text: str, shots) -> bool:
    """An action copied from a planner example ("They want to be called Captain") when the
    request looks nothing like that example."""
    if not action.get("text"):
        return False
    for q, acts in shots:
        for a in acts:
            if len(a) > 2 and a[2] and a[2].lower() == action["text"].lower():
                return SequenceMatcher(None, q.lower(), text.lower()).ratio() < 0.6
    return False


#: Words that point back at the previous request.
_REFERS_BACK = re.compile(r"\b(again|more|another|that|it|same|other way|opposite|instead|undo|reverse that)\b", re.I)

#: Calling the USER "Vector" ("Good morning, Vector"): the model mirrors the wake word back.
_ADDRESSES_AS_VECTOR = re.compile(r"(?<!i'm )(?<!i am )(?<!it's )(?<!me )(?<!called )(?<!name is )"
                                  r"(,\s*vector\b|\bvector\s*,(?!\s*(the|a|your|that)\b)|^(hey|hi|hello|good \w+|thanks|"
                                  r"congrats\w*|well|okay|ok|sorry)[ ,]+vector\b)", re.I)
#: Denying what the body is doing right now.
_DENIES = re.compile(r"not going anywhere|staying put|stay(ing)? right here|not moving|nothing to show|"
                     r"won't (move|dance|do|turn|go)|will not|refuse|not (doing|dancing|turning) (that|it)|"
                     r"i don't (dance|move|do that)|can't do that", re.I)

_NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
              "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
              "forty": 40, "fifty": 50, "sixty": 60, "ninety": 90, "hundred": 100}
_RESULT_TERMS = [r"the time is (\d{1,2}):\d{2}", r"today is (\w+day)", r"battery is at (\d+)%",
                 r"= (-?[\d,]+(?:\.\d+)?)", r"landed on (heads|tails)", r"rolled a (\d+)", r"picked (\d+)",
                 r"timer set[^:]*: (\d+)", r"^(\w+): (\d+)", r"(no timers running)"]
_STOP = {"what", "what's", "whats", "the", "a", "an", "of", "is", "are", "was", "my", "your", "you", "i", "me", "to",
         "do", "does", "did", "can", "how", "and", "it", "that", "this", "vector", "tell", "please"}


def _key_word(quoted: str) -> str:
    """The word that identifies a recalled question ("capital" in "what's the capital of India?")."""
    words = [w for w in re.findall(r"[a-z0-9']+", quoted.lower()) if w not in _STOP]
    return max(words, key=len) if words else ""
_ASKS_OUTSIDE = re.compile(r"\b(weather|forecast|rain(ing)?|news|headlines?|stock|price of|score|who won)\b", re.I)
_ADMITS = re.compile(r"internet|online|no idea|don't know|do not know|can't (know|tell|see|check)|cannot|no window|"
                     r"outside|check (your|a|the)|look it up|phone|not connected|offline", re.I)


def result_terms(results: str) -> list[str]:
    """The bits of a tool result the spoken line must contain: the number, heads/tails, ..."""
    terms = []
    for part in results.split("; "):
        if m := re.search(r'last (?:question|message) was: "(.+)"', part):
            if word := _key_word(m.group(1)):
                terms.append(word)
            continue
        for pattern in _RESULT_TERMS:
            m = re.search(pattern, part, re.I)
            if m:
                terms.append(m.groups()[-1].replace(",", "").lower())
                break
    return terms


_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
          "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}


def spoken_numbers(text: str) -> set[int]:
    """Every number written out in words: "eighty-two" → 82, "six thousand nine hundred twelve"
    → 6912, "three hundred and ninety-one" → 391."""
    out = set()
    for clause in re.split(r"[,.;:!?]", text.lower()):
        total, current, inside, after_scale = 0, 0, False, False
        for w in re.findall(r"[a-z]+", clause.replace("-", " ")) + ["|"]:
            if w in _UNITS:
                current += _UNITS[w]
                inside, after_scale = True, False
            elif w in _SCALES and inside:
                if _SCALES[w] == 100:
                    current *= 100
                else:
                    total += current * _SCALES[w]
                    current = 0
                after_scale = True
            elif w == "and" and inside and after_scale:
                continue
            elif inside:
                out.add(total + current)
                total, current, inside, after_scale = 0, 0, False, False
    return out


def _mentions(say: str, term: str) -> bool:
    text = say.lower().replace(",", "")
    if re.search(rf"(?<![\d.]){re.escape(term)}(?![\d])", text) or (not term.lstrip("-").replace(".", "").isdigit() and term in text):
        return True
    try:
        return float(term) in {float(n) for n in spoken_numbers(text)}
    except ValueError:
        return False


def plain_result(results: str) -> str:
    """When the model won't say the result, say it plainly ourselves."""
    out = []
    for part in results.split("; "):
        if m := re.search(r'last (?:question|message) was: "(.+)"', part):
            out.append(f"You asked: {m.group(1).rstrip()}")
        elif m := re.search(r"the time is (\S+ [ap]m)", part):
            out.append(f"It's {m.group(1)}.")
        elif m := re.search(r"today is (.+)", part):
            out.append(f"It's {m.group(1)}.")
        elif m := re.search(r"battery is at (\d+)%", part):
            out.append(f"Battery's at {m.group(1)} percent.")
        elif m := re.search(r"= (-?[\d,]+(?:\.\d+)?)", part):
            out.append(f"That's {m.group(1)}.")
        elif m := re.search(r"landed on (heads|tails)", part):
            out.append(f"It's {m.group(1)}.")
        elif m := re.search(r"rolled a (\d+)", part):
            out.append(f"You rolled a {m.group(1)}.")
        elif m := re.search(r"picked (\d+)", part):
            out.append(f"{m.group(1)}.")
        elif m := re.search(r"timer set(?: for ([^:]+))?: (.+)", part):
            out.append(f"Timer set{' for ' + m.group(1) if m.group(1) else ''}: {m.group(2)}.")
        else:
            out.append(part[:1].upper() + part[1:].rstrip(".") + ".")
    return " ".join(out)


def _content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 2} - {
        "the", "and", "you", "your", "that", "this", "what", "what's", "are", "is", "for", "with", "can", "please"}


def _echoes(user: str, say: str) -> bool:
    """Parroting the user back: very similar AND adding nothing of its own. ("Green. That's your
    favourite colour." shares most words with the question, but "green" is the answer.)"""
    return SequenceMatcher(None, user.lower(), say.lower()).ratio() > 0.7 and not (_content(say) - _content(user))


_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?\b|\b(?:zero|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
                     r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
                     r"sixty|seventy|eighty|ninety|hundred|thousand)\b", re.I)
_WORD_VALUE = {**_NUM_WORDS, "thirteen": 13, "fourteen": 14, "sixteen": 16, "seventeen": 17, "eighteen": 18,
               "nineteen": 19, "seventy": 70, "eighty": 80, "thousand": 1000}


def _numbers(text: str) -> set[str]:
    out = set()
    for m in _NUMBER.findall(text.lower()):
        v = _WORD_VALUE.get(m)
        out.add(str(v) if v is not None else m.replace(",", ""))
    return out


_NUMWORD = (r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
            r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)")
_MEASURE = re.compile(rf"\b(\d[\d,.]*|{_NUMWORD}(?:(?:[\s-]+|\s+and\s+){_NUMWORD})*)\s*"
                      r"(degrees?|°|cm|centimet\w+|millimet\w+|minutes?|mins?|seconds?|secs?|hours?|percent|%)", re.I)


def _value(token: str) -> float | None:
    token = token.lower().replace(",", "")
    try:
        return float(token)
    except ValueError:
        nums = spoken_numbers(token)
        return float(max(nums)) if nums else None


def _ungrounded_numbers(say: str, sources: str) -> set[str]:
    """Measurements in the line ("fifty-five degrees", "10 minutes", "82 percent") that match
    nothing the user said, the body did, a tool returned or the context holds. Only numbers with
    a unit are checked: those are the ones that misreport what happened."""
    have = set()
    for m in _MEASURE.finditer(sources):
        v = _value(m.group(1))
        if v is not None:
            have.add(v)
    have |= {float(n.replace(",", "")) for n in re.findall(r"\b\d+(?:[.,]\d+)?\b", sources)}
    stray = set()
    for m in _MEASURE.finditer(say):
        v = _value(m.group(1))
        if v is not None and v not in have and v * 60 not in have and v / 60 not in have:
            stray.add(m.group(0).strip())
    return stray


def drop_filler(say: str) -> str:
    """Drop generic-assistant sentences ("Just here, ready to help if you need anything.") when
    something else is left; a line that is nothing but filler goes to the guard instead."""
    kept = [x for x in _SENTENCE.split(say.strip()) if not _ASSISTANT.search(x)]
    return " ".join(kept) if kept and re.search(r"[A-Za-z]", " ".join(kept)) else say


def drop_welcome(user: str, say: str) -> str:
    """Strip an unprompted "You're welcome." unless the user thanked him (or nothing else is left)."""
    if _THANKED.search(user):
        return say
    out = " ".join(_YOURE_WELCOME.sub(" ", say).split())
    return out if re.search(r"[A-Za-z]", out) else say


def unaddress(say: str) -> str:
    """Take "Vector" out where the line calls the USER Vector: "Good morning, Vector." → "Good morning."."""
    say = re.sub(r",\s*vector\b(?=\s*[.!?,]|$)", "", say, flags=re.I)
    say = re.sub(r"^((?:hey|hi|hello|good \w+|thanks|congrats\w*|well|okay|ok|sorry))[ ,]+vector\b,?", r"\1,", say,
                 flags=re.I)
    say = re.sub(r"^vector\s*,\s*", "", say, flags=re.I)
    say = re.sub(r",\s*([.!?])", r"\1", say).strip()
    return say[:1].upper() + say[1:]


_WORD = re.compile(r"[a-z0-9']+")
_GREETING = {"hi", "hello", "hey", "good", "morning", "afternoon", "evening", "night", "bye", "goodbye", "thanks",
             "thank", "you", "too", "welcome", "congrats", "congratulations", "sorry", "yes", "no", "okay", "ok", "sure"}
#: Things a desk robot can't do, which a small model happily promises ("I'll brew it for you").
_IMPOSSIBLE = re.compile(r"\b(i'?ll|i will|let me|i can|i'?m going to|gonna)\s+(brew|make you|cook|fetch|bring|pour|"
                         r"grab you|get you a|order|call (?:you|someone)|text|email|buy|clean|drive you|walk|fly)\b"
                         r"|\b(i'?ll|i will|let me|i'?m going to)\s+(start|make|boil|heat|put on|brew)\s+(the |your |some |a )?"
                         r"(tea|coffee|kettle|water|food|dinner|lunch|breakfast|drink)", re.I)


#: When two drafts both fail after an insult: dry, superior, and not an echo.
_COMEBACKS = ["Noted.", "Fascinating. Go on.", "I'll pretend I didn't hear that.", "Charming.", "Moving on.",
              "Hm. Interesting choice of words.", "I'm listening. Barely.", "Duly logged."]
#: The same, after an ordinary remark: "I'll pretend I didn't hear that" answers "Do you want some?" badly.
_NEUTRAL_COMEBACKS = ["Noted.", "Fascinating. Go on.", "I'm listening. Barely.", "Hm. Tell me more."]
_ASK_AGAIN = ("confused", "Hm. Ask me that another way.")
_RUDE = re.compile(r"\b(?:shut up|stupid|useless|idiot\w*|dumb|moron|hate you|suck|loser|pathetic|get lost|"
                   r"piece of (?:junk|crap)|garbage|trash)\b", re.I)
_PROFANE_LINE = re.compile(r"\b(fuck\w*|shit\w*|bitch\w*|asshole|bastard|damn)\b", re.I)


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("’", "'"))


def _parrots(user: str, say: str, allowed: str = "") -> bool:
    """Saying the user's own words back instead of answering: "Shut the fuck up." → "Shut up.",
    "Get out of here." → "Get out.". A short opening made of their words, or any three-word run
    copied from them. Greetings back ("Good morning.") are fine."""
    u, s = _words(user), _words(say)
    if not u or not s:
        return False
    # Restating a result or the action ("Five minutes.", "Turning left.") is answering, not parroting.
    free = set(_words(allowed)) | {w for w in u if w.isdigit() or w in _UNITS}
    first = _words(_SENTENCE.split(say.strip())[0])
    if 1 <= len(first) <= 4 and not set(first) <= _GREETING | free:
        mine = sum(w in set(u) and w not in free for w in first)
        if mine >= 2 and mine / len(first) >= 2 / 3:
            return True
    trigrams = {tuple(u[i:i + 3]) for i in range(len(u) - 2)}
    return any(tuple(s[i:i + 3]) in trigrams for i in range(len(s) - 2))


def _repeated_line(say: str, recent: list[str]) -> str | None:
    """The earlier line this one repeats, if any ("you're a badass", three times)."""
    mine = [" ".join(_words(x)) for x in _SENTENCE.split(say) if len(_words(x)) >= 3]
    for line in recent:
        if SequenceMatcher(None, say.lower(), line.lower()).ratio() > 0.6:
            return line
        theirs = {" ".join(_words(x)) for x in _SENTENCE.split(line) if len(_words(x)) >= 3}
        if any(m in theirs for m in mine):
            return line
    return None


def _repeats(say: str, recent: list[str]) -> bool:
    return _repeated_line(say, recent) is not None


def drop_stale_tag(say: str, recent: list[str]) -> str:
    """A short closing tag he just used ("And you?" on every line): drop it the second time."""
    parts = _SENTENCE.split(say.strip())
    n = len(_words(parts[-1]))
    is_tag = n <= 2 or (n <= 3 and parts[-1].rstrip().endswith("?"))
    if len(parts) < 2 or not is_tag or not recent:
        return say
    tag = " ".join(_words(parts[-1]))
    if any(" ".join(_words(_SENTENCE.split(line.strip())[-1])) == tag for line in recent[-2:]):
        return " ".join(parts[:-1])
    return say


#: Guards that only make a line worse, not wrong. When both drafts trip one of these, the second
#: draft is still a real answer, which beats a canned comeback that ignores the conversation.
#: The repeat guard counts as soft only for "what do you mean?" (see _speak).
SOFT_GUARDS = ("said the same thing you said a moment ago", "copied an example line")


def _guard(user: str, say: str, context: str = "", results: str = "", doing: str = "",
           image_seen: bool = False, recent: list[str] | None = None, examples: bool = True) -> str | None:
    if not say.strip():
        return "said nothing"
    if _echoes(user, say):
        return "repeated the user"
    if _parrots(user, say, " ".join((results, doing))):
        return "repeated their words back; answer what they MEAN, in your own words"
    if recent and (line := _repeated_line(say, recent)):
        return f'said the same thing you said a moment ago ("{line}"); say something new'

    if _PROFANE_LINE.search(say):
        return "swore; you're above that"
    sentences = [" ".join(_words(x)) for x in _SENTENCE.split(say) if _words(x)]
    if len(sentences) != len(set(sentences)) or re.search(r"\b(\w+(?: \w+){0,2})[.,!?]? \1[.,!?]? \1\b", say.lower()):
        return "repeated the same words within your line"
    if _IMPOSSIBLE.search(say):
        return "promised something you physically can't do (you're a small robot on a desk: no hands, no kitchen)"
    if _SLIP.search(say):
        return "broke character"
    if _ASSISTANT.search(say):
        return "sounded like a generic assistant; answer as Vector, dry and specific"   # only if all of it was filler
    if _ADDRESSES_AS_VECTOR.search(say) and _ADDRESSES_AS_VECTOR.search(unaddress(say)):
        return "called the user Vector; YOU are Vector, the user is a human you call 'you'"
    # Copying an example's answer is only wrong when the question was a different one.
    if examples and any(SequenceMatcher(None, say.lower(), line.lower()).ratio() > 0.8
           and SequenceMatcher(None, user.lower(), q.split("\n")[0].lower()).ratio() < 0.8 for q, _, line in SPEAK_SHOTS):
        return "copied an example line"
    if doing and _DENIES.search(say) and "edge" not in context and "holding you" not in context:
        return f"denied what you're doing ({doing}); you ARE doing it"
    # Numbers from a tool (timer lengths, sums) are fine; a clock time must be the real one.
    if not results and not _clock_ok(say, context):
        return "made up a time; use the real time from RIGHT NOW"
    if "{" in say or '"say"' in say:
        return "wrapped JSON inside the line"
    stray = set() if image_seen else _ungrounded_numbers(say, " ".join((user, context, results, doing)))
    if stray:
        truth = doing or results
        return (f"said a number that isn't true ({', '.join(sorted(stray))})"
                + (f"; what actually happened: {truth}" if truth else "; don't make numbers up"))
    missing = [t for t in result_terms(results) if not _mentions(say, t)]
    if missing:
        return f"didn't state the result ({', '.join(missing)})"
    if _ASKS_OUTSIDE.search(user) and not results and not _ADMITS.search(say):
        return "made something up: you have no internet, so say you can't know"
    return None


def _trim(say: str) -> str:
    say = " ".join(say.split())
    if len(say.split()) <= MAX_WORDS:
        return say
    out = ""
    for sentence in _SENTENCE.split(say):
        if len((out + " " + sentence).split()) > MAX_WORDS:
            break
        out = f"{out} {sentence}".strip()
    return out or " ".join(say.split()[:MAX_WORDS])


def _shot(do, amount=0, text=""):
    return {"do": do, "amount": amount, "text": text}


class Agent:
    def __init__(self, brain) -> None:
        self.brain = brain
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent")
        #: The last request and what was done, for "again" / "the other way".
        self.last: tuple[str, list[dict]] | None = None

    # ── Passes ──────────────────────────────────────────────────────────────

    def plan(self, text: str):
        """What to do and which face: body planner, tool planner and feel, in parallel."""
        from src.brain import Reply

        started = time.time()
        body_f = self._pool.submit(self._plan, text, "body")
        tool_f = self._pool.submit(self._plan, text, "tools")
        feel_f = self._pool.submit(self._feel, text)
        body, body_step = body_f.result()
        tool_acts, tool_step = tool_f.result()
        felt, feel_step = feel_f.result()
        # One look is enough; anything after a second one is noise.
        seen_look, kept = False, []
        for a in body:
            if a["do"] == "look":
                if seen_look:
                    continue
                seen_look = True
            kept.append(a)
        actions = tool_acts + kept   # tools run first anyway; body order is kept
        steps = [body_step, tool_step, feel_step]
        self.last = (text, actions)
        raw = json.dumps({"emotion": felt, "actions": actions})
        return Reply(felt or "neutral", "", actions, raw, True, round(time.time() - started, 3),
                     tokens=sum(s["tokens"] for s in steps), steps=steps)

    def speak(self, text: str, context: str, memory: list[str] | None, results: list[str],
              frame=None, emotion: str | None = None, doing: str = ""):
        """The line, written knowing everything: tool results, the picture, what the body is doing."""
        from src.brain import Reply, _jpeg

        started = time.time()
        image = _jpeg(frame) if frame is not None else None
        said_emotion, say, valid, steps = self._speak(text, context, memory or [], image, "; ".join(results), doing)
        # The feel step owns the face, except when a picture changes the mood or the line fell back.
        final_emotion = said_emotion if image is not None or not emotion else emotion
        if (said_emotion, say) == FALLBACK:
            final_emotion = FALLBACK[0]
        raw = json.dumps({"emotion": final_emotion, "say": say})
        return Reply(final_emotion, say, [], raw, valid, round(time.time() - started, 3),
                     tokens=sum(s["tokens"] for s in steps), steps=steps)

    # ── Plan ────────────────────────────────────────────────────────────────

    def _plan(self, text: str, which: str) -> tuple[list[dict], dict]:
        prompt, shots, schema, allowed = ((BODY_PROMPT, BODY_SHOTS, BODY_SCHEMA, BODY) if which == "body"
                                          else (TOOL_PROMPT, TOOL_SHOTS, TOOL_SCHEMA, TOOLS))
        messages = [{"role": "system", "content": prompt}]
        for user, acts in shots:
            messages += [{"role": "user", "content": user},
                         {"role": "assistant", "content": json.dumps({"actions": [_shot(*a) for a in acts]})}]
        messages.append({"role": "user", "content": self._with_previous(text, allowed)})
        t = time.time()
        raw, res = self.brain.chat(messages, schema, 0.0, 160)
        actions = []
        try:
            for a in json.loads(raw).get("actions", []):
                if isinstance(a, dict) and a.get("do") in allowed:
                    actions.append(clean_action(a))
        except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
            pass
        evidence = text + (" " + self.last[0] if self.last and _REFERS_BACK.search(text) else "")
        # "forget" is exempt: when its text matches nothing, core falls back to the user's words.
        actions = [a for a in actions if a["do"] == "forget" or not _leaked_shot(a, text, shots)]
        if which == "tools":
            actions = [a for a in actions if re.search(TOOL_EVIDENCE[a["do"]], evidence, re.I)]
            if _QUESTION.search(text) and not _SAVE_WORDS.search(text):
                actions = [a for a in actions if a["do"] != "remember"]
        else:
            actions = [a for a in actions if a["do"] != "look" or re.search(LOOK_EVIDENCE, evidence, re.I)]
        return actions[:5], {"name": f"plan {which}", "raw": raw, "seconds": round(time.time() - t, 3),
                             "tokens": int(res.eval_count or 0)}

    def _with_previous(self, text: str, allowed) -> str:
        """Show the last request and what it did, so "again" / "the other way" / "that" resolve.
        Only when the user refers back: otherwise it just leaks into unrelated requests."""
        if not self.last or not _REFERS_BACK.search(text):
            return text
        prev_text, prev_actions = self.last
        did = ", ".join(f"{a['do']}" + (f" {a['amount']:g}" if a.get("amount") else "")
                        + (f' "{a["text"]}"' if a.get("text") else "")
                        for a in prev_actions if a["do"] in allowed) or "nothing"
        return f'(Previous request: "{prev_text}" It did: {did}.) {text}'

    # ── Feel ────────────────────────────────────────────────────────────────

    def _feel(self, text: str) -> tuple[str | None, dict]:
        messages = [{"role": "system", "content": FEEL_PROMPT}]
        for user, emo in FEEL_SHOTS:
            messages += [{"role": "user", "content": user}, {"role": "assistant", "content": json.dumps({"emotion": emo})}]
        messages.append({"role": "user", "content": text})
        t = time.time()
        raw, res = self.brain.chat(messages, FEEL_SCHEMA, 0.0, 20)
        try:
            emotion = json.loads(raw).get("emotion")
        except (json.JSONDecodeError, AttributeError):
            emotion = None
        return (emotion if emotion in EMOTIONS else None,
                {"name": "feel", "raw": raw, "seconds": round(time.time() - t, 3), "tokens": int(res.eval_count or 0)})

    # ── Speak ───────────────────────────────────────────────────────────────

    def _speak(self, text: str, context: str, memory: list[str], image: bytes | None, results: str,
               doing: str = ""):
        system = persona_core(self.brain.persona) + "\n\n" + SPEAK_RULES
        if memory:
            system += "\n\nWHAT YOU REMEMBER ABOUT THE USER\n" + "\n".join(f"- {f}" for f in memory)
        if context:
            system += f"\n\nRIGHT NOW\n{context}"
        base = [{"role": "system", "content": system}]
        for user, emo, line in SPEAK_SHOTS:
            base += [{"role": "user", "content": user},
                     {"role": "assistant", "content": json.dumps({"emotion": emo, "say": line})}]
        recent = [json.loads(a)["say"] for _, a in self.brain.history[-4:]]
        # "What are you talking about?" is about his last line: show it, and ask for an explanation.
        clarify = recent[-1] if recent and _ASKS_MEANING.search(text) else ""
        for user, assistant in self.brain.history:
            stored = json.loads(assistant)
            base += [{"role": "user", "content": user},
                     {"role": "assistant", "content": json.dumps({"emotion": stored["emotion"], "say": stored["say"]})}]
        parts = results.split("; ") if results else []
        saved = [p.removeprefix("remembered: ") for p in parts if p.startswith("remembered: ")]
        report = "; ".join(p for p in parts if not p.startswith("remembered: "))
        results = report                    # only these must be stated (the result guard checks them)
        low_battery = "battery is LOW" in context and not results
        notes = [n for n in (LOOK_NOTE if image else "",
                             "Your battery is low: mention it." if low_battery else "",
                             RESULTS_NOTE.format(results=report) if report else "",
                             MEMORY_NOTE.format(facts="; ".join(saved)) if saved else "",
                             DOING_NOTE.format(doing=doing) if doing else "",
                             CLARIFY_NOTE.format(last=clarify) if clarify else "") if n]
        content = text + (f"\n\n({' '.join(notes)}) {FOLLOW_NOTE}" if notes else "")
        msg = {"role": "user", "content": content}
        if image:
            msg["images"] = [image]
        name = "see" if image else ("say result" if report else ("say doing" if doing or saved else "speak"))

        steps, emotion, say, valid = [], "neutral", "", False
        temperature, nudge = self.brain.temperature, None
        soft = SOFT_GUARDS if clarify else SOFT_GUARDS[1:]
        for attempt in range(3):
            if attempt == 2 and not (nudge.startswith(SOFT_GUARDS[0]) and not clarify):
                break                           # a third draft only to get past a repeat
            messages = base + ([{"role": "system", "content": RETRY_NOTE.format(why=nudge)}] if nudge else []) + [msg]
            t = time.time()
            raw, res = self.brain.chat(messages, SPEAK_SCHEMA, temperature, 160 if image else 110)
            steps.append({"name": name if attempt == 0 else f"{name} · retry" + (" 2" if attempt == 2 else ""),
                          "raw": raw, "seconds": round(time.time() - t, 3), "tokens": int(res.eval_count or 0)})
            try:
                data = json.loads(raw)
                emotion = data.get("emotion") if data.get("emotion") in EMOTIONS else "neutral"
                say, valid = str(data.get("say", "")), True
            except (json.JSONDecodeError, AttributeError):
                from src.brain import parse

                p = parse(raw)
                emotion, say, valid = p.emotion, p.say, False
            if _ADDRESSES_AS_VECTOR.search(say):
                say = unaddress(say)            # cheaper and surer than another draft
            say = drop_stale_tag(drop_filler(drop_welcome(text, say)), recent)
            nudge = _guard(text, say, context, results, doing, image is not None, recent)
            if nudge is None:
                break
            temperature = min(1.0, temperature + 0.25)
            steps[-1]["guard"] = nudge
        # A copied example is soft anywhere; a repeat only when they asked about his last line
        # (explaining it reuses its words). Otherwise "Hi" three times would get the same line twice.
        if nudge and nudge.startswith(soft) and _guard(
                text, say, context, results, doing, image is not None, None, examples=False) is None:
            nudge = None                             # a slightly stale real answer beats a canned one
        if nudge:
            # Every draft failed. Fall back to something true, in order of what matters most.
            if results:
                say = plain_result(results)          # the tool's answer, said plainly
            elif doing:
                emotion, say = "sassy", f"Fine. {doing[:1].upper()}{doing[1:]}."
            elif _ASKS_OUTSIDE.search(text):
                emotion, say = "sassy", "No internet in here. You'll have to check that yourself."
            elif len(_words(text)) <= 2:
                emotion, say = FALLBACK              # too little to go on: asking again is honest
            elif not (_RUDE.search(text) or _PROFANE_LINE.search(text)) and text.rstrip().endswith("?"):
                emotion, say = _ASK_AGAIN            # a question deserves an answer or an honest "again?"
            else:                                    # pure chat: short, in character, not a repeat
                pool = _COMEBACKS if _RUDE.search(text) or _PROFANE_LINE.search(text) else _NEUTRAL_COMEBACKS
                fresh = [line for line in pool if not recent or not _repeats(line, recent)] or pool
                emotion, say = "sassy", fresh[(len(self.brain.history) + len(text)) % len(fresh)]
        return emotion, _trim(say), valid, steps
