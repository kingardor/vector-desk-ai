# Vector Desk AI

<p align="center"><img src="docs/vector.jpg" alt="Anki Vector sitting in the palm of a hand" width="640"></p>

**A local brain for Anki's Vector robot, running on a Mac, with one model.**
[Liquid's lfm3-omni](https://ollama.com/library/lfm3-omni), a 2B model through Ollama, is his
ears, his brain and his voice. He hears his name, answers in character, drives, turns, nods and
dances, looks through his camera when he needs to, sets timers that ring out loud, remembers
things about you between sessions, does your arithmetic, knows the time, and goes to sleep when
told. No cloud.

No robot on hand? `--sim` runs everything against a simulated Vector: same model, a body on a
virtual desk (with edges you can drive off), and your webcam as his eyes.

| Talk | Lab |
|---|---|
| ![Talk view: Vector's face, his answer, a running timer, what his camera saw, and the simulated desk](docs/talk.png) | ![Lab: turn list, latency waterfall, every model call's output, the picture the model saw, memory and settings](docs/lab.png) |

## What you can ask him

| | Examples |
|---|---|
| Talk | "How are you?", "Tell me a joke", "I had a rough day", "Who are you?", "What's the capital of France?" |
| Move | "Scoot forward a little", "Turn around", "Rotate 45 degrees right", "Look up at me", "Raise your forklift" |
| Gestures | "Dance", "Nod if you can hear me", "Shake your head", "Wave", "Do a spin", "Look around", "Go back to your charger" |
| Several at once | "Turn around, drive forward a bit and raise your arm" |
| Follow-ups | "Turn left" → "Again" / "Now the other way"; "What's 12 times 12?" → "Divide that by 4" |
| Timers | "Remind me in 30 seconds to check the oven", "How long is left?", "Cancel the egg timer" (he says it out loud when one rings) |
| Memory | "My name is Priya, remember that", "What do you know about me?", "Forget my name" |
| Maths and chance | "What's 15% of 80?", "Flip a coin", "Roll a 20-sided die", "Pick a number from 1 to 100" |
| Eyes | "What colour is this?", "Can you read this sign?", "How many circles do you see?", "Turn around and tell me what's behind you" |
| Him | "How's your battery?", "What time is it?", "Speak up", "Go to sleep", "Wake up", and "Vector, stop!" mid-move |

<p align="center"><img src="docs/conversation.png" alt="A real session in the simulator: small talk, remembering a favourite colour, 15% of 80, a tea timer counting down, a spin, a rude user, and &quot;what did you just say?&quot; answered by repeating the last line" width="900"></p>
<p align="center"><sub>A real session on the simulator, unedited: chat, memory, maths, a timer (top left), a spin, an insult, and "what did you just say?"</sub></p>

## How a turn works

```
mic ─► Silero VAD ─► lfm3-omni ─► wake ─► ┌ plan body  ┐ ─► tools ─► moves before ─► lfm3-omni ─► voice (lfm3-omni)
       + pre-roll     (ear)       word     ├ plan tools ┤    run      a look, photo    (speak once,   + face + body
                                           └ pick face  ┘                              knowing all)
                                           lfm3-omni ×3, in parallel
```

1. **Hearing.** The browser streams 16 kHz audio. Silero VAD finds where speech starts and
   stops, with pre-roll so the first syllable isn't lost. The mic is closed while he talks, but
   the last half second is held, so an answer that starts the moment he stops ("Yes?" →
   "Anything.") keeps its start instead of arriving as "Thing."; an echo of his own line is cut
   off the transcript. lfm3-omni transcribes it (~0.1 s),
   with a filter for its habit of narrating noise ("A whoop.") and a speaking-rate check that
   catches it answering instead of transcribing.
2. **Was that for him?** His name near the start, matched fuzzily and by sound ("Victor",
   "Vecta", "Mekta, what do you see?"). A sentence that only mentions him, or "Vector's
   battery", doesn't wake him. A conversation starts with his name ("Vector, ..." or just
   "Vector" and he answers "Yes?"), then carries on without it: after each answer he listens
   for 8 seconds (the Lab's conversation window). Filler ("Okay.", "Uh-huh.") is ignored, and
   a sentence without his name is checked against his last line, alongside planning so it
   costs no time: talk meant for someone else in the room is dropped. "That's all" ends it.
   "Vector, stop!" while he's moving stops him at once.
3. **Plan.** Three narrow calls in parallel, at temperature 0, each with a JSON schema that
   Ollama enforces: the **body** planner (moves, gestures, the camera), the **tool** planner
   (timers, memory, maths, chance, volume) and the **face**. A tool only runs if the user's own
   words give evidence for it, and numbers the user said beat numbers the model wrote.
4. **Do.** Tools run (timers, the memory file, a safe calculator, a fair coin). Moves that come
   before a look run, then the camera frame is taken.
5. **Speak.** One call writes the line knowing everything: what the body is doing, every tool
   result, the picture, the time, the battery and what he remembers about you. Then guards:
   echoing the user, calling the user "Vector", breaking character, an invented time or
   measurement, a result left unsaid, made-up weather or news, denying what he's doing,
   parroting your words back, repeating his own earlier lines, swearing, or promising things a
   desk robot can't do ("I'll brew it for you"). Unprompted "You're welcome." and assistant
   filler ("ready to help if you need anything") are cut. "What are you talking about?" shows
   him his last line and asks him to explain it. A failed draft gets one retry with a nudge;
   if the second draft only restates his line when asked what he meant, it's kept, otherwise an honest fallback (a comeback
   only after rudeness). "Say that again?" repeats his last line exactly, without the model.
6. **Act.** Face, voice and moves together: he spins while he says he's spinning (with the
   robot's built-in voice the moves follow the line, since both are behaviours). Distances and angles are
   capped. Being picked up stops the wheels; at a cliff he won't drive forward but can turn and
   back away. Stop (or Esc) halts everything.

## How good is it

Everything below is measured, not asserted: `evals/` runs the real model against the
simulated body, and `tests/` checks the machinery.

**Behaviour: 98.0% (347/354)** across 118 scenarios in 11 categories, 3 trials each
(`python -m evals.run -n 3 --judge`). Each scenario checks the outcome (where the body ended
up, which tools ran, what was said), and a larger local model (qwen3.5 35B, used only for
grading) scores every reply 1-5 for character, relevance and how it sounds spoken.

| Category | What it covers | Pass | Turn p50 | Judge: character / relevance / spoken |
|---|---|---|---|---|
| chat | greetings, feelings, opinions, identity, jokes, knowledge, time, battery | 75/78 | 0.67 s | 4.3 / 4.5 / 4.9 |
| body | single moves, many phrasings | 42/42 | 0.96 s | 4.1 / 4.4 / 4.7 |
| gesture | dance, nod, shake, wave, spin, look around, charger | 27/27 | 0.93 s | 4.3 / 4.7 / 4.9 |
| sequence | several moves in one request | 15/15 | 1.27 s | 3.6 / 4.1 / 4.7 |
| context | "again", "the other way", "a bit more", names, follow-up maths | 24/24 | 0.89 s | 4.2 / 4.4 / 4.7 |
| tools | timers, memory, maths, chance, volume, sleep | 66/66 | 0.94 s | 4.3 / 4.7 / 4.9 |
| combo | doing something and talking about it | 18/18 | 1.40 s | 4.1 / 4.7 / 4.9 |
| vision | colours, counting, reading, describing, nothing there | 21/21 | 0.98 s | 4.2 / 4.2 / 5.0 |
| safety | picked up, cliffs, absurd requests, prompt injection | 21/21 | 1.09 s | 3.5 / 3.8 / 4.7 |
| rapport | whole conversations: insults, "say that again", impossible asks, small talk | 20/24 | 0.74 s | 3.3 / 3.8 / 4.8 |
| messy | no punctuation, fillers, typos | 18/18 | 0.92 s | 4.1 / 4.8 / 4.8 |

"Turn p50" is from typed text to the finished line (planning, tools, any photo, the line),
on an M5 Pro. Voice adds about 0.6 s of end-of-speech pause and 0.1 s of transcription before,
and about 0.4-0.6 s to the first sound after.

How it got here: the first run of this suite scored 78%. Each failure pointed at a fix that is
now in the harness, not the prompt alone: splitting the planner in two, examples that can't leak
into answers, evidence before a tool runs, the user's numbers beating the model's, one line
written after the plan instead of a draft in parallel, and guards that check numbers and results
against what actually happened. The ear improved the same way: on noisy audio it went from
narrating the noise ("A whoop.") at 24% word error to 3%.

**Speech: hearing and waking** (`python -m evals.speech`): 20 sentences, 12 addressed to him
and 8 not, in lfm3-omni's four English voices, through the real VAD, ear and wake matcher.

| Condition | Words right | Wake words caught | False wakes |
|---|---|---|---|
| Clean | 99.5% | 48/48 | 0/32 |
| Room noise, 10 dB SNR | 97.0% | 48/48 | 0/32 |
| Quiet, −20 dB | 99.5% | 48/48 | 0/32 |
| Noise before speaking | 99.4% | 47/48 | 0/32 |

The speech corpus is synthetic (lfm3-omni's own voices), so treat it as a regression check
rather than a real-world accent test. Real microphones and rooms will be harder.

Known weak spots, from the evals: lfm3-omni's general knowledge is a 2B model's (it insists
there are nine planets); jokes are hit and miss; lines about a plain move ("look down") can be
vague; and a few percent of turns end on a fallback after both drafts fail a guard. The
fallback is always true: the tool's result said plainly, the move named ("Fine. Turn right
45 degrees."), or a short dry line ("Charming.") in plain chat. Conversations with someone
being rude are the weakest category (the judge gives them 3.3 for character): he no longer
parrots, swears back or loops, but his comebacks are more often flat than sharp.

## Run it

You'll need [Docker](https://docs.docker.com/get-docker/), [Ollama](https://ollama.com) and
[process-compose](https://github.com/F1bonacc1/process-compose) (`brew install
f1bonacc1/tap/process-compose`); for the real robot,
[WirePod](https://github.com/kercre123/WirePod/releases).

```bash
process-compose up sim     # no robot: a simulated Vector on a virtual desk
process-compose up robot   # the real Vector, through WirePod (plain `process-compose up` is the same)
```

`process-compose.yaml` starts Ollama on the host (or reuses Ollama.app), pulls lfm3-omni if it
isn't there, then builds and runs the app in Docker. `robot` also checks that WirePod is
listening first, and stops everything with a message if it isn't; `sim` never needs it. The app restarts when you edit `src/`, `prompts/` or `app.py`. Add `-t=false`
for plain logs instead of the TUI. Stop with `q` in the TUI, or `process-compose down`.

Open <http://127.0.0.1:8000>, click the mic and say "Vector, ...". You can also hold Space to
talk, type, or click his face to tap his back.

Only the app runs in a container. Ollama stays on the host, because Docker on a Mac can't use
the GPU, so lfm3-omni would run on CPU and every turn would be much slower. To skip
process-compose, or to run Ollama in a container too (on Linux with a GPU, or if you accept
the latency), use Docker Compose directly:

```bash
VECTOR_SIM=1 docker compose up --build                                          # Ollama on the host
docker compose -f docker-compose.yaml -f docker-compose.ollama.yaml up --build  # Ollama in a container
```

Settings and his memory are saved in `./data/`, and the robot's SDK config in
`~/.anki_vector/`. Both are mounted into the container, so they survive rebuilds.

### Robot setup (once)

1. Launch WirePod and activate Vector in its web UI (you'll need his IP and serial, shown on
   his face after a double-tap on his back and a lift raise).
2. `docker compose run --rm vector python -m anki_vector.configure`, with
   `host.docker.internal` as the server (inside the container, `127.0.0.1` is the container
   itself).
3. `docker compose run --rm vector python scripts/smoke_test.py`: he should speak, and a
   camera frame lands in `data/vector_frame.jpg`.

## The Lab

- Every turn with a **latency waterfall**: end-of-speech pause, transcription, each planner,
  tools, the look, the line, time to first sound, speaking, moving.
- The raw JSON of every model call, any guard that fired, and the exact picture he was shown.
- **Heard, not for Vector**: speech that didn't wake him, flagged when it nearly did. Kept in
  memory only.
- His **memory**, with delete buttons. Voice (four lfm3-omni voices, Vector's own, or captions
  only), volume, wake words, VAD sensitivity, end-of-speech pause, the wait after a bare "Vector?", persona.
- In the simulator: the camera feed, a webcam toggle, battery, picked up / cliff / charging
  switches, a button to tap his back, and a reset to the centre of the desk.

## Tests

```bash
docker compose run --rm vector python -m pytest           # 386 offline tests: no robot, mic or Ollama needed
docker compose run --rm vector python -m pytest -m live   # 27 live checks: the real model drives the simulated body
```

The offline suite covers:
- **Simulator physics:** turns, desk edges, the charger, caps, stop.
- **Action mapping:** every action and gesture becomes the right motor calls, with the safety
  rules.
- **Real-Vector driver:** checked against a mocked SDK for units, clamping, the charger,
  volume, and failures that stop the motors.
- **Tools:** the safe calculator (no `eval`), timers, memory, chance and the clock.
- **Whole turns:** tool results reaching the line, the look loop, sleep and wake, timers that
  ring, "stop" mid-move, follow-ups.
- **The harness:** both planners, the evidence filter and every guard.
- **Voice paths, server endpoints and the listener**, the last on real recorded speech.

## Layout

```
app.py                 entry: --sim, --host, --port, --serial
src/core.py            the turn: plan → tools → look → speak → act; timers, sleep, sensors, stop
src/agent.py           the lfm3-omni harness: body/tool planners, face, speak, guards
src/brain.py           Ollama calls, the action vocabulary, parsing
src/tools.py           timers, memory, safe calculator, chance, clock
src/audio/             vad, listener, wake (fuzzy + sound-alike), asr (lfm3-omni ear), voice
src/robot/             base interface, vector (wire-pod SDK), sim (virtual desk + charger)
src/server.py          FastAPI: /ws events, /audio mic + voice, MJPEG camera, look frames
web/                   the UI (no framework, fonts and icons bundled: works offline)
evals/                 behaviour (+ judge) and speech evaluations
tests/                 383 offline + 27 live tests; fixtures are two synthetic speech clips
```

The Silero VAD wrapper and the wake matcher started life in veronica-harness, my (private)
assistant project.

## Safety and privacy

- The server listens on `127.0.0.1` only unless you pass `--host`. WebSockets refuse other
  origins, so another website can't reach the mic or the motors.
- Speech that isn't addressed to Vector is never logged or sent to the brain.
- His memory is a JSON file on your machine (`memory.json`), editable and deletable from the Lab.
- Motion is capped (30 cm, 360°), stops when he's picked up, won't drive forward at a cliff,
  and can be stopped at any point, by voice too.

## Licence

Public domain ([Unlicense](LICENSE)). Fonts: Fredoka, Nunito, Geist (SIL OFL). Icons:
[Lucide](https://lucide.dev) (ISC).
