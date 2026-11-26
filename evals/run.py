"""Behaviour eval: every scenario, several times, through the real lfm3-omni and a simulated body.

    .venv/bin/python -m evals.run                       # all scenarios, 3 trials each
    .venv/bin/python -m evals.run -k vision -n 5         # a category or id pattern, 5 trials
    .venv/bin/python -m evals.run --judge                # also score replies with a judge model

Writes evals/results/behaviour-<time>.json and prints a table per category, then every
failure with the reason and what Vector actually said and did.

The judge (default qwen3.5:35b-a3b-nvfp4, used only for grading, never by Vector) scores
each reply 1-5 for staying in character, answering what was asked, and sounding natural
spoken aloud.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals.harness import run_scenario
from evals.scenarios import SCENARIOS

OUT = Path(__file__).parent / "results"
JUDGE_MODEL = "qwen3.5:35b-a3b-nvfp4"

JUDGE_PROMPT = """You grade replies from Vector, a small desk robot with a sarcastic, sharp, Ultron-like personality that is still genuinely helpful. Replies are spoken aloud, so they must be short (one or two sentences) and plain.

Score the LAST reply from 1 (bad) to 5 (excellent) on:
- character: sounds like Vector (dry, witty, a bit superior), not a generic assistant.
- relevance: actually responds to what the user said, and correctly reports any result (a sum, a timer, what it saw).
- spoken: natural to hear aloud, brief, no lists or formatting.
Then give one short sentence on the biggest problem, or "none"."""

JUDGE_SCHEMA = {"type": "object", "properties": {
    "character": {"type": "integer", "minimum": 1, "maximum": 5},
    "relevance": {"type": "integer", "minimum": 1, "maximum": 5},
    "spoken": {"type": "integer", "minimum": 1, "maximum": 5},
    "problem": {"type": "string"}}, "required": ["character", "relevance", "spoken", "problem"]}


def judge(client, run) -> dict | None:
    convo = []
    for t in run.turns:
        convo.append(f"User: {t.text}")
        results = [a.get("result") for a in t.actions_done if a.get("result")]
        acts = [a["do"] for a in t.actions_done if not a.get("result")]
        if results:
            convo.append(f"(tool results: {'; '.join(results)})")
        if acts:
            convo.append(f"(robot did: {', '.join(acts)})")
        if t.looked:
            convo.append("(robot looked through its camera)")
        convo.append(f"Vector: {t.final['say']}")
    try:
        res = client.chat(model=JUDGE_MODEL, think=False, format=JUDGE_SCHEMA, keep_alive="30m",
                          options={"temperature": 0, "num_predict": 120},
                          messages=[{"role": "system", "content": JUDGE_PROMPT},
                                    {"role": "user", "content": "\n".join(convo)}])
        return json.loads(res.message.content)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-n", "--trials", type=int, default=3)
    p.add_argument("-k", "--filter", default="", help="regex on scenario id or category")
    p.add_argument("--judge", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.ERROR)

    chosen = [s for s in SCENARIOS if re.search(a.filter, s.id) or re.search(a.filter, s.category)]
    print(f"{len(chosen)} scenarios × {a.trials} trials\n")
    rows, started = [], time.time()
    client = None
    if a.judge:
        import ollama
        client = ollama.Client()
    judge_pool = ThreadPoolExecutor(max_workers=1)
    pending = []

    for s in chosen:
        for trial in range(a.trials):
            run, why = run_scenario(s)
            row = {"id": s.id, "category": s.category, "trial": trial, "pass": why is None, "why": why,
                   "says": s.says, "did": run.summary(), "seconds": [round(x, 3) for x in run.seconds],
                   "first_think": [t.first["seconds"] for t in run.turns if t.first]}
            rows.append(row)
            if client and run.turns:
                pending.append((row, judge_pool.submit(judge, client, run)))
            if not a.quiet:
                mark = "·" if why is None else "✗"
                print(f"{mark} {s.id:24} {run.summary()[:150]}" + (f"\n    ✗ {why}" if why else ""))
    for row, fut in pending:
        row["judge"] = fut.result()

    # ── Report ──────────────────────────────────────────────────────────────
    by_cat: dict[str, list] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    print(f"\n{'category':10} {'pass':>9}  {'scenarios all-pass':>18}  {'turn p50':>8} {'p90':>6}"
          + ("  judge char/rel/spoken" if client else ""))
    total = 0
    for cat, rs in by_cat.items():
        passed = sum(r["pass"] for r in rs)
        total += passed
        ids = {r["id"] for r in rs}
        solid = sum(all(r["pass"] for r in rs if r["id"] == i) for i in ids)
        secs = sorted(x for r in rs for x in r["seconds"])
        p50 = statistics.median(secs) if secs else 0
        p90 = secs[int(len(secs) * 0.9) - 1] if secs else 0
        line = f"{cat:10} {passed:>4}/{len(rs):<4}  {solid:>8}/{len(ids):<9}  {p50:>7.2f}s {p90:>5.2f}s"
        if client:
            js = [r["judge"] for r in rs if r.get("judge") and "character" in r["judge"]]
            if js:
                line += "  " + "/".join(f"{statistics.mean(j[k] for j in js):.1f}" for k in ("character", "relevance", "spoken"))
        print(line)
    print(f"\n{'all':10} {total:>4}/{len(rows):<4}  ({100 * total / max(1, len(rows)):.1f}%)   {time.time() - started:.0f} s")

    fails = [r for r in rows if not r["pass"]]
    if fails:
        print("\nFailures:")
        for r in fails:
            print(f"  {r['id']} (trial {r['trial']}): {r['why']}\n      {r['did'][:220]}")
    if client:
        low = sorted((r for r in rows if r.get("judge") and "character" in r["judge"]),
                     key=lambda r: r["judge"]["character"] + r["judge"]["relevance"] + r["judge"]["spoken"])[:8]
        print("\nLowest judged:")
        for r in low:
            j = r["judge"]
            print(f"  {r['id']}: {j['character']}/{j['relevance']}/{j['spoken']} {j['problem']}\n      {r['did'][:200]}")

    OUT.mkdir(exist_ok=True)
    path = OUT / f"behaviour-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(rows, indent=1, default=str))
    print(f"\n→ {path}")


if __name__ == "__main__":
    main()
