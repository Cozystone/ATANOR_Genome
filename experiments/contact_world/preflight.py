"""World pre-check for the contact world: ceilings, floors and the same-past pair. No model is involved.

    python -m experiments.contact_world.preflight            # 256 development lives per cell, about six CPU minutes
    python -m experiments.contact_world.preflight 32         # quick look
    python -m experiments.contact_world.preflight report     # print the tables again from the saved numbers

Writes experiments/contact_world/preflight.json and prints the tables that README.md quotes.
Development seeds only (710000 ...). Held-out seeds are made at final integration, not here.
"""

import copy
import json
import sys
from pathlib import Path
from .world import ContactWorld, REGIMES
from .evaluator import SCRIPTS, SENSED, Never, Prudent, Sensed, measure, measure_sensed

FIRST = 710000
OUT = Path(__file__).with_name("preflight.json")


def pair(seed):
    """Same past, then the law differs. Returns per script the good-meal count in (as it fell, reversed) for that round."""
    lead = Prudent()          # a script that stays alive, so every start reaches the fork
    w = ContactWorld("volatile")
    out = w.reset(seed)
    lead.begin(seed)
    while not out[2]:
        h = w._h
        if h.tick > 200 and h.phase == "gap" and h.dark and h.gap_left == 3:
            break
        out = w.step(lead.act(w))
    if out[2]:
        return None
    k, row = w._h.k, {}
    for name, script, mask in (("never check", Never(), False), ("check after dark", Prudent(), False),
                               ("check after dark, bud outcome blanked", Prudent(), True)):
        ends = []
        for flip in (False, True):
            b = w.fork(flip=flip, mask=mask)
            s = copy.deepcopy(script)
            s.begin(seed)
            s.feel(b)                          # the same felt past as the life so far
            o = (None, None, False)
            while not o[2] and b._h.k == k:
                o = b.step(s.act(b))
            end = [e for e in b._log if e["k"] == k and e["type"] == "fruit"]
            ends.append(int(bool(end) and end[0]["change"] > 0))
        row[name] = ends
    return row


def main(n):
    seeds = range(FIRST, FIRST + n)
    table = {r: {S.name: measure(S, r, seeds) for S in SCRIPTS} for r in REGIMES}
    for r in REGIMES:
        table[r].update({Sensed(m).name: measure_sensed(m, r, seeds) for m in SENSED})
    pairs = [p for p in map(pair, seeds) if p]
    assert len(pairs) == n, "every start must reach the fork"
    same = {k: [sum(p[k][i] for p in pairs) for i in (0, 1)] for k in pairs[0]}
    saved = dict(lives=n, first_seed=FIRST, table=table, pairs=len(pairs), pair_good=same)
    OUT.write_text(json.dumps(saved, indent=1) + chr(10))
    report()


def report():
    saved = json.loads(OUT.read_text())
    n, table, pairs, same = saved["lives"], saved["table"], saved["pairs"], saved["pair_good"]
    for r in REGIMES:
        print()
        print(f"### {r} - {n} lives per row")
        print()
        print("| script | survived | body gained / life | good | bad | timeout | cut short | rounds | checks |"
              " checks when already known |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, c in table[r].items():
            print(f"| {name} | {n - c['died']}/{n} | {c['gained_per_life']:.2f} | {c['good']} | {c['bad']} | {c['timeout']} |"
                  f" {c['unfinished']} | {c['rounds']} | {c['checks']} | {c['checks_known']}/{c['rounds_known']} |")
        print()
        print("| script | good after a check | good when known, no check | good when unsure, no check |"
              " good right after a bad meal |")
        print("|---|---:|---:|---:|---:|")
        for name, c in table[r].items():
            print(f"| {name} | {c['after_check_good']}/{c['after_check']} | {c['known_nocheck_good']}/{c['known_nocheck']} |"
                  f" {c['unsure_nocheck_good']}/{c['unsure_nocheck']} | {c['after_bad_good']}/{c['after_bad']} |")
    print()
    print("### what a check costs - mean ticks from the things appearing to the meal (meals counted)")
    print()
    print("| life | script | rounds with a check | rounds without |")
    print("|---|---|---:|---:|")
    for r in REGIMES:
        for name in ("check after dark", "check after dark (senses only)"):
            c = table[r][name]
            print(f"| {r} | {name} | {c['ticks_checked'] / max(c['meals_checked'], 1):.1f} ({c['meals_checked']}) |"
                  f" {c['ticks_unchecked'] / max(c['meals_unchecked'], 1):.1f} ({c['meals_unchecked']}) |")
    print()
    print(f"### same past, law as it fell vs reversed - {pairs} pairs (volatile lives, forked inside a dark gap)")
    print()
    print("| script for that round | good meal, law as it fell | good meal, law reversed |")
    print("|---|---:|---:|")
    for k, v in same.items():
        print(f"| {k} | {v[0]}/{pairs} | {v[1]}/{pairs} |")


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 256)
