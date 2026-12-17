"""World pre-check for the contact world: ceilings, floors and the same-past pair. No model is involved.

    python -m experiments.contact_world.preflight            # 256 development lives per cell, about four CPU minutes
    python -m experiments.contact_world.preflight 32         # quick look

Writes experiments/contact_world/preflight.json and prints the tables that README.md quotes.
Development seeds only (710000 ...). Held-out seeds are made at final integration, not here.
"""

import copy
import json
import sys
from pathlib import Path
from .world import ContactWorld, REGIMES
from .evaluator import SCRIPTS, Never, Prudent, live, measure

FIRST = 710000
OUT = Path(__file__).with_name("preflight.json")


def pair(seed):
    """Same past, then the law differs. Returns per script the good-meal count in (unchanged, changed) for that round."""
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
    pairs = [p for p in map(pair, seeds) if p]
    assert len(pairs) == n, "every start must reach the fork"
    same = {k: [sum(p[k][i] for p in pairs) for i in (0, 1)] for k in pairs[0]}
    OUT.write_text(json.dumps(dict(lives=n, first_seed=FIRST, table=table, pairs=len(pairs), pair_good=same), indent=1) + "\n")
    for r in REGIMES:
        print(f"\n### {r} - {n} lives per row\n")
        print("| script | survived | body gained / life | good | bad | timeout | cut short | rounds | checks | checks when already known |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, c in table[r].items():
            print(f"| {name} | {n - c['died']}/{n} | {c['gained_per_life']:.2f} | {c['good']} | {c['bad']} | {c['timeout']} |"
                  f" {c['unfinished']} | {c['rounds']} | {c['checks']} | {c['checks_known']}/{c['rounds_known']} |")
        print("\n| script | good after a check | good when known, no check | good when unsure, no check | good right after a bad meal |")
        print("|---|---:|---:|---:|---:|")
        for name, c in table[r].items():
            print(f"| {name} | {c['after_check_good']}/{c['after_check']} | {c['known_nocheck_good']}/{c['known_nocheck']} |"
                  f" {c['unsure_nocheck_good']}/{c['unsure_nocheck']} | {c['after_bad_good']}/{c['after_bad']} |")
    print(f"\n### same past, law unchanged vs changed - {len(pairs)} pairs (volatile lives, forked inside a dark gap)\n")
    print("| script for that round | good meal, unchanged branch | good meal, changed branch |")
    print("|---|---:|---:|")
    for k, v in same.items():
        print(f"| {k} | {v[0]}/{len(pairs)} | {v[1]}/{len(pairs)} |")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 256)
