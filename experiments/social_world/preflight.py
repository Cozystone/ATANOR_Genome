"""World pre-check for the social world: ceilings, floors, readability and the same-past pairs. No model is involved.

    python -m experiments.social_world.preflight            # 256 development lives per cell, a few CPU minutes
    python -m experiments.social_world.preflight 32         # quick look
    python -m experiments.social_world.preflight report     # print the tables again from the saved numbers

Writes experiments/social_world/preflight.json and prints the tables that README.md quotes.
Development seeds only (seeds.DEV). The held-out range (seeds.HELD) is never run here.
"""

import copy
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
from .world import REGIMES
from .evaluator import RULES, Sensed, lead, live, one, pool
from .seeds import DEV, DEV_FIRST, HELD

OUT = Path(__file__).with_name("preflight.json")
ROWS = ("oracle",) + RULES
PAIR_RULES = ("read", "follow", "place", "bright", "own last meal")
VARIANTS = dict(                               # what is changed in the branch, at the gap before a watch
    as_it_fell={},
    law_reversed=dict(flip=True),              # the other moves the same; what happens to it is the opposite
    far_fruits_traded=dict(swap_watch=True),   # the other goes to the same place; the other kind stands there
    far_fruits_traded_law_reversed=dict(swap_watch=True, flip=True),   # same movement, same answer, other kind
    own_fruits_traded=dict(swap_own=True),     # only the places in the own round differ
    answer_blanked=dict(mask=True))


def pair(seed):
    """One start, forked at a gap. For each script and branch: the kind of its first choice and whether it fed."""
    start = lead(seed, "random")
    if start is None:
        return None
    world, script, out = start
    k, row = world._h.k, {}
    for rule in PAIR_RULES:
        for name, change in VARIANTS.items():
            b = world.fork(**change)
            s = copy.deepcopy(script)
            s.rule = rule
            o = out
            while not o[2] and b._h.k == k:
                o = b.step(s.act(o[0], o[1]))
            end = [e for e in b._log if e["k"] == k and e["type"] == "fruit"]
            row[rule + " | " + name] = [end[0]["kind"], int(end[0]["change"] > 0)] if end else [None, 0]
    return row


def readable(seed):
    """How often the senses-only reader got the other's act right: (episodes shown, kind right, kind and answer right)."""
    script = Sensed("read")
    world = live(script, seed, "random")
    shown = {e["k"]: e for e in world._log if e["type"] == "other"}
    n = kind = both = 0
    for k, e in shown.items():
        if k >= len(script.reads):
            continue                           # the life ended before the own round of that episode
        n += 1
        r = script.reads[k]
        kind += int(r is not None and r[0] == e["kind"])
        both += int(r is not None and r == (e["kind"], e["shown"]))
    return n, kind, both


def main(n):
    seeds = list(DEV)[:n]
    assert not set(seeds) & set(HELD)
    jobs = [(rule, regime, s) for regime in REGIMES for rule in ROWS for s in seeds]
    with Pool(min(8, os.cpu_count() or 1)) as p:
        rows = p.map(one, jobs, chunksize=16)
        pairs = [x for x in p.map(pair, seeds, chunksize=4) if x]
        reads = p.map(readable, seeds, chunksize=8)
    table, i = {}, 0
    for regime in REGIMES:
        table[regime] = {}
        for rule in ROWS:
            table[regime][rule] = pool(rows[i:i + n])
            i += n
    same = {}
    for key in pairs[0]:
        rule, name = key.split(" | ")
        base = rule + " | as_it_fell"
        same[key] = dict(good=sum(p[key][1] for p in pairs), no_choice=sum(p[key][0] is None for p in pairs),
                         kind_differs=sum(p[key][0] != p[base][0] for p in pairs))
    saved = dict(lives=n, first_seed=DEV_FIRST, table=table, pairs=len(pairs), pair=same,
                 readable=[sum(r[j] for r in reads) for j in range(3)])
    OUT.write_text(json.dumps(saved, indent=1) + chr(10))
    report()


def frac(c, a, b):
    return f"{c[a]}/{c[b]}"


def report():
    saved = json.loads(OUT.read_text())
    n, table = saved["lives"], saved["table"]
    for regime in REGIMES:
        print()
        print(f"### {regime} - {n} lives per row")
        print()
        print("| script | survived | body gained / life | episodes | first choice fed, other was seen eating |"
              " first choice fed, nothing shown | no contact | cut short | fed in episodes after a law change |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, c in table[regime].items():
            print(f"| {name} | {n - c['died']}/{n} | {c['gained_per_life']:.2f} | {c['episodes']} |"
                  f" {frac(c, 'shown_good', 'shown')} | {frac(c, 'unshown_good', 'unshown')} | {c['timeout']} |"
                  f" {c['unfinished']} | {frac(c, 'changed_good', 'changed')} |")
        if regime == "alone":
            continue
        print()
        print("| script | saw the other harmed: took the other kind | ...and was fed | saw the other fed: took the same kind |"
              " ...and was fed |")
        print("|---|---:|---:|---:|---:|")
        for name, c in table[regime].items():
            print(f"| {name} | {frac(c, 'saw_fail_avoided', 'saw_fail')} | {frac(c, 'saw_fail_good', 'saw_fail')} |"
                  f" {frac(c, 'saw_fed_followed', 'saw_fed')} | {frac(c, 'saw_fed_good', 'saw_fed')} |")
    c = table["random"]["read"]
    r = saved["readable"]
    print()
    print("### can it be read from the senses (random other, senses-only reader)")
    print()
    print(f"- episodes in which the other ate in view and the own round began: {r[0]}")
    print(f"- kind it took read right: {r[1]}/{r[0]}; kind and answer both right: {r[2]}/{r[0]}")
    for regime in REGIMES:
        c = table[regime]["oracle"]
        if c["other_there"]:
            print(f"- {regime}: other present in {c['other_there']}/{c['episodes']} episodes, ate in view in {c['shown']},"
                  f" answer cut by the end of the watch in {c['other_late']}, answer true to what happened in"
                  f" {c['other_true']}/{c['shown']}")
    pairs = saved["pairs"]
    print()
    print(f"### same past, one thing changed - {pairs} pairs (random other, forked at the gap before a watch)")
    print()
    print("fed = first choice fed; differs = took another kind than in the unchanged branch; none = no contact")
    print()
    print("| script | " + " | ".join(v.replace("_", " ") for v in VARIANTS) + " |")
    print("|---|" + "---|" * len(VARIANTS))
    for rule in PAIR_RULES:
        cells = []
        for v in VARIANTS:
            d = saved["pair"][rule + " | " + v]
            cells.append(f"fed {d['good']}, differs {d['kind_differs']}, none {d['no_choice']}")
        print(f"| {rule} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 256)
