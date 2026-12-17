"""Verify fixed controls and summarize paired treatment effects."""

from pathlib import Path
import json
import numpy as np
from .modulate_run import score


def compare(folder, reference="modulate"):
    rows = []
    for s in (1, 2):
        for b in (0, 1):
            base, new = [
                json.loads((Path("results") / f / f"{s}_{b}.json").read_text())
                for f in (reference, folder)
            ]
            assert base["bank"] == new["bank"]
            for k in ("hits", "weights", "probes"):
                np.testing.assert_array_equal(
                    np.array(base[k])[:, 1:4], np.array(new[k])[:, 1:4]
                )
            if folder.startswith("shared_"):
                expected = np.array(new["writes"])[:-1]
                expected[[63, 127]] = 1 - expected[[63, 127]]
                np.testing.assert_allclose(
                    expected, np.array(new["weights"])[1:, 0], atol=2e-7
                )
            ok, m = score(new)
            rows.append(np.column_stack((ok, m.T, (m - score(base)[1]).T)))
    a = np.concatenate(rows)
    print(
        "pass, A B return equalB equalReturn first8 wA wB wReturn oldA oldB fullB, then deltas"
    )
    print(a.mean(0).round(4))
    print(a[:, [0, 2, 3, 6, 11, 12]].round(4))


if __name__ == "__main__":
    compare("recurring")


def writes(seed, name):
    import torch as t
    from .modulate import load, variant, batch, recall

    core, maps = load(seed)
    m = variant(name)
    m.load_state_dict(t.load(f"runs/{name}_{seed}.pt", weights_only=True))
    t.manual_seed(496000 + seed)
    n = 512
    cue, obs = batch(n, 64, maps)
    state = t.zeros(n, 2, 16, 16)
    ctx = t.zeros(n, 2, 16)
    values = []
    with t.no_grad():
        for i in range(64):
            state, ctx = m.update(
                core.cell, state, cue[:, i], recall(state, cue[:, i]), obs[:, i], ctx
            )
            values.append(m.writes(ctx))
    w = t.stack(values)[-16:]
    return [w.mean().item(), (w[:, :, 0] - w[:, :, 1]).abs().mean().item()]
