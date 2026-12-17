from .scale_eye import frames
import json, sys
import torch as t
from .selective import Reader, features, eye, view
from .surface import stream
from .motifs_test import Feedback, Moments
from .temporal import Motor, restore_all, LIVE, grid, scene, reach


@t.no_grad()
def evaluate(seed, order, b, q, n=256):
    models = restore_all(seed, order)
    motor = Motor()
    motor.load_state_dict(
        t.load(LIVE.parent / f"motifs_{seed}_{order}.pt", weights_only=True)
    )
    net = eye(seed)
    reader = Reader()
    reader.load_state_dict(t.load(f"runs/reader_{seed}.pt", weights_only=True))
    mem, mom = Feedback(n), Moments(n)
    sparse = "--sparse" in sys.argv
    bank = (
        (5000 if "--replicate" in sys.argv else 4000 if sparse else 3000) + 2 * seed + b
    )
    t.manual_seed(490000 + bank)
    out = {}
    for i, f, s, g in stream(bank, n):
        h = models[0].core(scene(g)[:, :1])[1][0]
        key = view(net, f, g, True)
        p = mem.read(key)
        if i < 32:
            u = motor.choose(h, mom.modal(p))
            _, c, _, x = reach(*models, t.zeros(n, 16), g, s, q, u)
            if seed == 1:
                LIVE.write_text(
                    json.dumps([float(s[0] * [5, 7.5][b]), g[0], c[0].tolist(), 0])
                )
            mem.update(key, p, x[:, 0], True)
            mom.update(x[:, 0])
            if i == 15:
                before = mem.weights.clone()
            continue
        scale = mom.modal(t.ones_like(p))
        first = features(key[:, None], mem, scale)[:, 0]
        selected = reader.choose(first)
        mask = selected.roll(1, 0)
        # Full counterfactual batch is also the all-three control.
        img = t.nn.functional.avg_pool2d(
            frames(f.cuda(), t.tensor(g, device="cuda"), True), 8
        )
        keys = t.stack([key, net(img).cpu(), view(net, f, g, True)], 1)
        allp = reader.combine(features(keys, mem, scale))
        chosen = t.where(selected, allp, p)
        shuffled = t.where(mask, allp, p)
        cost = n + 2 * int(selected.sum())
        if sparse:
            cost = n + int(selected.sum())
            aux = key.clone()
            rows = selected[:, 0]
            if rows.any():
                aux[rows] = net(img[rows.cuda()]).cpu()
            chosen = t.where(
                selected,
                reader.combine(features(t.stack([key, aux], 1), mem, scale)),
                p,
            )
            two = reader.combine(features(keys[:, :2], mem, scale))
            t.testing.assert_close(
                chosen, t.where(selected, two, p), atol=1e-4, rtol=1e-4
            )
            shuffled = t.where(mask, two, p)
        for name, pred, count in [
            ("before", (before * key).sum(1, True).float(), n),
            ("single", p, n),
            ("three", allp, 3 * n),
            ("selected", chosen, cost),
            ("permuted", shuffled, cost),
        ]:
            u = motor.choose(h, mom.modal(pred))
            ok, c, _, _ = reach(*models, t.zeros(n, 16), g, s, q, u)
            far = abs(g) > 0.55
            out.setdefault(name, t.zeros(6, dtype=t.long)).add_(
                t.tensor(
                    [
                        int(ok.sum()),
                        n,
                        int(ok[far].sum()),
                        int(far.sum()),
                        count,
                        int((pred[:, 0].numpy() * s > 0).sum()),
                    ]
                )
            )
    print(
        json.dumps(
            dict(
                seed=seed,
                order=order,
                body=b,
                counts={k: v.tolist() for k, v in out.items()},
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    for seed in (1, 2):
        for o in (0, 1):
            for b, q in enumerate(grid()):
                evaluate(seed, o, b, q)
