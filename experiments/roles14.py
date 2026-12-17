"""Post-life causal tests. Labels are available only to the observer."""
from .e13 import Trial, field, t, sys, Path, json
from .e14 import model


@t.no_grad()
def audit(seed, tag, opp, net, intact):
    snap = t.load(f'runs/e14{tag}_{seed}_{opp}.pt', weights_only=True)
    hidden, coeff = snap['state']

    def read(i, cut=None):
        b = field(seed, net, bool(opp), True) if i == 2 else Trial(seed, net, False)
        w = b.w
        if i < 2:
            w.paint, w.laws = snap['sets'][i]
            w.g.manual_seed(seed+1600000+i)
            w.x = t.randint(4, (1,), generator=w.g)
        b.base.load_state_dict(snap['base'])
        b.state = hidden, coeff.clone()
        if cut is not None:
            b.state[1][cut] = 0
            return b.stream('new')['meal']
        w.g.manual_seed(seed+3900000+i)
        if i == 2:
            w.surface.manual_seed(seed+4000000)
        margins = []
        predict = net.predict
        tick = 0

        def observe(state, z, q):
            nonlocal tick
            tick += 1
            if tick % 3 == 0 and not w.visible and w.clear:
                direction = 1 if (w.x+1)%4 == w.food else -1
                sign, mix = net.mod(z).chunk(2, -1)
                change = (sign*mix.sigmoid()).flatten().diff()
                margins.append(direction*change*net.key(z).flatten()*coeff.flatten())
            return predict(state, z, q)

        net.predict = observe
        try:
            b.stream('new')
        finally:
            del net.predict
        return t.stack(margins).mean(0)

    active = coeff.flatten().nonzero().flatten()
    n = len(active)//2
    if not n:
        return dict(passed=False, active=len(active))
    score = (read(0)+read(1))/2-read(2)
    order = active[score[active].argsort()]

    def lesion(cut):
        return [(read(0, cut)+read(1, cut))/2, read(2, cut)]

    f, m = lesion(order[:n]), lesion(order[-n:])
    old = sum(intact['stress']['kept'+str(i)]['meal'] for i in range(2))/2
    new = intact['kept']['meal']
    passed = f[0]-m[0] >= .05 and m[1]-f[1] >= .05 and old > m[0] and new > f[1]
    return dict(active=len(active), intact=[old,new], cut_field=f, cut_old=m, passed=passed)


if __name__ == '__main__':
    t.set_num_threads(1)
    seed = int(sys.argv[1])
    for tag in sys.argv[2:]:
        net = model(seed, tag)
        stem = f'runs/e14{tag}_{seed}'
        rows = json.loads(Path(stem+'.json').read_text())
        data = [audit(seed, tag, i, net, r) for i,r in enumerate(rows)]
        Path(stem+'_roles.json').write_text(json.dumps(data,allow_nan=False)+'\n')
