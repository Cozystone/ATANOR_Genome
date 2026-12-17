"""Post hoc, matched depletion of acquired coefficients vs base drift."""
from .e14 import model,t
from .e13 import Trial,json,sys,Path


@t.no_grad()
def crossed(seed, tag):
    net = model(seed, tag)
    out = []
    for opp in (0,1):
        snap = t.load(f'runs/e14{tag}_{seed}_{opp}.pt',weights_only=True)
        b = Trial(seed,net,bool(opp))
        b.state = snap['state']
        state_only = b.old_read(seed)
        b.base.load_state_dict(snap['base'])
        b.state = net.blank()
        base_only = b.old_read(seed)
        out.append(dict(state_only=state_only, base_only=base_only))
    return out


if __name__ == '__main__':
    t.set_num_threads(1)
    seed = int(sys.argv[1])
    for tag in sys.argv[2:]:
        p = Path(f'runs/e14{tag}_{seed}_cross.json')
        p.write_text(json.dumps(crossed(seed,tag))+'\n')
