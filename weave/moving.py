"""Matched velocity and torque interventions. No physical state enters Weave."""
from .head import world,m,np
from .temporal import TemporalWeave,t
from pathlib import Path
import json


def generate(seed,n):
    rng = np.random.default_rng(seed+10)
    model = world(seed)
    d = m.MjData(model)
    with m.Renderer(model,height=48,width=64) as renderer:
        def view():
            m.mj_forward(model,d)
            renderer.update_scene(d,camera='eye')
            return renderer.render().reshape(12,4,16,4,3).mean((1,3))/255
        rows = []
        for _ in range(n):
            pos = rng.uniform(-.65,.65)
            u = rng.choice([-1,1])*rng.uniform(.25,1.)
            v = rng.choice([-1,1])*rng.uniform(.5,2.)
            for direction in (1,-1):
                m.mj_resetData(model,d)
                d.qvel[0] = direction*v
                m.mj_step(model,d,nstep=9)
                offset = d.qpos[0]
                m.mj_resetData(model,d)
                d.qpos[0] = pos-offset
                d.qvel[0] = direction*v
                previous = view()
                m.mj_step(model,d,nstep=9)
                assert abs(d.qpos[0]-pos)<1e-12
                speed = d.qvel[0]
                d.qpos[0] = pos
                current = view()
                if direction==1:
                    anchor = current
                else:
                    assert np.array_equal(current,anchor)
                for command in (u,-u):
                    m.mj_resetData(model,d)
                    d.qpos[0],d.qvel[0],d.ctrl[0] = pos,speed,command
                    m.mj_step(model,d,nstep=9)
                    rows.append((previous,current,command,view()))
    return [t.tensor(np.array(col),dtype=t.float32) for col in zip(*rows)]


def evaluate(seed,variant,train,test):
    t.manual_seed(seed)
    net = TemporalWeave(1,variant)
    opt = t.optim.Adam(net.parameters())
    for p,x,a,y in zip(*(col[::4] for col in train)):
        pred = net(x[None],a.reshape(1,1),p[None])
        opt.zero_grad(set_to_none=True)
        (pred-y).square().mean().backward()
        opt.step()
    with t.no_grad():
        p,x,a,y = test
        out = net(x,a[:,None],p)
        def loss(o):
            return (o-y).square().flatten(1).mean(1).reshape(-1,2,2)
        def match(dim):
            opposite = out.reshape(-1,2,2,*out.shape[1:]).flip(dim).reshape_as(out)
            return (loss(out).mean(dim)<loss(opposite).mean(dim)).float().mean().item()
        return dict(motion=match(1),command=match(2),issued=loss(out).mean().item(),
                    no_motion=loss(net(x,a[:,None],x)).mean().item(),
                    no_command=loss(net(x,a[:,None]*0,p)).mean().item(),copy=loss(x).mean().item())


if __name__=='__main__':
    t.set_num_threads(1)
    train,test = generate(81,512),generate(82,128)
    data = {}
    for arm in ('time','signed'):
        rows = [evaluate(s,arm,train,test) for s in range(17001,17007)]
        print(arm,{k:np.mean([r[k] for r in rows]).item() for k in rows[0]},
              sum(min(r['motion'],r['command'])>.8 and
                  r['issued']<min(r['no_motion'],r['no_command'],r['copy']) for r in rows))
        data[arm] = rows
    Path('runs').mkdir(exist_ok=True)
    Path('runs/moving.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
