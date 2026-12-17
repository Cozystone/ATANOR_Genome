"""Independent resets for controlled physical interventions, not agent actions."""
from .head import world,m,np
from pathlib import Path


def generate(seed,count):
    model = world(seed)
    d = m.MjData(model)
    rng = np.random.default_rng(seed)
    with m.Renderer(model,height=48,width=64) as renderer:
        def response(pos,force):
            m.mj_resetData(model,d)
            d.qpos[0] = pos
            d.ctrl[0] = force
            m.mj_step(model,d,nstep=9)
            m.mj_forward(model,d)
            renderer.update_scene(d,camera='eye')
            return renderer.render().reshape(12,4,16,4,3).mean((1,3)).flatten()/255
        for _ in range(count):
            pos = rng.uniform(-.65,.65)
            direction = rng.choice([-1,1])
            commands = rng.uniform(-1,1,12)
            before = response(pos,0)
            yield commands,np.stack([response(pos,direction*u)-before for u in commands])


if __name__=='__main__':
    Path('runs').mkdir(exist_ok=True)
    for seed,n in ((91,256),(92,64)):
        x,y = zip(*generate(seed,n))
        np.savez(f'runs/interventions{seed}.npz',x=x,y=y)
