import mujoco as m
import numpy as np


def world(seed):
    rng = np.random.default_rng(seed)
    scene = ''
    for angle in np.linspace(-1.55,1.55,18):
        x,y = np.sin(angle)*2,np.cos(angle)*2
        color = ' '.join(map(str,rng.uniform(.1,1,3)))
        scene += f'<geom type="box" pos="{x} {y} {rng.uniform(.3,1)}" size=".12 .12 .38" rgba="{color} 1"/>'
    return m.MjModel.from_xml_string(f"""<mujoco>
    <option timestep=".01"/>
    <worldbody>
    <light pos="0 0 3"/>
    <geom type="plane" size="5 5 .1"/>
    {scene}
    <body pos="0 0 .7">
    <joint name="neck" axis="0 0 1" damping=".1"/>
    <inertial mass="1" pos="0 0 0" diaginertia=".02 .02 .02"/>
    <camera name="eye" xyaxes="1 0 0 0 0 1" fovy="60"/>
    </body></worldbody>
    <actuator><motor joint="neck"/></actuator>
    </mujoco>""")


def sample(seed,n):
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
            frames = []
            for sign in (1,-1):
                m.mj_resetData(model,d)
                d.qpos[0] = pos
                start = view()
                if sign==1:
                    initial = start
                else:
                    assert np.array_equal(initial,start)
                d.ctrl[0] = sign*u
                m.mj_step(model,d,nstep=9)
                frames.append(view())
            rows.append((initial,u,*frames))
    return [np.array(col) for col in zip(*rows)]


if __name__=='__main__':
    from pathlib import Path
    Path('runs').mkdir(exist_ok=True)
    for seed,n in ((71,512),(72,128)):
        data = sample(seed,n)
        print(seed,n,np.mean((data[2]-data[3])**2),flush=True)
        np.savez(f'runs/head{seed}.npz',*data)
