"""Both domains use [episode, context, direction, (16 + 2 + 16)]."""
from pathlib import Path
import numpy as np
import torch as t


def angles(rng):
    theta = rng.uniform(0,2*np.pi)+np.arange(16)*np.pi/8
    return np.stack((np.cos(theta),np.sin(theta)),1)[np.r_[0:16:2,1:16:2]]


def physical(seed,n):
    from .head import m,world
    from tempfile import TemporaryDirectory
    import xml.etree.ElementTree as ET
    with TemporaryDirectory() as folder:
        path = str(Path(folder)/'scene.xml')
        original = world(seed)
        m.mj_saveLastXML(path,original)
        xml = ET.parse(path)
        ET.SubElement(xml.find('worldbody/body'),'joint',name='pitch',axis='1 0 0',damping='.1')
        ET.SubElement(xml.find('actuator'),'motor',joint='pitch')
        model = m.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'))
    rng = np.random.default_rng(seed)
    d = m.MjData(model)
    rows = []
    with m.Renderer(model,height=48,width=64) as renderer:
        def view(u):
            m.mj_resetData(model,d)
            d.qpos[:] = pose
            d.ctrl[:] = rotation@u
            m.mj_step(model,d,nstep=9)
            m.mj_forward(model,d)
            renderer.update_scene(d,camera='eye')
            return renderer.render().reshape(4,12,4,16,3).mean((1,3,4)).flatten()/255
        for _ in range(n*2):
            pose = rng.uniform([-.65,-.25],[.65,.25])
            rotation = np.linalg.qr(rng.normal(size=(2,2)))[0]*rng.choice([-1,1],2)
            base = view(np.zeros(2))
            rows.append([np.r_[base,u,view(u)-base] for u in angles(rng)])
    return np.array(rows).reshape(n,2,16,34)


def internal(n):
    from .shared_test import ResponseField,step,load
    t.manual_seed(193)
    net = ResponseField().double()
    opt = t.optim.Adam(net.parameters())
    for record in load(91):
        step(net,opt,record)
    rng = np.random.default_rng(193)
    rows = []
    with t.no_grad():
        w = net.command[0].weight
        initial = w.clone()
        for _ in range(n*2):
            x = t.tensor(rng.uniform(-1,1,12))
            y = t.tensor(rng.normal(size=(4,2)))
            axes = t.linalg.qr(t.randn(32,2,dtype=t.double)).Q*initial.norm()
            def view(u):
                w.copy_(initial+(axes@t.as_tensor(u))[:,None])
                return net(x[:4],y,x[4:]).flatten().numpy()
            base = view(np.zeros(2))
            rows.append([np.r_[base,u,view(u)-base] for u in angles(rng)])
        w.copy_(initial)
    return np.array(rows).reshape(n,2,16,34)


if __name__=='__main__':
    t.set_num_threads(1)
    Path('runs').mkdir(exist_ok=True)
    for name,fn in [('train',lambda:physical(191,256)),('body',lambda:physical(192,64)),
                    ('internal',lambda:internal(64))]:
        data = fn()
        u,y = data[...,16:18],data[...,18:]
        assert np.allclose(np.linalg.norm(u,axis=-1),1)
        pred = u[...,8:,:]@np.linalg.pinv(u[...,:8,:])@y[...,:8,:]
        print(name,data.shape,((pred-y[...,8:,:])**2).sum()/(y[...,8:,:]**2).sum(),flush=True)
        np.save('runs/direction_'+name+'.npy',data)
