"""Supplementary transfer tests using the H update."""
import math
from .e13 import t,Contrast,sys,run,field,updater,Path,json
from .e13x import body
from .field13 import Field
from .e13g import FoldedContrast


class Changing(Field):
    def skin(self):
        phase=self.clock
        self.clock+=1
        gain=1+.5*math.sin(2*math.pi*phase/97)
        sigma=.02+.01*math.cos(2*math.pi*phase/61)
        return gain*self.texture+sigma*t.randn(self.n,12,generator=self.g)


class Adapted(Changing):
    energy=0.
    count=0

    def skin(self):
        z=super().skin()
        power=z.square().sum()
        self.count+=1
        self.energy=self.energy+power
        return t.nn.functional.normalize(z,dim=-1)*(self.energy/self.count).sqrt()


def moving(seed,net,o,read,adapt=False):
    b=field(seed,net,o,read)
    b.w.__class__=Adapted if adapt else Changing
    b.w.clock=1536 if read else 0
    return b


@t.no_grad()
def assess(seed,net,mode):
    build=body if mode=='cross' else moving
    if mode=='adapt':
        build=lambda seed,net,o,read: moving(seed,net,o,read,True)
    pair=[build(seed,net,o,False) for o in (False,True)]
    out=[]
    for b in pair:
        u=updater(seed,b,'composite')
        out.append(dict(growth=b.stream('new',True,u),updates=u.step-4000))
    for i,r in enumerate(out):
        for name,state in [('kept',pair[i].state),('blank',net.blank()),('opposite',pair[1-i].state)]:
            x=build(seed,net,bool(i),True)
            x.state=state
            x.base=pair[i].base
            r[name]=x.stream('new')
        v=r['kept']
        r['transfer']=v['meal']>=.8 and v['hit']>=.8 and v['skip']<=.2 and v['whole']>=.79 and v['meal']>=.2+max(r[k]['meal'] for k in ('blank','opposite'))
        if mode=='adapt':
            bare=build(seed,net,bool(i),True)
            bare.base=pair[i].base
            bare.state=pair[i].state
            r['steady']=bare.stream('steady')
    Path(f'runs/e13{mode}_{seed}.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    seed=int(sys.argv[1])
    mode=sys.argv[2]
    net=FoldedContrast() if mode=='fold' else Contrast()
    net.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    if mode=='fold':
        run(seed,net,mode,live='composite',audit=True)
    else:
        assess(seed,net,mode)
