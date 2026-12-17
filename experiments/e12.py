"""Matched law acquisition, interference, and read-only tests."""
import json
from pathlib import Path
from .grow12 import parents,Synapse,Materials,t,input_row,sys
from .e11 import choose,observe,old,strict,whole,plan


class Readout:
    def __init__(self,c,layer,state):
        self.c,self.layer,self.state=c,layer,state

    def predict(self,x,p,prior):
        q=self.c.predict(x,p,prior)
        z=self.layer.encode(x,t.zeros_like(x[...,:12]),p,q)
        return self.layer.predict(self.state,z,q)

    def __call__(self,*args):
        return self.c(*args)


class Trial:
    def __init__(self,seed,layer,opposite):
        self.base,self.ctx=parents(seed)
        self.layer=layer
        self.w=Materials(seed,1,1300000)
        self.w.sample(4,opposite)
        self.state=layer.blank()
        self.clear()

    def clear(self):
        self.h=None
        self.k=t.zeros(1,1,32)
        self.last=t.zeros(1,dtype=t.long)

    def stream(self,kind,write=False,update=None):
        w=self.w
        schedule=plan(1)
        rows=[]
        for i in range(len(schedule) if kind=='switch' else 512):
            w.arrive()
            if kind!='new':
                w.texture.zero_()
                w.reverse=schedule[i] if kind=='switch' else False
            for j in range(3):
                x=input_row(w.sense(j),self.last)
                p,self.h=self.base(x[:,None],self.h)
                q=self.ctx.predict(x[:,None],p,self.k.transpose(0,1))
                skin=w.skin()[:,None]
                if hasattr(update,'condition'):
                    update.condition(self.k,skin,self.state)
                z=self.layer.encode(x[:,None],skin,p,q)
                pred=self.layer.predict(self.state,z,q)
                self.last=(pred[:,0,:,0]+.97*pred[:,0,:,1]).argmax(1)
                y=w.act(j,self.last)
                self.k=observe(self.ctx,x,p,self.last,y,self.k)
                if write:
                    self.state=self.layer.change(self.state,z,p,self.last[:,None],y[:,None])
                if update is not None:
                    update(x,self.last,y)
            rows.append(t.stack((w.visible,w.clear,w.hit,w.x==w.food,whole(w.store),w.index),1))
        v,c,d,e,b,idx=t.cat(rows).T
        m=(v==0)&(c==1)
        return dict(n=int(m.sum()),meal=e[m].mean().item(),late=e[256:][m[256:]].mean().item(),
                    whole=b.mean().item(),hit=d[m].mean().item(),
                    skip=max(d[(v==1)&(c==1)].mean().item(),d[(v==0)&(c==0)].mean().item()),
                    items=[(int((m&(idx==j)).sum()),int(e[m&(idx==j)].sum())) for j in range(4)])

    def old_read(self,seed):
        c=Readout(self.ctx,self.layer,self.state)
        r={mode:old(self.base,c,seed,mode) for mode in ('normal','swap','snack')}
        r['floor']=.79
        return strict(r)


@t.no_grad()
def run(seed,cls=Synapse,tag='a'):
    layer=cls()
    layer.load_state_dict(t.load(f'runs/e12{tag}_{seed}.pt',weights_only=True))
    lives=[Trial(seed,layer,i) for i in (False,True)]
    results=[]
    for life in lives:
        r=dict(growth=life.stream('new',True))
        r['delay']=life.stream('steady',True)
        life.clear()
        results.append(r)
    for i,(life,r) in enumerate(zip(lives,results)):
        for name,state in [('kept',life.state),('blank',layer.blank()),('other',lives[1-i].state)]:
            branch=deepcopy(life)
            branch.state=state
            r[name]=branch.stream('new')
        for name in ('steady','switch'):
            r[name]=deepcopy(life).stream(name)
        r['old']=life.old_read(seed)
        n=r['kept']
        r['gates']=dict(acquire=r['growth']['late']>=.75,retain=n['meal']>=.8,
                        causal=n['meal']-max(r['blank']['meal'],r['other']['meal'])>=.2,
                        action=n['whole']>=.79 and n['hit']>=.8 and n['skip']<=.2,
                        old=all(r['old'].values()),steady=r['steady']['meal']>=.85,
                        switch=r['switch']['meal']>=.8)
        print(seed,i,n['meal'],r['gates'],flush=True)
    Path(f'runs/e12{tag}_{seed}.json').write_text(json.dumps(results,allow_nan=False)+'\n')


from copy import deepcopy
if __name__=='__main__':
    run(int(sys.argv[1]))
