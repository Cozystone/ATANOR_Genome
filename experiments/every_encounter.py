"""One observation budget, four independent histories."""
import json
import numpy as np
import torch as t
from .selective import Reader,features,eye,view
from .surface import stream
from .motifs_test import Feedback,Moments
from .temporal import Motor,restore_all,LIVE,grid,scene,reach

def read(reader,keys,mem,mom,mask):
 scale=mom.modal(t.ones_like(keys[:,0,:1]))
 weights=reader.weight(features(keys,mem,scale)).softmax(1)
 return t.where(mask,(weights*keys).sum(1),keys[:,0])

@t.no_grad()
def evaluate(seed,order,b,q,n=128):
 models=restore_all(seed,order)
 motor=Motor()
 motor.load_state_dict(t.load(LIVE.parent/f'motifs_{seed}_{order}.pt',weights_only=True))
 net=eye(seed)
 reader=Reader()
 reader.load_state_dict(t.load(f'runs/reader_{seed}.pt',weights_only=True))
 bank=6000+2*seed+b
 t.manual_seed(490000+bank)
 mem,mom=Feedback(4*n),Moments(4*n)
 rows=[]
 for tick,(_,f,s,g) in enumerate(stream(bank,n,48)):
  h=models[0].core(scene(g)[:,:1])[1][0].repeat(4,1)
  first=view(net,f,g,True).repeat(4,1)
  scale=mom.modal(t.ones(4*n,1))
  ask=reader.choose(features(first[:,None],mem,scale)[:n,0])
  masks=t.cat([ask,ask.roll(1,0),t.zeros_like(ask),t.ones_like(ask)])
  second=view(net,f,g,True).repeat(4,1)
  key=read(reader,t.stack([first,second],1),mem,mom,masks)
  p=mem.read(key)
  u=motor.choose(h,mom.modal(p))
  ok,c,_,x=reach(*models,t.zeros(n*4,16),np.tile(g,4),np.tile(s,4),q,u)
  if seed==1:LIVE.write_text(json.dumps([float(s[0]*[5,7.5][b]),g[0],c[0].tolist(),0]))
  mem.update(key,p,x[:,0],True)
  mom.update(x[:,0])
  far=abs(g)>.55
  hits=ok.reshape(4,n)
  rows.append([int(far.sum()),int(ask.sum()),*hits.sum(1).tolist(),*hits[:,far].sum(1).tolist()])
 print(json.dumps(dict(seed=seed,order=order,body=b,n=n,rows=rows)),flush=True)

if __name__=='__main__':
 for seed in (1,2):
  for order in (0,1):
   for b,q in enumerate(grid()):evaluate(seed,order,b,q)
