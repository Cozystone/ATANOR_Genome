from .e08 import train,evaluate,save,t
from atcu.agent import EventAgent


@t.no_grad()
def near(m,f):
    p=f.starts(True).repeat_interleave(512,0)
    h=m.encode(f.sense(p,t.Generator().manual_seed(f.seed+150000)))
    return m.body(h)[:,0].reshape(4,-1).mean(1).tolist()


if __name__=="__main__":
    import sys
    m,f=train(int(sys.argv[1]),EventAgent)
    r=evaluate(m,f)
    r["near"]=near(m,f)
    save("e08c",r)
