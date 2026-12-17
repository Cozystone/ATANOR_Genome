"""Post-hoc check: old skill levels before stress on the audit seeds."""
from .e13 import Trial,Contrast,t,sys,json,Path


class Identity(Contrast):
    def predict(self,state,z,q):
        return q


@t.no_grad()
def before(seed):
    net=Contrast()
    net.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    b=Trial(seed,net,False)
    scores={'old':b.old_read(seed)}
    for name in ('steady','switch'):
        scores[name]=Trial(seed,net,False).stream(name)
    prior=Contrast()
    prior.load_state_dict(t.load(f'runs/e12f_{seed}.pt',weights_only=True))
    scores['before_meta']=Trial(seed,prior,False).stream('switch')
    scores['e11']=Trial(seed,Identity(),False).stream('switch')
    Path(f'runs/pre13_{seed}.json').write_text(json.dumps(scores,allow_nan=False)+'\n')


if __name__=='__main__':
    before(int(sys.argv[1]))
