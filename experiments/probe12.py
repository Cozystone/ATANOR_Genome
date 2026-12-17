"""Post-hoc write-strength diagnostic, not an alternative trained model."""
import json
from pathlib import Path
from .e12f import Contrast,nn,t,sys
from .e12 import Trial


class Constant(nn.Module):
    def __init__(self,rms):
        super().__init__()
        self.logit=t.log(t.expm1(rms))

    def forward(self,z):
        return self.logit.expand(*z.shape[:-1],1)


@t.no_grad()
def probe(seed):
    results=[]
    for opposite in (False,True):
        net=Contrast()
        net.load_state_dict(t.load(f'runs/e12f_{seed}.pt',weights_only=True))
        record=[]
        def capture(module,args,out):
            record.append(nn.functional.softplus(out).item())
        hook=net.write.register_forward_hook(capture)
        body=Trial(seed,net,opposite)
        body.stream('new',True)
        body.stream('steady',True)
        hook.remove()
        rms=t.tensor(record).square().mean().sqrt()
        assert len(record)==3072
        net.write=Constant(rms)
        body=Trial(seed,net,opposite)
        growth=body.stream('new',True)
        body.stream('steady',True)
        body.clear()
        results.append(dict(rms=rms.item(),growth=growth,kept=body.stream('new')))
    Path(f'runs/e12uniform_{seed}.json').write_text(json.dumps(results,allow_nan=False)+'\n')


if __name__=='__main__':
    probe(int(sys.argv[1]))
