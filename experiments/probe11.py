"""Timing control and one-outcome intervention. Evaluation only."""
import sys
from .e11 import play,choose,observe,load,t,input_row,whole,Path,json
from .e11f import Context


@t.no_grad()
def paired(seed,c):
    _,s,_,w,h,a=load(seed)
    k=t.zeros(1,1,32)
    scores=[]
    branches=[]
    delayed=[]
    for _ in range(599):
        w.arrive()
        for j in range(3):
            x=input_row(w.sense(j),a)
            a,h,p=choose(s,c,x,h,k)
            before=w.store
            y=w.act(j,a)
            if j==2 and w.clear and not w.visible and w.hit:
                # Same command, predictions, body and input up to contact.
                # Substitute only the experienced change for the residual.
                if branches:
                    changes=[]
                    for alt in branches:
                        q=c.predict(x[:,None],p,alt.transpose(0,1))
                        changes.append(int((q[:,0,:,0]+.97*q[:,0,:,1]).argmax(1)==a))
                    delayed.append(changes)
                branches=[]
                choices=[]
                for intake in (0.,.5):
                    feedback=whole(before*.5+intake)-whole(before)
                    alt=observe(c,x,p,a,feedback,k)
                    branches.append(alt)
                    # Re-read the identical pre-outcome decision, not a rollout.
                    q=c.predict(x[:,None],p,alt.transpose(0,1))
                    choices.append(int((q[:,0,:,0]+.97*q[:,0,:,1]).argmax(1)==a))
                scores.append(choices)
            else:
                branches=[observe(c,x,p,a,y,b) for b in branches]
            k=observe(c,x,p,a,y,k)
    miss,meal=t.tensor(scores).T
    dm,df=t.tensor(delayed).T
    return dict(n=len(scores),delayed=(df>dm).float().mean().item(),stay_miss=miss.float().mean().item(),
                stay_meal=meal.float().mean().item(),paired=(meal>miss).float().mean().item())


if __name__=='__main__':
    for arg in sys.argv[1:]:
        seed=int(arg)
        c=Context()
        c.load_state_dict(t.load(f'runs/e11f_{seed}.pt',weights_only=True))
        r=dict(seed=seed,paired=paired(seed,c))
        lengths=(131,97,121,153,97)
        r['lengths']=lengths
        r['shifted']=play(seed,c,'shifted',lengths)
        Path(f'runs/e11probe_{seed}.json').write_text(json.dumps(r,allow_nan=False)+'\n')
