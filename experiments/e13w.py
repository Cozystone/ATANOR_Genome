from .e13v import Expanded,Quadratic,t,run,sys


class Matched(Expanded):
    batch_ticks=128*9


if __name__=='__main__':
    seed=int(sys.argv[1])
    net=Matched()
    net.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    net.key=Quadratic(net.key)
    run(seed,net,'w')
