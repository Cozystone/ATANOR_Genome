from .e13 import Contrast,t,sys,run


@t.no_grad()
def compete(net):
    w=net.key.weight
    amplified=w*w.square().sum(0)
    w.copy_(amplified*(w.norm()/amplified.norm()))
    return net


if __name__=='__main__':
    seed=int(sys.argv[1])
    net=Contrast()
    net.load_state_dict(t.load(f'runs/e13c_{seed}.pt',weights_only=True))
    run(seed,compete(net),'e')
