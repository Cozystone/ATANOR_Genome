from .e13 import Contrast,t,sys,run


if __name__=='__main__':
    seed=int(sys.argv[1])
    net=Contrast()
    net.load_state_dict(t.load(f'runs/e13f_{seed}.pt',weights_only=True))
    run(seed,net,'flive',live=True,audit=True)
