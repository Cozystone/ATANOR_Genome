from .e13c import fit,Contrast,t,sys,run


if __name__=='__main__':
    seed=int(sys.argv[1])
    mode=sys.argv[2]
    if mode=='replicate':
        net=fit(seed,tag='d')
    else:
        net=Contrast()
        net.load_state_dict(t.load(f'runs/e13d_{seed}.pt',weights_only=True))
    run(seed,net,'live' if mode=='live' else 'audit',live=mode=='live',audit=True)
