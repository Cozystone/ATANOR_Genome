from .e12c import ActionDual,fit,run,sys


class Mixed(ActionDual):
    switch=True


if __name__=='__main__':
    seed=int(sys.argv[1])
    fit(seed,Mixed,'d')
    run(seed,Mixed,'d')
