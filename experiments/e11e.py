from .e11d import Feedback,sys,fit,load,run


class Mixed(Feedback):
    mixed=True


if __name__=='__main__':
    seed=int(sys.argv[1])
    fit(seed,load(seed)[1],Mixed,'e')
    run(seed,'e',Mixed)
