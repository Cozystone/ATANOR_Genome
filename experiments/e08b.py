from .e08 import train,evaluate,save

if __name__=="__main__":
    import sys
    seed=int(sys.argv[1])
    for tag,align in (("e08b",True),("e08b_base",False)):
        save(tag,evaluate(*train(seed,align=align)))
