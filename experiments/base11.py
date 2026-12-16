from .e10 import run,t,Path
import sys

if __name__=='__main__':
    Path('runs').mkdir(exist_ok=True)
    for arg in sys.argv[1:]:
        f,s,o,w,h,a=run(int(arg),True,True,True)
        t.save((f,s,o,w,h,a),f'runs/base_{arg}.pt')
