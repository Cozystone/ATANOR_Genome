from .transfer import run,t,Path,sys,json
from .paired import fit,read

if __name__=='__main__':
    t.set_num_threads(1)
    seed = int(sys.argv[1])
    for variant in sys.argv[4:]:
        rows = {h:run(seed,h,sys.argv[2:4],variant) for h in (9,1)}
        rows['paired'] = fit(seed,read(71)[:3],read(72),variant)
        Path(f'runs/{variant}_{seed}.json').write_text(json.dumps(rows,allow_nan=False)+'\n')
