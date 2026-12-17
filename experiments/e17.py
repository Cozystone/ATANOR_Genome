"""Evaluate each next image before fitting. Never load grader keys."""
import json
from pathlib import Path
import sys
import numpy as np
import torch as t
from atcu.stream import Stream


def run(seed,paths):
    t.set_num_threads(1)
    t.manual_seed(seed)
    streams = {}
    rows = []
    for path in paths:
        with np.load(path,allow_pickle=False) as data:
            motors = t.from_numpy(data['cmd']).float()
            frames = t.from_numpy(data['rgb']).permute(0,3,1,2).float()/255
        frames = t.nn.functional.adaptive_avg_pool2d(frames,(6,8)).flatten(1)
        assert len(frames)==len(motors)>1
        if not streams:
            from copy import deepcopy
            net = Stream(frames.size(1),motors.size(1))
            streams = {name:deepcopy(net) for name in ('issued','zero','stale')}
        for net in streams.values():
            net.reset_body()
            net.observe(frames[0])
        total = dict.fromkeys(['copy',*streams],0.)
        for i in range(1,len(frames)):
            commands = dict(issued=motors[i],zero=t.zeros_like(motors[i]),stale=motors[i-1])
            forecasts = {name:net.forecast(commands[name]) for name,net in streams.items()}
            forecasts['copy'] = frames[i-1]
            for name,out in forecasts.items():
                total[name] += (out-frames[i]).square().mean().item()
            for net in streams.values():
                net.observe(frames[i])
        rows.append(dict(n=len(frames)-1,mse={k:v/(len(frames)-1) for k,v in total.items()},
                         passed=all(total['issued']<total[k] for k in ('copy','zero','stale'))))
    return rows


if __name__=='__main__':
    seed = int(sys.argv[1])
    data = run(seed,sys.argv[2:])
    Path('runs').mkdir(exist_ok=True)
    Path(f'runs/e17_{seed}.json').write_text(json.dumps(data,allow_nan=False)+'\n')
