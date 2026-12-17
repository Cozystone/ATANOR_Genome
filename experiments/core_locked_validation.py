"""Locked d9657be validation. Run from repository root with python -m experiments.core_locked_validation."""
import contextlib
import io
import json
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import torch as t
from atcu.core_v1 import Core
from experiments import core_compare as train, core_orthogonal as bench
from experiments.core_life import fresh

SEEDS = list(range(186452701, 186452713))
KINDS = ('full', 'ablate', 'gru', 'mlp')
BASE = 'd9657be'
FACTORY = train.model
LAW = bench.law


class Ablation(Core):
    """Drop only the skew plane coupling, keeping the command-conditioned w term."""
    def features(self, x, u):
        h = self.sense(x).unsqueeze(1).expand(-1, u.size(1), -1)
        _, _, w = self.motor(u.unsqueeze(-1)).chunk(3, -1)
        return h - 2*(h*w).sum(-1, keepdim=True)*w/(1+(w*w).sum(-1, keepdim=True))


def factory(k):
    if k == 'ablate':
        return Ablation()
    return FACTORY('atcu' if k == 'full' else k)


def stress(rotated):
    def scaled(x, u, degrees):
        # The existing multi evaluator uses 60 and 120 as its middle two phases.
        return LAW(x, u, degrees if rotated else 0)*{0:1., 60:2., 120:.5}[degrees]
    return scaled


def run(job):
    k, seed = job
    t.set_num_threads(1)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp, patch.object(train,'model',factory), patch.object(bench,'model',factory):
        try:
            os.chdir(tmp)
            Path('runs').mkdir()
            # 'full' bypasses only the comparison with a pre-existing development checkpoint.
            with contextlib.redirect_stdout(io.StringIO()):
                preparation = train.prepare(job)
            ref = {p:fresh(seed,False,p,lambda:factory(k)) for p in 'ABR'}
            out = dict(ref=ref,preparation=preparation)
            Path('life.json').write_text(json.dumps({str(job):dict(ref=ref)}))
            with patch.object(bench,'ROOT',Path(tmp)):
                for on in (False,True):
                    row = bench.worker((k,seed,on))
                    if k != 'ablate':
                        for name,rotated in [('scale',False),('mixed',True)]:
                            with patch.object(bench,'law',stress(rotated)), t.no_grad():
                                row[name] = bench.multi(k,seed,on)
                    out['on' if on else 'off'] = row
            return out
        finally:
            os.chdir(cwd)


if __name__ == '__main__':
    subprocess.run(['git','diff','--exit-code',BASE,'--','atcu','experiments/core_compare.py',
                    'experiments/core_gate.py','experiments/core_life.py','experiments/core_world.py',
                    'experiments/core_update.py','experiments/core_orthogonal.py'],check=True)
    jobs = [(k,s) for s in SEEDS for k in KINDS]
    data = dict(base=BASE,seeds=SEEDS,torch=str(t.__version__),
                columns=['keep','transfer','return','boundary_error','p95_ms','mse','pass'],
                rows={k:{} for k in KINDS})
    with ProcessPoolExecutor(8) as pool:
        for (k,s),r in zip(jobs,pool.map(run,jobs)):
            data['rows'][k][s]=r
            print(k,s,'complete',flush=True)
    (bench.ROOT/'locked_validation.json').write_text(json.dumps(data,indent=2,allow_nan=False))

