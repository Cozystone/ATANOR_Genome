"""Reevaluate registered baselines using archived learned coefficients."""
import sys
from pathlib import Path
import json
import torch as t
from .e03c import assess
from .e03d import Damped
from atcu.metric import MetricRule

if __name__ == "__main__":
    t.set_num_threads(1)
    root = Path(sys.argv[1])
    seeds = {r["seed"]:r["power"] for r in json.loads((root/"e03/direction.json").read_text())}
    for variant, test_seed in (("nodamping", 63501), ("sum", 63601)):
        rows = []
        for seed, power in seeds.items():
            if variant == "nodamping":
                m = MetricRule()
                with t.no_grad():
                    m.power.fill_(power)
                rules = [m]
            else:
                report = json.loads((root/f"e03d_{seed}.json").read_text())
                rules = [Damped(power), Damped(power)]
                with t.no_grad():
                    rules[1].root.fill_(report[-1]["ridge"]**.5)
            for m in rules:
                for jitter in (0.,.01,.03):
                    history = assess(m,jitter,test_seed)
                    passed = all(max(a,b)<=.10 and acc>=.95 for _,a,b,acc in history)
                    rows.append(dict(seed=seed,power=power,jitter=jitter,history=history,passed=passed,
                                     ridge=m.root.item()**2 if variant=="sum" else 0))
        Path("runs").mkdir(exist_ok=True)
        (Path("runs")/f"e03_{variant}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
