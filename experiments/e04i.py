"""Run one complete paired seed, writing each arm independently."""
import json
from pathlib import Path
import sys
from .e04f import replication


if __name__ == "__main__":
    seed = int(sys.argv[1])
    Path("runs").mkdir(exist_ok=True)
    for arm in ("folded", "base", "learned"):
        for world in ("mixed", "reversible"):
            rows = [replication(seed, order, arm, mixed=world=="mixed")
                    for order in (False, True)]
            path = Path(f"runs/e04i_{arm}_{world}_{seed}.json")
            path.write_text(json.dumps(rows, allow_nan=False)+"\n")
            print(path, flush=True)
