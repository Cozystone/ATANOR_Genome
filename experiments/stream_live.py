"""Continue one learner on the real stream, without the assay targets."""

from pathlib import Path
import json, time, sys
import numpy as np
from .contact_stream import run
from .contact_learner import Learner
from .contact_world.world import ContactWorld, MODEL


def load(path):
    m = Learner(0, True, "metric")
    with np.load(path, allow_pickle=False) as p:
        for key in ("p", "w", "quad", "energy", "fast"):
            setattr(m, key, p[key])
        m.n = int(p["n"])
        m.rng.bit_generator.state = json.loads(str(p["rng"]))
    return m


def save(m, path):
    with open(path, "xb") as f:
        np.savez(
            f,
            w=m.w,
            p=m.p,
            n=m.n,
            quad=m.quad,
            energy=m.energy,
            fast=m.fast,
            rng=json.dumps(m.rng.bit_generator.state),
        )


def live(path, start, count, view):
    m = load(path)
    w = ContactWorld()
    viewer = None
    if view:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(
            MODEL, w.data, show_left_ui=False, show_right_ui=False
        )
        viewer.cam.distance = 3.8
        viewer.cam.elevation = -65

    def decide(x):
        if viewer:
            if not viewer.is_running():
                raise StopIteration
            viewer.sync()
            time.sleep(0.05)
        return m.decide(x)

    try:
        for s in range(start, start + count):
            ticks = run(w, s, decide, m.update)
            print(s, ticks, m.n, flush=True)
    except StopIteration:
        pass
    finally:
        if viewer:
            viewer.close()
    out = Path("runs") / f"life_{start}_{m.n}_{time.time_ns()}.npz"
    save(m, out)
    print(out, flush=True)


if __name__ == "__main__":
    live(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "--view" in sys.argv)
