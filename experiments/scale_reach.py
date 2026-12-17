import torch as t
import sys
from .surface import run, grid
from .scale_eye import Fusion, frames

if __name__ == "__main__":
    for seed in (1, 2):
        net = Fusion()
        net.load_state_dict(t.load(f"runs/scales_{seed}.pt", weights_only=True)[1])
        net.cuda()
        for order in (0, 1):
            for b, q in enumerate(grid()):
                bank = (2000 if "--fresh" in sys.argv else 1000) + 2 * seed + b
                gen = t.Generator(device="cuda").manual_seed(450000 + bank)

                extra = t.Generator(device="cuda").manual_seed(550000 + bank)

                def sensor(f, g, i):
                    t.cuda.set_rng_state(gen.get_state())
                    x = frames(f.cuda(), t.tensor(g, device="cuda"), True)
                    gen.set_state(t.cuda.get_rng_state())
                    key = net(t.nn.functional.avg_pool2d(x, 8))
                    if "--views" in sys.argv or "--cross" in sys.argv:
                        single = key.clone()
                        t.cuda.set_rng_state(extra.get_state())
                        for _ in range(2):
                            y = frames(f.cuda(), t.tensor(g, device="cuda"), True)
                            key += net(t.nn.functional.avg_pool2d(y, 8))
                        extra.set_state(t.cuda.get_rng_state())
                        key = t.nn.functional.normalize(key)
                        if "--cross" in sys.argv and (i == 32) == (
                            "--views" in sys.argv
                        ):
                            key = single
                    return key.cpu()

                run(
                    seed,
                    order,
                    b,
                    q,
                    False,
                    n=128,
                    bank=bank - b,
                    sensor=sensor,
                    paired="--paired" in sys.argv,
                )
