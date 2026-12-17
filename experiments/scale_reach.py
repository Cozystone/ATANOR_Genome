import torch as t
from .surface import run, grid
from .scale_eye import Fusion, frames

if __name__ == "__main__":
    for seed in (1, 2):
        net = Fusion()
        net.load_state_dict(t.load(f"runs/scales_{seed}.pt", weights_only=True)[1])
        net.cuda()
        for order in (0, 1):
            for b, q in enumerate(grid()):
                bank = 1000 + 2 * seed + b
                gen = t.Generator(device="cuda").manual_seed(450000 + bank)

                def sensor(f, g):
                    t.cuda.set_rng_state(gen.get_state())
                    x = frames(f.cuda(), t.tensor(g, device="cuda"), True)
                    gen.set_state(t.cuda.get_rng_state())
                    return net(t.nn.functional.avg_pool2d(x, 8)).cpu()

                run(seed, order, b, q, False, n=128, bank=bank - b, sensor=sensor)
