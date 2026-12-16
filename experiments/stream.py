"""Random directions, random signs, and a mid-stream reversal. World only."""
import torch as t


def world(seed, n, count, rho, width=8):
    g = t.Generator().manual_seed(seed)
    basis = t.linalg.qr(t.randn(n, width, count, generator=g, dtype=t.double)).Q
    gram = (1-rho)*t.eye(count, dtype=t.double)+rho
    x = t.linalg.cholesky(gram) @ basis.mT
    y = (2*t.randint(2, (n, count), generator=g)-1).double()
    return x, y


if __name__ == "__main__":
    t.set_num_threads(1)
    for k in (2, 4, 8):
        for r in (.6, .8, .95):
            x, y = world(63000, 512, k, r)
            w = t.linalg.pinv(x) @ y[..., None]
            print(k, r, "oracle", float((x @ w-y[..., None]).abs().max()),
                  "zero", float(y.square().mean()), "mixed", int((y.amin(1)!=y.amax(1)).sum()))
