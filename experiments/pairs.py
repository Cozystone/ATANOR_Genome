"""E02. A stream of similar sensory inputs with a changing scalar consequence."""
import torch as t
from torch.nn.functional import normalize


def stream(seed, n, similarity):
    g = t.Generator().manual_seed(seed)
    u, v = t.randn(2, n, 8, generator=g)
    a = normalize(u)
    side = normalize(v - (v * a).sum(-1, keepdim=True) * a)
    b = similarity * a + (1 - similarity**2)**0.5 * side
    signs = (2 * t.randint(2, (2, n), generator=g) - 1).float()
    # A, B, A, B, then a reversal for A only. Labels are evaluator-only.
    indices = [0, 1, 0, 1, 0, 1, 0, 1]
    x = t.stack([a if i == 0 else b for i in indices])
    y = t.stack([-signs[i] if i == 0 and k >= 4 else signs[i]
                 for k, i in enumerate(indices)])
    return x, y


if __name__ == "__main__":
    for rho in (.6, .8, .95):
        x, y = stream(62000, 4096, rho)
        # Oracle uses only the first two inputs and their observed outcomes.
        w = t.linalg.lstsq(x[:2].transpose(0, 1).double(), y[:2].T.double()).solution
        error = (x[:2].double() * w).sum(-1) - y[:2]
        print(rho, "oracle max error", error.abs().max().item(),
              "zero MSE", y.square().mean().item(),
              "opposing", int((y[0] != y[1]).sum()))
