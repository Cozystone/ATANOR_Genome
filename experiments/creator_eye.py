"""Load only the pinned public Creator eye. No trained preference or relief."""

import hashlib, subprocess, sys
import torch as t
from .eye import Eye
from .surface import stream
from .motifs_test import Feedback


def retina(repo):
    src = subprocess.check_output(
        [
            "git",
            "-C",
            repo,
            "show",
            "cc49e27002ec2cd69a2b1bb1e25443a03e0b8aea:atanor_os/emerge/eye_gpu.py",
        ]
    )
    if (
        hashlib.sha256(src).hexdigest()
        != "f34dc9057fa078b973aa7ed8c7d4110bbaa199d47c93aa8b37adfd51726c5f3b"
    ):
        raise ValueError("unexpected retina version")
    mod = {}
    exec(compile(src, "creator_eye_gpu.py", "exec"), mod)
    return mod["RetinaGPU"]


@t.no_grad()
def run(cls, seed, n=64):
    eye = Eye(True)
    eye.load_state_dict(t.load(f"runs/standard_{seed}.pt", weights_only=True))
    eye.cuda()
    t.manual_seed(912050 + seed)
    r = cls(n, 192, 192)
    r.attend = False
    states = [Feedback(n), Feedback(n)]
    hits = [0, 0]
    j = t.arange(48 * 48, device="cuda")
    boundary = None
    for i, f, s, g in stream(600 + seed, n):
        if i == 32:
            if "--center" in sys.argv:
                r.reset(t.arange(n, device="cuda"))
            else:
                if boundary is None:
                    boundary = (r.cx, r.cy, r.prev)
                r.cx, r.cy, r.prev = boundary
        u = lambda: t.rand(n, 1, device="cuda")
        a = 0.25 + 0.45 * u() + 0.01 * t.randn(n, 192**2, device="cuda")
        idx = (
            ((145 * u()).long() + j // 48) * 192
            + ((t.tensor(g, device="cuda")[:, None] + 1) * 72).round().long()
            + j % 48
        )
        a.scatter_add_(
            1, idx, (0.45 + 0.2 * u()) * f.cuda()[:, (j // 576) * 4 + j % 48 // 12]
        )
        z = r.look(a.view(n, 192, 192, 1).expand(-1, -1, -1, 3).clamp(0, 1) * 255)
        features = eye(z[:, :15:3].reshape(n * 5, 1, 16, 16)).view(n, 5, 16).cpu()
        for k, h in enumerate(
            [features[:, -1], t.nn.functional.normalize(features.mean(1))]
        ):
            p = states[k].read(h)
            if i == 32:
                hits[k] += int((p[:, 0].numpy() * s > 0).sum())
            else:
                states[k].update(h, p, t.stack([t.ones(n), t.tensor(s)], 1))
    print(seed, *hits, 4 * n, flush=True)


if __name__ == "__main__":
    cls = retina(sys.argv[1])
    for seed in range(1, 7):
        run(cls, seed)


class CreatorCamera:
    """One persistent retina per batch of RGB cameras. No reward feedback."""

    def __init__(self, repo, batch, height, width, device="cpu"):
        self.shape = (batch, height, width, 3)
        self.sensor = retina(repo)(batch, height, width, device=device)
        self.sensor.attend = False

    @t.no_grad()
    def __call__(self, rgb):
        frame = t.as_tensor(rgb, device=self.sensor.cx.device)
        if tuple(frame.shape) != self.shape or frame.dtype != t.uint8:
            raise ValueError(f"expected uint8 RGB {self.shape}")
        return self.sensor.look(frame.float())

    def reset(self, indices):
        self.sensor.reset(
            t.as_tensor(indices, device=self.sensor.cx.device, dtype=t.long)
        )
