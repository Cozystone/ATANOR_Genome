import torch as t
from torch import nn
from .scale_eye import frames
from .free_reach import scene


class Strip(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.LayerNorm((1, 16, 16), elementwise_affine=False),
            nn.Conv2d(1, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 16)),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 17),
        )


if __name__ == "__main__":
    t.manual_seed(831909)
    model = Strip().cuda()
    opt = t.optim.Adam(model.parameters())
    for i in range(2000):
        f = t.nn.functional.normalize(t.randn(256, 16, device="cuda"))
        g = t.rand(256, device="cuda") * 2 - 1
        x = t.nn.functional.avg_pool2d(frames(f, g, False), 8)
        y = scene(g.cpu().numpy())[:, 0, :17].cuda()
        loss = (model(x) - y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 500 == 0:
            print(i, loss.item(), flush=True)
    t.save(model.cpu().state_dict(), "runs/strip.pt")
