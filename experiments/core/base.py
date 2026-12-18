"""Base form: one state, two reads from it, one rule. See experiments/core_review/README.md.

state    h, updated every tick from the observation (which carries the command really executed last tick)
reads    for a candidate command u, from the same h:
           next   the change of every observed number over the coming tick
           far    the discounted sum of the being's own wholeness change from here on
choice   sample commands, score each by its own reads, take the highest. Noise is added in proportion to the being's
         own running far-read error: it follows its forecast only as far as the forecast has been right
rule     after a life, one pass over the transitions it really executed, in order: next is pulled to what came,
         far to what was really lived. Nothing is stored after that pass. No other target exists.
Designed and declared: GAMMA, CANDIDATES, NOISE, the size, the optimiser, wholeness = 1 - (1 - store)^2.
"""

import numpy as np
import torch
from torch import nn

GAMMA = 0.96          # weight 0.27 at 32 ticks: the stretch in which a command can first change the body
CANDIDATES = 16
NOISE = 1.0           # choice noise, as a multiple of the being's own running far-read error
SCALE = 10.0          # far targets are multiplied by this
AHEAD = 8             # ticks a candidate command is held in imagination
COMMAND = 66          # where the last executed command sits in the observation
CHUNK = 32            # the pass over a life is cut into pieces of this many ticks
WIDTH = 96


def wholeness_change(x, y):
    """Change of 1 - (1 - store)^2 between two observations (store is the second-last number)."""
    return (1 - float(x[-2])) ** 2 - (1 - float(y[-2])) ** 2


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.cell = nn.GRUCell(n, WIDTH)
        self.mix = nn.Linear(WIDTH + 1, 128)
        self.next = nn.Linear(128, n)
        self.far = nn.Linear(128, 1)

    def read(self, h, u):
        z = torch.tanh(self.mix(torch.cat((h, u), -1)))
        return self.next(z), self.far(z).squeeze(-1)


class Core:
    def __init__(self, seed, n=69, mode="own", plan="far"):
        torch.manual_seed(seed)
        self.net = Net(n)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.rng = np.random.default_rng([seed, 1])
        self.var = np.ones(n)             # running size of each observed change, to weigh the next read
        self.mode = mode                  # own | shuffle (scores dealt to other candidates) | random
        self.plan = plan                  # far: rank by the far read of (h, u). imagine: roll the next read ahead
        self.blind = False                # imagine with the next read replaced by "nothing changes" (control)
        self.learn = True
        self.use_next = True              # False: the next read gets no error (ablation)
        self.lives = 0
        self.err = 1.0                    # running squared error of its own far read
        self.begin()

    def begin(self):
        self.h = torch.zeros(1, WIDTH)
        self.xs, self.us, self.ys = [], [], []

    @torch.no_grad()
    def decide(self, x):
        self.h = self.net.cell(torch.as_tensor(x[None], dtype=torch.float32), self.h)
        u = self.rng.uniform(-1, 1, CANDIDATES)
        if self.mode == "random":
            return float(u[0])
        ut = torch.as_tensor(u[:, None], dtype=torch.float32)
        if self.plan == "far":
            _, far = self.net.read(self.h.expand(CANDIDATES, -1), ut)
            q = far.numpy().astype(float)
        else:
            q = self.imagine(x, ut)
        if self.mode == "shuffle":
            q = np.roll(q, CANDIDATES // 2)
        return float(u[int(np.argmax(q + NOISE * self.err ** 0.5 * self.rng.gumbel(size=CANDIDATES)))])

    def imagine(self, x, ut):
        """Hold each candidate command for AHEAD ticks in its own forecast; score = the wholeness change it foresees
        on the way plus the far read where it ends. Both reads come from the same state and nothing else is used."""
        h = self.h.expand(CANDIDATES, -1)
        z = torch.as_tensor(x[None], dtype=torch.float32).repeat(CANDIDATES, 1)
        total = torch.zeros(CANDIDATES)
        for k in range(AHEAD):
            step, _ = self.net.read(h, ut)
            if self.blind:
                step = torch.zeros_like(step)
            new = z + step
            new[:, COMMAND] = ut[:, 0]                       # its own command: known, not forecast
            total += GAMMA ** k * ((1 - z[:, -2]) ** 2 - (1 - new[:, -2]) ** 2)
            z = new
            h = self.net.cell(z, h)
        _, far = self.net.read(h, ut)
        return (SCALE * total + GAMMA ** AHEAD * far).numpy().astype(float)

    def observe_result(self, x, u, y):
        if self.learn:
            self.xs.append(x), self.us.append(u), self.ys.append(y)

    def end(self):
        """One pass over the life just lived, then it is dropped."""
        self.lives += 1
        if not self.learn or len(self.xs) < 2:
            return None
        x, y = np.array(self.xs, np.float32), np.array(self.ys, np.float32)
        u = np.array(self.us, np.float32)[:, None]
        w = np.array([wholeness_change(a, b) for a, b in zip(x, y)])
        g = np.zeros(len(w))
        run = 0.0
        for t in range(len(w) - 1, -1, -1):          # what was really lived from each tick on
            run = w[t] + GAMMA * run
            g[t] = run
        d = y - x
        self.var += 0.01 * ((d * d).mean(0) - self.var)
        h, e = torch.zeros(1, WIDTH), None
        scale = torch.as_tensor(self.var + 1e-6, dtype=torch.float32)
        for a in range(0, len(x), CHUNK):                    # in order, each transition once
            hs = []
            for t in range(a, min(a + CHUNK, len(x))):
                h = self.net.cell(torch.as_tensor(x[t:t + 1]), h)
                hs.append(h)
            b = a + len(hs)
            nxt, far = self.net.read(torch.cat(hs), torch.as_tensor(u[a:b]))
            e_next = (((nxt - torch.as_tensor(d[a:b])) ** 2) / scale).mean()
            e_far = ((far - torch.as_tensor(SCALE * g[a:b], dtype=torch.float32)) ** 2).mean()
            loss = e_far + (e_next if self.use_next else 0.0)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
            self.err += 0.01 * (float(e_far.detach()) - self.err)
            h = h.detach()
        self.xs, self.us, self.ys = [], [], []
        return float(e_next.detach()), float(e_far.detach())

    def save(self, path):
        torch.save(dict(net=self.net.state_dict(), opt=self.opt.state_dict(), var=self.var, lives=self.lives, err=self.err,
                        rng=self.rng.bit_generator.state), path)

    def load(self, path):
        s = torch.load(path, weights_only=False)
        self.net.load_state_dict(s["net"])
        self.opt.load_state_dict(s["opt"])
        self.var, self.lives, self.err = s["var"], s["lives"], s.get("err", 1.0)
        self.rng.bit_generator.state = s["rng"]
        return self
