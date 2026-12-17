"""Causal continuous-command observer. One session per body, no action output."""
import torch as t
from torch import nn
from .cell import transition


class Stream(nn.Module):
    def __init__(self, pixels, motors, width=32):
        super().__init__()
        self.pixels, self.motors = pixels, motors
        self.sense = nn.Linear(2*pixels, width)
        self.motor = nn.Linear(motors, 3*width)
        self.read = nn.Linear(width, pixels, bias=False)
        nn.init.zeros_(self.read.weight)
        self.register_buffer("inverse", t.eye(width,dtype=t.double))
        self.register_buffer("fast", t.zeros(width,pixels,dtype=t.double))
        self.optimizer = t.optim.Adam(self.parameters())
        self.reset_body()

    def reset_body(self):
        self.last = self.velocity = self.pending = self.h = None

    def forecast(self, command):
        if self.last is None or self.pending is not None:
            raise RuntimeError("observe one frame before each forecast")
        if command.shape != (self.motors,) or not t.isfinite(command).all():
            raise ValueError("invalid motor sample")
        u,v,w = self.motor(command).chunk(3)
        z = self.sense(t.cat((self.last,self.velocity))).tanh()
        if self.h is not None:
            z = (z+self.h).tanh()
        key = transition(z,u,v,w)
        pred = self.last+self.read(key)+key@self.fast.float()
        self.pending = key,pred
        return pred.detach().clone()

    def observe(self, frame):
        if frame.shape != (self.pixels,) or not t.isfinite(frame).all():
            raise ValueError("invalid visual sample")
        frame = frame.detach().clone()
        if self.last is None:
            self.last,self.velocity = frame,t.zeros_like(frame)
            return
        if self.pending is None:
            raise RuntimeError("forecast before revealing the outcome")
        key,pred = self.pending
        residual = frame-pred
        self.optimizer.zero_grad(set_to_none=True)
        residual.square().mean().backward()
        self.optimizer.step()
        with t.no_grad():
            x = key.double()
            d = self.inverse@x
            gain = d/(1+x@d)
            self.inverse.sub_(t.outer(gain,d))
            self.fast.add_(t.outer(gain,residual.double()))
        self.velocity,self.last = frame-self.last,frame
        self.h,self.pending = key.detach(),None
