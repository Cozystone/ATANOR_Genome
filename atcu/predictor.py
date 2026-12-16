"""No world semantics in the predictor."""
import torch as t
from torch import nn


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(128,16,bias=False)
        self.head=nn.Sequential(nn.Linear(16,64),nn.Tanh(),nn.Linear(64,8))

    def forward(self,x):
        return self.head(self.project(x))
