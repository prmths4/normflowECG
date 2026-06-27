import torch
from torch import nn

class DummyConditioner(nn.Module):
    def __init__(self,):
        super().__init__()
    def forward(self,x):
        B,C,L = x.shape
        return torch.zeros((B,2,L), device=x.device)