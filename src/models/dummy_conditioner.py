import torch
from torch import nn

class DummyConditioner(nn.Module):
    def __init__(self,device):
        super().__init__()
        self.device = device
    def forward(self,x):
        B,C,L = x.shape
        return torch.zeros((B,2,L),device=self.device)