import torch
from torch import nn

class ECGEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(12, 128, kernel_size=3, stride=1, padding=1), # 12,40 -> 128,40
            nn.BatchNorm1d(128),
            nn.ReLU(),
            #nn.MaxPool1d(2), # 128,40 -> 128, 20

            nn.Conv1d(128, 32, kernel_size=3, stride=1, padding=1), # 128, 40 -> 256, 40
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(32, 2, kernel_size=3, stride=1, padding=1), # 2,40 -> 2,40
            nn.BatchNorm1d(2),
            nn.ReLU(),
        )

    def forward(self,x):
        return self.net(x)
    
class ECGDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2,32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(32, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(128, 12, kernel_size=3, stride=1, padding=1),
        )
    def forward(self,x):
        return self.net(x)


class ECGAutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ECGEncoder()
        self.decoder = ECGDecoder() 
    def forward(self, x):
        x = self.encoder(x)
        return self.decoder(x)
