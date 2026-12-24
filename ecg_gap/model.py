"""MS-ResNet+RR (paper Fig. 3): two residual branches and an RR branch, fused at 352-D."""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Two kernel-7 convolutions with GroupNorm and an identity shortcut."""

    def __init__(self, ch, k=7, drop=0.2):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k // 2, bias=False), nn.GroupNorm(8, ch), nn.ReLU(), nn.Dropout(drop),
            nn.Conv1d(ch, ch, k, padding=k // 2, bias=False), nn.GroupNorm(8, ch))
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.body(x))


def _down(a, b):
    return [nn.Conv1d(a, b, 1, bias=False), nn.AvgPool1d(2)]


class MSResNetRR(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.fine = nn.Sequential(                                   # 360 Hz -> 256
            nn.Conv1d(1, 64, 15, padding=7, bias=False), nn.GroupNorm(8, 64), nn.ReLU(), nn.AvgPool1d(2),
            ResBlock(64), ResBlock(64), *_down(64, 128),
            ResBlock(128), ResBlock(128), *_down(128, 256),
            ResBlock(256), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.coarse = nn.Sequential(                                 # 90 Hz -> 64
            nn.AvgPool1d(4),
            nn.Conv1d(1, 32, 7, padding=3, bias=False), nn.GroupNorm(8, 32), nn.ReLU(), nn.AvgPool1d(2),
            ResBlock(32), ResBlock(32), *_down(32, 64),
            ResBlock(64), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.rr = nn.Sequential(                                     # 4 RR features -> 32
            nn.Linear(4, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 32), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(256 + 64 + 32, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, n_classes))

    def embed(self, x, rr):
        return torch.cat([self.fine(x), self.coarse(x), self.rr(rr)], dim=1)

    def forward(self, x, rr):
        return self.head(self.embed(x, rr))
