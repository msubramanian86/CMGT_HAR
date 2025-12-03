import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv1DEncoder(nn.Module):
    """Lightweight 1D CNN encoder for IMU / Physio patches."""
    def __init__(self, in_channels: int, d_model: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, d_model, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(d_model)
        self.res = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) -> returns (B, T, d_model)"""
        # Treat channels as input channels to conv1d
        x = x.transpose(1, 2)  # (B, C, T)
        z1 = self.act(self.bn1(self.conv1(x)))
        z2 = self.act(self.bn2(self.conv2(z1)))
        z = z2 + self.res(z1)
        z = z.transpose(1, 2)  # (B, T, d_model)
        return z


class SkeletonEncoder(nn.Module):
    """Simple temporal encoder for skeleton joint trajectories.

    Expects input flattened over joints+coords as channels.
    """
    def __init__(self, in_channels: int, d_model: int):
        super().__init__()
        self.conv = Conv1DEncoder(in_channels, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AudioEncoder(nn.Module):
    """Shallow 2D CNN encoder for log-mel spectrogram patches.

    Input: (B, F, T_f) -> Output: (B, T_f, d_model)
    We collapse freq with spatial pooling.
    """
    def __init__(self, in_channels: int = 1, d_model: int = 256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.fc = nn.Linear(64, d_model)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, F, T_f) or (B, 1, F, T_f) -> (B, T_f, d_model)"""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        z = self.act(self.bn1(self.conv1(x)))
        z = self.act(self.bn2(self.conv2(z)))
        # pool over frequency
        z = z.mean(dim=2)  # (B, C, T_f)
        z = z.transpose(1, 2)  # (B, T_f, C)
        z = self.fc(z)
        return z
