"""Temporal CNN: position-wise feature sequences to independent event logits."""
from torch import nn


class TemporalHead(nn.Module):
    """[batch, positions, features] -> independent event logits; no temporal pooling."""
    def __init__(self, feature_dim, n_events, width=64):
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.net = nn.Sequential(
            nn.Conv1d(feature_dim, width, 1), nn.GELU(),
            nn.Conv1d(width, width, 7, padding=3), nn.GELU(),
            nn.Dropout(.1), nn.Conv1d(width, n_events, 1),
        )

    def forward(self, features):
        return self.net(self.norm(features).transpose(1, 2)).transpose(1, 2)
