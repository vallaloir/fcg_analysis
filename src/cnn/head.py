"""Temporal CNN: position-wise feature sequences to independent event logits."""

from torch import nn


class TemporalHead(nn.Module):
    """[batch, positions, features] -> independent event logits; no temporal pooling."""

    def __init__(self, feature_dim, n_events, width=64):
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.net = nn.Sequential(
            nn.Conv1d(feature_dim, width, 1),
            nn.GELU(),
            nn.Conv1d(width, width, 7, padding=3),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv1d(width, n_events, 1),
        )

    def forward(self, features):
        return self.net(self.norm(features).transpose(1, 2)).transpose(1, 2)


def heatmap_loss(logits, y, positive_weight=5.0):
    # Soft-label BCE; weight the positive term, not whole positive neighborhoods.
    return nn.functional.binary_cross_entropy_with_logits(
        logits, y, pos_weight=logits.new_full((y.shape[-1],), positive_weight)
    )


def dense_logits(head, features, samples):
    """Interpolate logits, retaining native patch features inside the CNN."""
    logits = head(features)
    return nn.functional.interpolate(
        logits.transpose(1, 2), size=samples, mode="linear", align_corners=False
    ).transpose(1, 2)
