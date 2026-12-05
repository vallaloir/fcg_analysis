"""Frozen SOTER backbone loading and optional feature caching.

This module has no dependency on FOSTER datasets, labels, splits or polarity.
"""

from pathlib import Path
import sys

import torch


def load_backbone(args, device):
    """Load the pretrained backbone using the SOTER repository implementation."""
    sys.path.insert(0, str(Path(args.soter_repo).resolve()))
    from safetensors.torch import load_file
    from soter.models.modeling_soter import SoterConfig, SoterForPrediction

    config = SoterConfig.from_pretrained(args.checkpoint)
    model = SoterForPrediction(config)
    model.load_state_dict(
        load_file(str(Path(args.checkpoint) / "model.safetensors")), strict=True
    )
    backbone = model.model.to(device)
    backbone.requires_grad_(False)
    backbone.eval()
    if getattr(args, "feature_cache_dir", None):
        from src.cnn.soter.feature_cache import FrozenFeatureCache, backbone_identity

        backbone.feature_cache = FrozenFeatureCache(
            args.feature_cache_dir, backbone_identity(args.checkpoint, args.soter_repo)
        )
        print(f"Frozen feature cache: {backbone.feature_cache.directory}", flush=True)
    return backbone


def features(backbone, x, t):
    cache = getattr(backbone, "feature_cache", None)
    if cache is not None:
        if backbone.training or any(p.requires_grad for p in backbone.parameters()):
            raise ValueError(
                "Feature caching requires a frozen backbone in evaluation mode"
            )
        return cache.get(
            x, t, lambda inputs, times: _uncached_features(backbone, inputs, times)
        )
    return _uncached_features(backbone, x, t)


def _uncached_features(backbone, x, t):
    # .model returns [batch, time, input_channel, hidden]. Prediction .logits
    # are future signal values, so they are not used for event detection.
    with torch.no_grad():
        h = backbone(
            input_ids=x,
            time_values=t,
            attention_mask=torch.ones_like(t, dtype=torch.long),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
    if h.ndim != 4 or h.shape[:3] != x.shape:
        raise ValueError(
            f"Unexpected SOTER feature shape {tuple(h.shape)}; input {tuple(x.shape)}"
        )
    return h.flatten(start_dim=2)  # concatenate channels, preserve time
