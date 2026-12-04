from math import log
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment
from tensordict import TensorDict
from torch import (
    arange,
    as_tensor,
    cdist,
    cos,
    exp,
    gather,
    is_grad_enabled,
    nn,
    no_grad,
    ones,
    sin,
    tensor,
    zeros,
)

from src.moment_experiments.moment_backbone import MomentBackbone


class TemporalPositionalEncoding(nn.Module):
    def __init__(self, hidden_dim: int, max_patches: int) -> None:
        super().__init__()

        position = arange(max_patches).unsqueeze(1)

        div_term = exp(arange(0, hidden_dim, 2) * (-log(10000.0) / hidden_dim))

        pe = zeros(max_patches, hidden_dim)
        pe[:, 0::2] = sin(position * div_term)
        pe[:, 1::2] = cos(position * div_term[: pe[:, 1::2].shape[1]])
        # [1, D, max_patches]
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x: tensor) -> tensor:
        """
        x: [B * W, D, P]
        output: [B * W, D, P]
        """
        P = x.shape[-1]
        self.pe = self.pe.to(x.device)

        return x + self.pe[:, :, :P]


class DETRHead(nn.Module):
    def __init__(
        self,
        backbone: MomentBackbone,
        hidden_dim: int,
        n_event_types: int = 2,
        n_decoder_layers: int = 3,
        n_heads: int = 8,
        use_tpe: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_decoder_layers)

        self.class_head = nn.Linear(hidden_dim, n_event_types + 1)  # +1 for no-event

        self.time_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),  # Normalise timestamp to [0, 1]
        )

        # Do not initialise until the maximum number of events in a window is provided
        self.hidden_dim = hidden_dim
        self.use_tpe = use_tpe
        self.query_embed = None
        self.pos_encoder = None

    def define_parameters_dependent_on_window_size(
        self, n_events_in_window: int, n_patches_per_window: int
    ) -> None:
        """Defines the necessary elements dependent on the number of
        potential events in a window and its size.

        PARAMS
        ------
        n_events_in_window : int
            Maximum number of events in the window, it becomes
            the number of queries
        n_patches_per_window : int
            Number of patches in a window for the temporal positional encoding
        """
        self.n_events_in_window = n_events_in_window
        self.query_embed = nn.Embedding(n_events_in_window, self.hidden_dim)
        if self.use_tpe:
            self.pos_encoder = TemporalPositionalEncoding(
                hidden_dim=self.hidden_dim,
                max_patches=n_patches_per_window,
            )

    def forward(
        self,
        x: tensor,
        subject_ids: tensor,
        start_window: int | None = None,
        end_window: int | None = None,
    ) -> dict[Literal["logits", "times"], tensor]:
        if self.query_embed is None:
            raise AttributeError(
                "Call 'define_max_number_of_events_in_window' with the correct number of potential events per window first"
            )
        # Extract embeddings from foundation model
        features = self.backbone(x, subject_ids, start_window, end_window)

        # Add the temporal positional encoding
        if self.use_tpe:
            features = self.pos_encoder(features)

        # Encode them and extract query weights
        B = len(subject_ids)
        W = int(features.shape[0] / B)
        memory = self.temporal_encoder(features)

        queries = self.query_embed.weight.unsqueeze(0)
        # Query and decode each window and patch/sample, not just subjects,
        # but decoder accepts 3D-tensors at most
        queries = queries.expand(B * W, -1, -1).to(memory.device)
        decoded = self.decoder(tgt=queries, memory=memory)

        # Classify event and find exact time
        class_logits = self.class_head(decoded)
        class_logits = class_logits.reshape(
            B, W, self.n_events_in_window, self.class_head.out_features
        )
        times = self.time_head(decoded).squeeze(-1)  # No need to have a vertical vector
        times = times.reshape(B, W, self.n_events_in_window)
        return {
            "logits": class_logits,
            "times": times,
        }


@no_grad()
def hungarian_match(
    outputs: dict[Literal["logits", "times"], tensor],
    targets: TensorDict[Literal["labels", "times"], tensor],
    cost_class: float = 1.0,
    cost_time: float = 5.0,
) -> tensor:

    logits = outputs["logits"]
    times = outputs["times"]

    B, W, E, C = logits.shape

    probabilities = logits.softmax(-1)

    target_labels = targets["labels"].to(logits.device)
    target_times = targets["times"].to(times.device)

    # Classification cost between each output assignments and real targets in
    # window. target_labels needs to allow for all the combinations (i.e. ExE)
    cls_cost = gather(
        -probabilities, -1, target_labels.unsqueeze(2).expand(-1, -1, E, -1)
    )

    # Temporal localization cost between each output assignments
    # and real targets in window
    time_cost = cdist(times.unsqueeze(-1), target_times.unsqueeze(-1), p=1)

    # Calculate the total cost for each combination of output and target
    # and move it to CPU and NumPy for using Scipy function to find the best index
    total_cost = (cost_class * cls_cost + cost_time * time_cost).cpu().numpy()

    # Use Hungarian algorithm to find which output index corresponds to
    # each real target in each window
    indices = np.empty((B, W, E))
    for b in range(B):
        for w in range(W):
            # linear_sum_assignment requires a 2D matrix, not larger
            row_idxs, col_idxs = linear_sum_assignment(total_cost[b, w])

            # Resort the row indices to be as in outputs: put the column index
            # (i.e. target index) for the corresponding row (i.e. output index)
            indices[b, w, row_idxs] = col_idxs

    return as_tensor(indices, dtype=int, device=logits.device)


def detr_loss(
    outputs: dict[Literal["logits", "times"], tensor],
    targets: TensorDict[Literal["labels", "times"], tensor],
    no_event_label: int,
    no_event_weight: float,
    time_weight: float,
) -> dict[Literal["loss", "loss_class", "loss_time", "used_time_cost"], tensor]:
    logits = outputs["logits"]
    times = outputs["times"]

    B, W, E, C = logits.shape
    device = logits.device

    # Apply the Hungarian algorithm to find which event
    # corresponds to which output within each window
    indices = hungarian_match(outputs, targets)

    # Obtain the matched classes and times,
    # concatenating along batch and window dimensions for the latter
    class_targets = gather(targets["labels"].to(device), -1, indices)
    is_not_no_event = (logits.argmax(-1) != no_event_label) & (
        class_targets != no_event_label
    )

    # Favour finding at least some correct match to train the temporal head.
    # Similar thinking as adaptive learning rate for this specific loss to
    # allow detection of more events and improving detection. Therefore, do
    # NOT use in validation or testing
    time_cost = 5.0  # Forgotten time_weight in the above indices after starting to test so use same default
    while not is_not_no_event.any() and time_cost >= 1 and is_grad_enabled():
        time_cost -= 1
        # Apply the Hungarian algorithm to find which event
        # corresponds to which output within each window
        indices = hungarian_match(outputs, targets, cost_time=time_cost)

        # Obtain the matched classes and times,
        # concatenating along batch and window dimensions for the latter
        class_targets = gather(targets["labels"].to(device), -1, indices)
        is_not_no_event = (logits.argmax(-1) != no_event_label) & (
            class_targets != no_event_label
        )

    true_times = gather(targets["times"].to(device), -1, indices)[
        is_not_no_event
    ].flatten()
    pred_times = times[is_not_no_event].to(device).flatten()

    class_weights = ones(C, device=device)
    class_weights[-1] = no_event_weight

    # Calculate individual losses before combining them
    loss_class = nn.functional.cross_entropy(
        logits.reshape(B * W * E, C),
        class_targets.flatten(),
        weight=class_weights,
    )

    loss_time = nn.functional.l1_loss(pred_times, true_times)

    total_loss = loss_class + time_weight * loss_time

    return {
        "loss": total_loss,
        "loss_class": loss_class,
        "loss_time": loss_time,
        "used_time_cost": time_cost,
    }
