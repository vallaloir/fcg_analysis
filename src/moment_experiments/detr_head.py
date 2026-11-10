from scipy.optimize import linear_sum_assignment
from torch import as_tensor, cat, cdist, empty, full, long, nn, no_grad, ones


class DETRHead(nn.Module):
    def __init__(
        self,
        backbone,
        hidden_dim,
        n_event_types=2,
        n_decoder_layers=3,
        n_heads=8,
    ):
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
        self.query_embed = None

    def define_max_number_of_events_in_window(self, n_events_in_window: int) -> None:
        """Defines the necessary elements dependent on the number of
        potential events in a window.

        PARAMS
        ------
        n_events_in_window : int
            Maximum number of events in the window, it becomes
            the number of queries
        """
        self.n_events_in_window = n_events_in_window
        self.query_embed = nn.Embedding(n_events_in_window, self.hidden_dim)

    def forward(self, x, subject_ids):
        if self.query_embed is None:
            raise AttributeError(
                "Call 'define_max_number_of_events_in_window' with the correct number of potential events per window first"
            )
        # Extract embeddings from foundation model
        features = self.backbone(x, subject_ids)

        # Encode them and extract query weights
        B, W, _ = x.shape
        # Memory: [B * W, D, P] -> [B * W, P, D]
        memory = features.transpose(1, 2)
        memory = self.temporal_encoder(memory)

        queries = self.query_embed.weight.unsqueeze(0)
        # Query and decode each window and patch/sample, not just subjects,
        # but decoder accepts 3D-tensors at most
        queries = queries.expand(B * W, -1, -1)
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
    outputs,
    targets,
    cost_class=1.0,
    cost_time=5.0,
):

    logits = outputs["logits"]
    times = outputs["times"]

    B, Q, C = logits.shape

    probabilities = logits.softmax(-1)

    indices = []

    for b in range(B):
        target_labels = targets[b]["labels"].to(logits.device)

        target_times = targets[b]["times"].to(times.device)

        if len(target_labels) == 0:
            indices.append(
                (
                    empty(0, dtype=long),
                    empty(0, dtype=long),
                )
            )
            continue

        # Classification cost
        cls_cost = -probabilities[b][:, target_labels]

        # Temporal localization cost
        time_cost = cdist(
            times[b].unsqueeze(-1),
            target_times.unsqueeze(-1),
            p=1,
        )  # TODO: this might need adjusting to if it is within 8 ms if I don't use the CNN fusion

        total_cost = cost_class * cls_cost + cost_time * time_cost

        # TODO: what is this doing exactly?
        row_idx, col_idx = linear_sum_assignment(total_cost.cpu().numpy())

        indices.append(
            (
                as_tensor(row_idx, dtype=long),
                as_tensor(col_idx, dtype=long),
            )
        )

    return indices


# TODO: not too checked from here onwards
def detr_loss(outputs, targets, no_event_weight=0.2, time_weight=5.0):
    logits = outputs["logits"]
    times = outputs["times"]

    B, Q, C = logits.shape
    device = logits.device

    indices = hungarian_match(outputs, targets)

    # Initialise all queries as predicting no-event
    class_targets = full(
        (B, Q),
        C - 1,
        dtype=long,
        device=device,
    )

    matched_times = []
    matched_predictions = []

    for b, (src_idx, tgt_idx) in enumerate(indices):
        if len(src_idx) == 0:
            continue

        src_idx = src_idx.to(device)
        tgt_idx = tgt_idx.to(device)

        labels = targets[b]["labels"].to(device)
        target_times = targets[b]["times"].to(device)

        class_targets[b, src_idx] = labels[tgt_idx]

        matched_predictions.append(times[b, src_idx])
        matched_times.append(target_times[tgt_idx])

    class_weights = ones(C, device=device)
    class_weights[-1] = no_event_weight

    loss_class = nn.functional.cross_entropy(
        logits.transpose(1, 2),
        class_targets,
        weight=class_weights,
    )

    if matched_times:
        pred_times = cat(matched_predictions)
        true_times = cat(matched_times)

        loss_time = nn.functional.l1_loss(
            pred_times,  # TODO: here there would be need to adjust for the 8 ms window?
            true_times,
        )
    else:
        loss_time = times.sum() * 0.0  # TODO: why? Isn't it better to just put 0?

    total_loss = loss_class + time_weight * loss_time

    return {
        "loss": total_loss,
        "loss_class": loss_class.detach(),
        "loss_time": loss_time.detach(),
    }


@no_grad()
def predict_detr(model, x, threshold=0.5):

    model.eval()
    outputs = model(x)

    probs = outputs["pred_logits"].softmax(-1)
    times = outputs["pred_times"]

    predictions = []

    for b in range(x.shape[0]):
        sample_events = []

        for q in range(times.shape[1]):
            confidence, cls = probs[b, q].max(-1)

            if cls.item() == 2:
                continue

            if confidence.item() < threshold:
                continue

            timestamp = times[b, q].item() * 511

            sample_events.append(
                {
                    "sample": round(timestamp),
                    "class": cls.item(),
                    "confidence": confidence.item(),
                }
            )

        predictions.append(sample_events)

    return predictions
