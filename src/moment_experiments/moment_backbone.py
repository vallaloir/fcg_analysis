import torch


class MomentBackbone(torch.nn.Module):
    # TODO: check moment_dim is correct
    def __init__(self, moment_model, moment_dim=1024, freeze_moment=True):
        super().__init__()
        self.moment = moment_model
        self.moment_projection = torch.nn.Linear(moment_dim, 128)
        self.freeze_moment = freeze_moment

        if freeze_moment:
            for p in self.moment.parameters():
                p.requires_grad = False

    def forward(self, x):
        print("in forward")
        if self.freeze_moment:
            with torch.no_grad():
                moment_out = self.moment.embed(x_enc=x, reduction="none")
        else:
            moment_out = self.moment.embed(x_enc=x, reduction="none")
        print("moment handled")

        h_moment = moment_out.embeddings  # [B, 1, 64, D]
        if h_moment.ndim == 4:
            h_moment = h_moment.mean(dim=1)
        print("sizing handled")

        h_moment = h_moment.transpose(1, 2)
        h_moment = self.moment_projection(h_moment.transpose(1, 2)).transpose(1, 2)
        print("transposing handled")

        # Upsample to original sample resolution
        h_moment = torch.nn.functional.interpolate(
            h_moment,
            size=x.shape[-1],
            mode="linear",
            align_corners=False,
        )
        print("interpolation handled")

        return h_moment

    def train(self, mode=True):
        super().train(mode)

        if self.freeze_moment:
            self.moment.eval()

        return self
