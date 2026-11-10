import torch


class MomentBackbone(torch.nn.Module):
    # TODO: check moment_dim is correct
    def __init__(
        self, moment_model, moment_dim=1024, freeze_moment=True, upsample=True
    ):
        super().__init__()
        self.moment = moment_model
        self.moment_projection = torch.nn.Linear(moment_dim, 128)
        self.freeze_moment = freeze_moment
        self.upsample = upsample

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

        # [B, W, P, D] where
        # P=patches used by the model, e.g. 8-sample patches for MOMENT, D=moment_dim
        h_moment = moment_out.embeddings

        # Transpose to get patches at the end to be interpolated to # samples
        # and use as batch the combination of batch and window for rest of pipeline
        h_moment = self.moment_projection(h_moment).transpose(2, 3)
        B, W, D, P = h_moment.shape
        h_moment = h_moment.reshape(B * W, D, P)

        # Upsample to original sample resolution
        if self.upsample:
            h_moment = torch.nn.functional.interpolate(
                h_moment,
                size=x.shape[-1],
                mode="linear",
                align_corners=False,
            )

        return h_moment

    def train(self, mode=True):
        super().train(mode)

        if self.freeze_moment:
            self.moment.eval()

        return self
