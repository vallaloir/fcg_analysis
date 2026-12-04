import os

# import numpy as np
import torch


class MomentBackbone(torch.nn.Module):
    def __init__(
        self,
        moment_model: torch.nn.Module,
        moment_dim: int,
        detr_dim: int,
        freeze_moment: bool,
        upsample: bool,
        window_duration: float,
        overlap: float,
    ) -> None:
        super().__init__()
        self.moment = moment_model
        self.moment_projection = None
        if moment_dim != detr_dim:
            self.moment_projection = torch.nn.Linear(moment_dim, detr_dim)

        self.freeze_moment = freeze_moment
        self.upsample = upsample
        self.backbone_cache = (
            f".frozen_moment_cache_{window_duration}s_{overlap}"
            if freeze_moment
            else None
        )

        if freeze_moment:
            for p in self.moment.parameters():
                p.requires_grad = False

    def forward(
        self,
        x: torch.tensor,
        subject_ids: torch.tensor,
        start_window: int | None = None,
        end_window: int | None = None,
    ) -> torch.tensor:
        # Load embeddings from cache if available
        if self.freeze_moment:
            # DEBUG: print("Checking foundation model embeddings from cache...")
            if self.backbone_cache and not os.path.exists(self.backbone_cache):
                # DEBUG: print("Foundation model cache directory created...")
                os.mkdir(self.backbone_cache)
            h_moment_cached_list = []
            missing_subject_idxs = []
            cached_idxs = []
            for i, subject_id in enumerate(subject_ids):
                subject_file_path = os.path.join(
                    self.backbone_cache, f"{subject_id}.pt"
                )
                if os.path.exists(subject_file_path):
                    # Allow to load them without GPU also if needed
                    if torch.cuda.is_available():
                        subject_moment = torch.load(subject_file_path)
                    else:
                        subject_moment = torch.load(
                            subject_file_path, map_location=torch.device("cpu")
                        )
                    h_moment_cached_list.append(subject_moment)
                    cached_idxs.append(i)
                else:
                    missing_subject_idxs.append(i)

            if len(missing_subject_idxs) > 0:
                # missing_subject_ids = np.array(subject_ids)[missing_subject_idxs]
                # DEBUG: print(
                #     f"Running foundation model for subjects: {missing_subject_ids}..."
                # )
                with torch.no_grad():
                    moment_out = self.moment.embed(
                        x_enc=x[missing_subject_idxs], reduction="none"
                    )

                h_moment = moment_out.embeddings  # [B, W, P, D]
                # Combine both cached and calculated to build the batch if needed
                if len(missing_subject_idxs) < len(subject_ids):
                    # DEBUG: print("Combining cached and run embeddings...")
                    h_moment_list = []
                    for i, subject_id in enumerate(subject_ids):
                        if i in missing_subject_idxs:
                            subject_h_moment = h_moment[missing_subject_idxs.index(i)]
                            h_moment_list.append(subject_h_moment)
                            torch.save(
                                subject_h_moment,
                                os.path.join(self.backbone_cache, f"{subject_id}.pt"),
                            )
                        else:
                            h_moment_list.append(
                                h_moment_cached_list[cached_idxs.index(i)]
                            )
            else:
                h_moment_list = h_moment_cached_list

            if len(missing_subject_idxs) != len(subject_ids):
                h_moment = torch.stack(h_moment_list)
            else:
                # DEBUG: print("Caching all the embeddings in the batch...")
                for i, subject_id in enumerate(subject_ids):
                    torch.save(
                        h_moment[i],
                        os.path.join(self.backbone_cache, f"{subject_id}.pt"),
                    )
            # DEBUG: print("Raw embeddings obtained!")
        else:
            # DEBUG: print("Calculating embeddings from foundation model...")
            moment_out = self.moment.embed(x_enc=x, reduction="none")
            # [B, W, P, D] where
            # P=patches used by the model, e.g. 8-sample patches for MOMENT, D=moment_dim
            h_moment = moment_out.embeddings

        if start_window is not None:
            h_moment = h_moment[:, start_window:end_window]
        if self.backbone_projection is not None:
            h_moment = self.moment_projection(h_moment)

        # Upsample to original sample resolution
        if self.upsample:
            # Transpose to get patches at the end to be interpolated to # samples
            B, W, P, D = h_moment.shape
            n_samples = x.shape[-1]
            h_moment = h_moment.transpose(2, 3).reshape(B * W, D, P)
            h_moment = torch.nn.functional.interpolate(
                h_moment,
                size=n_samples,
                mode="linear",
                align_corners=False,
            )
            # Undo the transposition
            h_moment = h_moment.reshape(B, W, D, n_samples).transpose(2, 3)

        # Use as batch the combination of batch and window for rest of pipeline
        B, W, P, D = h_moment.shape
        h_moment = h_moment.reshape(B * W, P, D)

        return h_moment

    def train(self, mode=True):
        super().train(mode)

        if self.freeze_moment:
            self.moment.eval()

        return self
