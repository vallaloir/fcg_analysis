import os
from typing import Literal

# import numpy as np
import torch

MODEL_TYPE = Literal["moment", "soter", "none"]


class Backbone(torch.nn.Module):
    def __init__(
        self,
        model_name: MODEL_TYPE,
        # None in the case of SOTER or testing DETR only
        backbone_model: torch.nn.Module | None,
        output_dim: int,
        detr_dim: int,
        freeze: bool,
        upsample: bool,
        window_duration: float,
        overlap: float,
    ) -> None:
        super().__init__()
        self.backbone_model = backbone_model
        # Most of the following parameters are only for MOMENT, SOTER only loads the embeddings
        self.backbone_projection = None
        if output_dim != detr_dim:
            self.backbone_projection = torch.nn.Linear(output_dim, detr_dim)
        self.freeze = freeze
        self.upsample = upsample
        self.model_name = model_name
        self.backbone_cache = (
            f".frozen_{model_name}_cache_{window_duration}s_{overlap}"
            if freeze
            else None
        )

        if freeze and self.backbone_model is not None:
            for p in self.backbone_model.parameters():
                p.requires_grad = False

    def forward(
        self,
        x: torch.tensor,
        subject_ids: torch.tensor,
        start_window: int | None = None,
        end_window: int | None = None,
    ) -> torch.tensor:
        if self.model_name == "moment":
            h = self._forward_moment(x, subject_ids, start_window, end_window)
        else:  # For SOTER and DETR-only, SOTER embeddings are passed directly
            h = x  # SOTER comes with the correct window
            # Add the "patch" dimension if DETR-only is wanted
            if self.model_name == "none":
                if start_window is not None:
                    x = x[start_window:end_window]
                n_heads = 8  # Hard-coded default from DETR head
                B, W, S = x.shape
                h = x.unsqueeze(-1).reshape(B, W, int(S / n_heads), n_heads)

        # Use as batch the combination of batch and window for rest of pipeline
        B, W, P, D = h.shape
        h = h.reshape(B * W, P, D)

        return h

    def _forward_moment(
        self,
        x: torch.tensor,
        subject_ids: torch.tensor,
        start_window: int | None = None,
        end_window: int | None = None,
    ) -> torch.tensor:
        if self.backbone_model is None:
            raise AttributeError("MOMENT requires the model to be passed")
        # Load embeddings from cache if available
        if self.freeze:
            # DEBUG: print("Checking foundation model embeddings from cache...")
            if self.backbone_cache and not os.path.exists(self.backbone_cache):
                # DEBUG: print("Foundation model cache directory created...")
                os.mkdir(self.backbone_cache)
            h_cached_list = []
            missing_subject_idxs = []
            cached_idxs = []
            for i, subject_id in enumerate(subject_ids):
                subject_file_path = os.path.join(
                    self.backbone_cache, f"{subject_id}.pt"
                )
                if os.path.exists(subject_file_path):
                    # Allow to load them without GPU also if needed
                    if torch.cuda.is_available():
                        subject_h_cache = torch.load(subject_file_path)
                    else:
                        subject_h_cache = torch.load(
                            subject_file_path, map_location=torch.device("cpu")
                        )
                    h_cached_list.append(subject_h_cache)
                    cached_idxs.append(i)
                else:
                    missing_subject_idxs.append(i)

            if len(missing_subject_idxs) > 0:
                # missing_subject_ids = np.array(subject_ids)[missing_subject_idxs]
                # DEBUG: print(
                #     f"Running foundation model for subjects: {missing_subject_ids}..."
                # )
                with torch.no_grad():
                    out = self.backbone_model.embed(
                        x_enc=x[missing_subject_idxs], reduction="none"
                    )

                h = out.embeddings  # [B, W, P, D]
                # Combine both cached and calculated to build the batch if needed
                if len(missing_subject_idxs) < len(subject_ids):
                    # DEBUG: print("Combining cached and run embeddings...")
                    h_list = []
                    for i, subject_id in enumerate(subject_ids):
                        if i in missing_subject_idxs:
                            h_for_subject = h[missing_subject_idxs.index(i)]
                            h_list.append(h_for_subject)
                            torch.save(
                                h_for_subject,
                                os.path.join(self.backbone_cache, f"{subject_id}.pt"),
                            )
                        else:
                            h_list.append(h_cached_list[cached_idxs.index(i)])
            else:
                h_list = h_cached_list

            if len(missing_subject_idxs) != len(subject_ids):
                h = torch.stack(h_list)
            else:
                # DEBUG: print("Caching all the embeddings in the batch...")
                for i, subject_id in enumerate(subject_ids):
                    torch.save(
                        h[i],
                        os.path.join(self.backbone_cache, f"{subject_id}.pt"),
                    )
            # DEBUG: print("Raw embeddings obtained!")
        else:
            # DEBUG: print("Calculating embeddings from foundation model...")
            out = self.backbone_model.embed(x_enc=x, reduction="none")
            # [B, W, P, D], where
            # P=patches used by the model, e.g. 8-sample patches for MOMENT, D=moment_dim
            h = out.embeddings

        if start_window is not None:
            h = h[:, start_window:end_window]
        if self.backbone_projection is not None:
            h = self.backbone_projection(h)

        # Upsample to original sample resolution
        if self.upsample:
            # Transpose to get patches at the end to be interpolated to # samples
            B, W, P, D = h.shape
            n_samples = x.shape[-1]
            h = h.transpose(2, 3).reshape(B * W, D, P)
            h = torch.nn.functional.interpolate(
                h,
                size=n_samples,
                mode="linear",
                align_corners=False,
            )
            # Undo the transposition
            h = h.reshape(B, W, D, n_samples).transpose(2, 3)

        return h

    def train(self, mode=True):
        super().train(mode)

        if self.freeze and self.backbone_model is not None:  # i.e. MOMENT only
            self.backbone_model.eval()

        return self
