"""Late fusion of semantic, forensic and provenance features."""

from __future__ import annotations

import torch
from torch import nn


class MLPFusion(nn.Module):
    """Project each branch, mask missing evidence and classify the concatenation."""

    def __init__(
        self,
        branches: tuple[str, ...],
        dims: dict[str, int],
        use_head_dropout: bool = True,
    ):
        super().__init__()
        self.branches = branches
        self.projections = nn.ModuleDict(
            {
                branch: nn.Sequential(
                    nn.LayerNorm(dims[branch]),
                    nn.Linear(dims[branch], 128),
                    nn.GELU(),
                )
                for branch in branches
            }
        )
        # F is always present. Only the other branches contribute availability flags.
        in_dim = 128 * len(branches) + sum(branch != "f" for branch in branches)
        layers: list[nn.Module] = [nn.Linear(in_dim, 128), nn.GELU()]
        if use_head_dropout:
            layers.append(nn.Dropout(0.1))
        layers.append(nn.Linear(128, 1))
        self.head = nn.Sequential(*layers)

    def _fusion_input(
        self,
        features: dict[str, torch.Tensor],
        available: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        projected = [
            self.projections[branch](features[branch]) * available[branch][:, None]
            for branch in self.branches
        ]
        masks = [available[branch][:, None] for branch in self.branches if branch != "f"]
        return torch.cat(projected + masks, dim=1)

    def forward(
        self,
        features: dict[str, torch.Tensor],
        available: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        return self.head(self._fusion_input(features, available)).squeeze(1)


class SFPFusion(MLPFusion):
    """The three-branch model shared by standalone SFP and residual correction."""

    BRANCHES = ("s", "f", "p")

    def __init__(self, dims: dict[str, int]):
        super().__init__(self.BRANCHES, dims, use_head_dropout=False)

    def hidden(
        self,
        features: dict[str, torch.Tensor],
        available: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        # RC corrects the pre-GELU state. Keep head indices stable for saved checkpoints.
        return self.head[0](self._fusion_input(features, available))

    def classify(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.head[2](self.head[1](hidden)).squeeze(-1)
