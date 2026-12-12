"""Constraint-Aware Residual MLP baseline operating on the exact observable constraint state."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from wordlenet.models.encoding import CONSTRAINT_DIM, EncodedBatch
from wordlenet.models.heads import CompositionalWordHead, StandardLinearHead


class PreNormResBlock(nn.Module):
    """Pre-LayerNorm Residual MLP block with GELU and dropout."""

    def __init__(self, d_model: int, expansion: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ConstraintResMLP(nn.Module):
    """Residual MLP operating on the 657-dim exact observable constraint representation."""

    def __init__(
        self,
        char_ids: np.ndarray,
        d_model: int = 384,
        n_blocks: int = 4,
        dropout: float = 0.1,
        head_type: str = "gated_compositional",
        d_word: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.head_type = head_type
        self.vocab_size = int(char_ids.shape[0])

        self.in_proj = nn.Sequential(
            nn.Linear(CONSTRAINT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [PreNormResBlock(d_model, expansion=2, dropout=dropout) for _ in range(n_blocks)]
        )
        self.out_norm = nn.LayerNorm(d_model)

        if head_type == "gated_compositional":
            self.head: nn.Module = CompositionalWordHead(
                d_model, char_ids, d_word=d_word, use_state_gating=True
            )
        elif head_type == "compositional":
            self.head = CompositionalWordHead(
                d_model, char_ids, d_word=d_word, use_state_gating=False
            )
        elif head_type == "linear":
            self.head = StandardLinearHead(d_model, self.vocab_size)
        else:
            raise ValueError(f"Unknown head_type: {head_type!r}")

    def forward(self, batch: EncodedBatch) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(batch.constraint_vec)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        return self.head(h, batch.constraint_vec)
