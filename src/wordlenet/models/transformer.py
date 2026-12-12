"""History-Only Transformer baseline operating purely on turn-by-turn tile sequences."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from wordlenet.models.encoding import EncodedBatch
from wordlenet.models.heads import CompositionalWordHead, StandardLinearHead


class HistoryTransformer(nn.Module):
    """Transformer encoder over the raw turn-by-turn (letter, position, feedback, turn) sequence."""

    def __init__(
        self,
        char_ids: np.ndarray,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
        head_type: str = "gated_compositional",
        d_word: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.head_type = head_type
        self.vocab_size = int(char_ids.shape[0])

        self.char_emb = nn.Embedding(27, d_model, padding_idx=26)
        self.feedback_emb = nn.Embedding(4, d_model, padding_idx=3)
        self.turn_emb = nn.Embedding(7, d_model, padding_idx=6)
        self.pos_emb = nn.Embedding(5, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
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

    def encode_sequence(self, batch: EncodedBatch) -> torch.Tensor:
        bsz = batch.token_chars.shape[0]
        x = (
            self.char_emb(batch.token_chars)
            + self.feedback_emb(batch.token_feedback)
            + self.turn_emb(batch.token_turns)
            + self.pos_emb(batch.token_positions)
        )
        cls = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls, x], dim=1)
        seq = self.emb_drop(self.emb_norm(seq))

        cls_mask = torch.zeros((bsz, 1), dtype=torch.bool, device=batch.token_pad_mask.device)
        pad_mask = torch.cat([cls_mask, batch.token_pad_mask], dim=1)

        out = self.encoder(seq, src_key_padding_mask=pad_mask)
        return self.out_norm(out[:, 0])

    def forward(self, batch: EncodedBatch) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode_sequence(batch)
        # Note: HistoryTransformer only receives constraint_vec if head_type == gated_compositional
        cvec = batch.constraint_vec if self.head_type == "gated_compositional" else None
        return self.head(h, cvec)
