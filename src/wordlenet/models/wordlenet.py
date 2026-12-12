"""Flagship WordleNet architecture: Dual-Stream Transformer + Constraint Fusion + Gated Compositional Head."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from wordlenet.data.vocab import WordleVocab
from wordlenet.models.constraint_mlp import PreNormResBlock
from wordlenet.models.encoding import CONSTRAINT_DIM, EncodedBatch
from wordlenet.models.heads import CompositionalWordHead, StandardLinearHead


class WordleNet(nn.Module):
    """Hybrid Dual-Stream Neural Wordle Solver.

    Combines two complementary encoders over the observable game state S_t:
      1. Turn-History Transformer: attends across all previous (letter, pos, feedback, turn)
         tiles to model temporal trajectory, duplicate-letter interactions, and previously
         attempted guesses.
      2. Observable Constraint Residual Encoder: encodes exact positional green/yellow/forbidden
         masks and per-letter multiplicity bounds derived purely from S_t.

    The two streams are combined via Gated Cross-Representation Fusion and projected to logits
    over all 12,953 valid 5-letter English words through a State-Gated Compositional Word Head.
    """

    def __init__(
        self,
        char_ids: np.ndarray,
        d_stream: int = 192,
        d_model: int = 256,
        n_heads: int = 4,
        n_transformer_layers: int = 3,
        n_constraint_blocks: int = 3,
        dropout: float = 0.12,
        head_type: str = "gated_compositional",
        d_word: int = 64,
    ) -> None:
        super().__init__()
        self.d_stream = d_stream
        self.d_model = d_model
        self.head_type = head_type
        self.vocab_size = int(char_ids.shape[0])

        # Stream 1: Turn-History Transformer
        self.char_emb = nn.Embedding(27, d_stream, padding_idx=26)
        self.feedback_emb = nn.Embedding(4, d_stream, padding_idx=3)
        self.turn_emb = nn.Embedding(7, d_stream, padding_idx=6)
        self.pos_emb = nn.Embedding(5, d_stream)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_stream) * 0.02)
        self.seq_in_norm = nn.LayerNorm(d_stream)
        self.seq_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_stream,
            nhead=n_heads,
            dim_feedforward=d_stream * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_transformer_layers, enable_nested_tensor=False
        )
        self.seq_out_norm = nn.LayerNorm(d_stream)

        # Stream 2: Observable Constraint Residual Encoder
        self.con_in = nn.Sequential(
            nn.Linear(CONSTRAINT_DIM, d_stream),
            nn.LayerNorm(d_stream),
            nn.GELU(),
        )
        self.con_blocks = nn.ModuleList(
            [PreNormResBlock(d_stream, expansion=2, dropout=dropout) for _ in range(n_constraint_blocks)]
        )
        self.con_out_norm = nn.LayerNorm(d_stream)

        # Gated Cross-Representation Fusion
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_stream * 2, d_stream),
            nn.Sigmoid(),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_stream * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.fusion_refine = PreNormResBlock(d_model, expansion=2, dropout=dropout)
        self.final_norm = nn.LayerNorm(d_model)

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

    def encode_streams(self, batch: EncodedBatch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (h_fused, h_seq, h_con) for forward pass or interpretability inspection."""
        bsz = batch.token_chars.shape[0]

        x = (
            self.char_emb(batch.token_chars)
            + self.feedback_emb(batch.token_feedback)
            + self.turn_emb(batch.token_turns)
            + self.pos_emb(batch.token_positions)
        )
        cls = self.cls_token.expand(bsz, -1, -1)
        seq = self.seq_drop(self.seq_in_norm(torch.cat([cls, x], dim=1)))
        cls_mask = torch.zeros((bsz, 1), dtype=torch.bool, device=batch.token_pad_mask.device)
        pad_mask = torch.cat([cls_mask, batch.token_pad_mask], dim=1)
        h_seq = self.seq_out_norm(self.transformer(seq, src_key_padding_mask=pad_mask)[:, 0])

        h_con = self.con_in(batch.constraint_vec)
        for blk in self.con_blocks:
            h_con = blk(h_con)
        h_con = self.con_out_norm(h_con)

        gate = self.fusion_gate(torch.cat([h_seq, h_con], dim=-1))
        h_blend = gate * h_seq + (1.0 - gate) * h_con
        h_fused = self.fusion_proj(torch.cat([h_seq, h_con, h_blend], dim=-1))
        h_fused = self.final_norm(self.fusion_refine(h_fused))
        return h_fused, h_seq, h_con

    def forward(self, batch: EncodedBatch) -> Tuple[torch.Tensor, torch.Tensor]:
        h_fused, _, _ = self.encode_streams(batch)
        return self.head(h_fused, batch.constraint_vec)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(
    arch: str,
    vocab: WordleVocab,
    head_type: str = "gated_compositional",
    **kwargs: Any,
) -> nn.Module:
    """Factory for all WordleNet model variants and ablation architectures."""
    from wordlenet.models.constraint_mlp import ConstraintResMLP
    from wordlenet.models.transformer import HistoryTransformer

    if arch == "wordlenet":
        return WordleNet(vocab.char_ids, head_type=head_type, **kwargs)
    if arch == "transformer":
        return HistoryTransformer(vocab.char_ids, head_type=head_type, **kwargs)
    if arch == "constraint_mlp":
        return ConstraintResMLP(vocab.char_ids, head_type=head_type, **kwargs)
    raise ValueError(f"Unknown architecture: {arch!r}")


def save_checkpoint(
    path: Path | str,
    model: nn.Module,
    arch: str,
    head_type: str,
    config: Dict[str, Any],
    metrics: Dict[str, Any] | None = None,
    fp16_weights: bool = False,
) -> None:
    """Save a clean, portable checkpoint."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state = {
        k: (v.half().cpu() if (fp16_weights and v.is_floating_point()) else v.cpu())
        for k, v in model.state_dict().items()
    }
    torch.save(
        {
            "arch": arch,
            "head_type": head_type,
            "config": config,
            "metrics": metrics or {},
            "state_dict": state,
        },
        p,
    )


def load_checkpoint(
    path: Path | str,
    vocab: WordleVocab,
    device: torch.device | str = "cpu",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a saved WordleNet checkpoint cleanly onto `device`."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    model = build_model(
        arch=ckpt["arch"],
        vocab=vocab,
        head_type=ckpt.get("head_type", "gated_compositional"),
        **ckpt.get("config", {}),
    )
    state = {
        k: (v.float() if v.dtype == torch.float16 else v)
        for k, v in ckpt["state_dict"].items()
    }
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, ckpt
