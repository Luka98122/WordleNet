"""Output heads mapping latent game-state representations to valid 5-letter English words."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class StandardLinearHead(nn.Module):
    """Unstructured categorical linear head over all valid words (ablation baseline).

    Each word gets an independent weight vector, preventing zero-shot compositional
    generalization to unseen secret words.
    """

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.policy_proj = nn.Linear(d_model, vocab_size)
        self.value_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def invalidate_cache(self) -> None:
        pass

    def forward(
        self, h: torch.Tensor, constraint_vec: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.policy_proj(h)
        value = self.value_proj(h).squeeze(-1)
        return logits, value


def _extract_state_modulation_features(
    constraint_vec: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiably slice observable constraint signals from the 657-dim state vector.

    Layout of `constraint_vec` (strictly derived from observable game history S_t):
      [0:130]   green_pos       (B, 130)
      [130:260] yellow_pos      (B, 130)
      [260:390] forbidden_pos   (B, 130)
      [390:494] min_count_oh    (B, 26, 4) -> buckets 0, 1, 2, 3+
      [494:624] max_count_oh    (B, 26, 5) -> buckets 0, 1, 2, 3, 4+
      [624:650] tried_letter    (B, 26)
      [650:657] turn_oh         (B, 7)
    """
    bsz = constraint_vec.shape[0]
    green_pos = constraint_vec[:, 0:130]
    yellow_pos = constraint_vec[:, 130:260]
    forb_pos = constraint_vec[:, 260:390]

    min_oh = constraint_vec[:, 390:494].view(bsz, 26, 4)  # exact min_count in {0,1,2,3}
    max_oh = constraint_vec[:, 494:624].view(bsz, 26, 5)  # exact max_count in {0,1,2,3,4}
    tried = constraint_vec[:, 624:650]  # (B, 26)

    # For word count bucket k in {0, 1, 2, 3}:
    # viol_min[..., k] = 1 iff k < min_count = sum_{m > k} min_oh[..., m]
    # Note: min_oh is one-hot, so reverse cumsum gives exact indicator (k < min_count)
    viol_min = torch.zeros((bsz, 26, 4), dtype=constraint_vec.dtype, device=constraint_vec.device)
    viol_min[:, :, 0] = min_oh[:, :, 1] + min_oh[:, :, 2] + min_oh[:, :, 3]
    viol_min[:, :, 1] = min_oh[:, :, 2] + min_oh[:, :, 3]
    viol_min[:, :, 2] = min_oh[:, :, 3]

    # viol_max[..., k] = 1 iff k > max_count = sum_{m < k} max_oh[..., m]
    viol_max = torch.zeros((bsz, 26, 4), dtype=constraint_vec.dtype, device=constraint_vec.device)
    viol_max[:, :, 1] = max_oh[:, :, 0]
    viol_max[:, :, 2] = max_oh[:, :, 0] + max_oh[:, :, 1]
    viol_max[:, :, 3] = max_oh[:, :, 0] + max_oh[:, :, 1] + max_oh[:, :, 2]

    # Untested letter exploration indicators (purely from tried_letter)
    untested = 1.0 - tried  # (B, 26)
    untested_single = torch.zeros((bsz, 26, 4), dtype=constraint_vec.dtype, device=constraint_vec.device)
    untested_single[:, :, 1] = untested
    untested_dup = torch.zeros((bsz, 26, 4), dtype=constraint_vec.dtype, device=constraint_vec.device)
    untested_dup[:, :, 2] = untested
    untested_dup[:, :, 3] = untested

    return (
        green_pos,
        yellow_pos,
        forb_pos,
        viol_min.reshape(bsz, 104),
        viol_max.reshape(bsz, 104),
        untested_single.reshape(bsz, 104),
        untested_dup.reshape(bsz, 104),
    )


class CompositionalWordHead(nn.Module):
    """Factorized Letter-Compositional Output Head with Learned Probe-vs-Solve Gating.

    Computes logits over all 12,953 valid 5-letter English words purely from each word's
    spelling (positional letters, letter multiplicity, and character bigrams).

    When `use_state_gating=True` (flagship WordleNet), the network predicts learned
    state-dependent mode gates alpha_theta(h) that dynamically modulate observable
    positional and multiplicity constraints vs. untested-letter exploration, resolving
    the exploration-constraint interference dilemma end-to-end.
    """

    GATE_NAMES = (
        "alpha_green",
        "alpha_yellow_forb",
        "alpha_forb",
        "alpha_viol_min",
        "alpha_viol_max",
        "alpha_untested_single",
        "alpha_untested_dup",
    )

    def __init__(
        self,
        d_model: int,
        char_ids: np.ndarray,
        d_word: int = 64,
        d_char: int = 16,
        d_bigram: int = 8,
        use_state_gating: bool = True,
    ) -> None:
        super().__init__()
        vocab_size = int(char_ids.shape[0])
        self.vocab_size = vocab_size
        self.d_word = d_word
        self.use_state_gating = use_state_gating

        # Static spelling feature matrices for all valid 5-letter English words
        word_pos = np.zeros((vocab_size, 130), dtype=np.float32)
        rows = np.arange(vocab_size)
        for p in range(5):
            word_pos[rows, p * 26 + char_ids[:, p]] = 1.0

        counts = np.zeros((vocab_size, 26), dtype=np.int64)
        for p in range(5):
            counts[rows, char_ids[:, p]] += 1
        counts_clipped = np.clip(counts, 0, 3)
        word_cnt = np.zeros((vocab_size, 104), dtype=np.float32)
        for ch in range(26):
            word_cnt[rows, ch * 4 + counts_clipped[:, ch]] = 1.0

        bigrams = char_ids[:, :-1] * 26 + char_ids[:, 1:]

        self.register_buffer("word_chars", torch.from_numpy(char_ids.astype(np.int64)))
        self.register_buffer("word_bigrams", torch.from_numpy(bigrams.astype(np.int64)))
        self.register_buffer("word_pos_mat", torch.from_numpy(word_pos))  # (V, 130)
        self.register_buffer("word_cnt_mat", torch.from_numpy(word_cnt))  # (V, 104)

        # Neural word encoder: spelling (5 chars + 4 bigrams) -> dense phonotactic embedding
        self.char_emb = nn.Embedding(26, d_char)
        self.pos_emb = nn.Parameter(torch.randn(5, d_char) * 0.02)
        self.bigram_emb = nn.Embedding(26 * 26, d_bigram)

        raw_word_dim = 5 * d_char + 4 * d_bigram
        self.word_mlp = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(raw_word_dim, d_word * 2),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(d_word * 2, d_word),
            nn.LayerNorm(d_word),
        )
        # Phonotactic plausibility head learned solely from spelling (zero word-ID memorization)
        self.word_plaus_head = nn.Sequential(
            nn.Linear(d_word, d_word // 2),
            nn.GELU(),
            nn.Linear(d_word // 2, 1),
        )

        # Free neural residual query projections
        self.q_pos = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 130),
        )
        self.q_cnt = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 104),
        )
        self.q_dense = nn.Linear(d_model, d_word)
        self.plaus_gate = nn.Linear(d_model, 1)

        if self.use_state_gating:
            # Learned state-dependent Probe-vs-Solve mode gates alpha(h) in R^7
            self.mode_gates = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 7),
            )
            # Learned per-letter exploration weights modulating untested letters dynamically
            self.letter_explore_proj = nn.Linear(d_model, 26)

        # State value head (expected return) for RL & live UI telemetry
        self.value_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        self._cached_word_emb: Optional[torch.Tensor] = None
        self._cached_word_plaus: Optional[torch.Tensor] = None
        self._last_gates: Optional[torch.Tensor] = None

    def invalidate_cache(self) -> None:
        self._cached_word_emb = None
        self._cached_word_plaus = None

    def get_last_gates(self) -> Optional[Dict[str, float]]:
        """Return mean values of the 7 learned Probe-vs-Solve gates from the last forward pass."""
        if self._last_gates is None:
            return None
        vals = self._last_gates.mean(dim=0).detach().cpu().tolist()
        return {name: float(v) for name, v in zip(self.GATE_NAMES, vals)}

    def _encode_vocabulary(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if (
            not self.training
            and self._cached_word_emb is not None
            and self._cached_word_plaus is not None
        ):
            return self._cached_word_emb, self._cached_word_plaus

        c_emb = self.char_emb(self.word_chars) + self.pos_emb.unsqueeze(0)
        b_emb = self.bigram_emb(self.word_bigrams)
        raw = torch.cat([c_emb.flatten(1), b_emb.flatten(1)], dim=-1)
        phi = self.word_mlp(raw)
        plaus = self.word_plaus_head(phi).squeeze(-1)

        if not self.training:
            self._cached_word_emb = phi
            self._cached_word_plaus = plaus
        return phi, plaus

    def forward(
        self, h: torch.Tensor, constraint_vec: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_pos = self.q_pos(h)
        q_cnt = self.q_cnt(h)

        if self.use_state_gating and constraint_vec is not None:
            (
                green_pos,
                yellow_pos,
                forb_pos,
                viol_min,
                viol_max,
                untested_single,
                untested_dup,
            ) = _extract_state_modulation_features(constraint_vec)

            gates = self.mode_gates(h)  # (B, 7) — fully learned end-to-end!
            self._last_gates = gates

            a_green = gates[:, 0:1]
            a_yforb = gates[:, 1:2]
            a_forb = gates[:, 2:3]
            a_vmin = gates[:, 3:4]
            a_vmax = gates[:, 4:5]
            a_unt1 = gates[:, 5:6]
            a_unt2 = gates[:, 6:7]

            # Per-letter dynamic exploration gain (e.g., prioritizing specific letters for traps)
            bsz = h.shape[0]
            letter_gain = self.letter_explore_proj(h).unsqueeze(-1)  # (B, 26, 1)
            unt1_mod = (untested_single.view(bsz, 26, 4) * (1.0 + 0.25 * torch.tanh(letter_gain))).reshape(bsz, 104)

            q_pos = q_pos + a_green * green_pos + a_yforb * yellow_pos + a_forb * forb_pos
            q_cnt = (
                q_cnt
                + a_vmin * viol_min
                + a_vmax * viol_max
                + a_unt1 * unt1_mod
                + a_unt2 * untested_dup
            )
        else:
            self._last_gates = None

        # 1. Bilinear positional score: (B, 130) @ (130, V)
        pos_scores = q_pos @ self.word_pos_mat.T
        # 2. Bilinear letter multiplicity & exploration score: (B, 104) @ (104, V)
        cnt_scores = q_cnt @ self.word_cnt_mat.T
        # 3. Dense phonotactic & compositional word interaction
        phi, plaus = self._encode_vocabulary()
        dense_scores = (self.q_dense(h) @ phi.T) / math.sqrt(self.d_word)
        # 4. Dynamic phonotactic answer-plausibility gate
        plaus_scores = self.plaus_gate(h) * plaus.unsqueeze(0)

        logits = pos_scores + cnt_scores + dense_scores + plaus_scores
        value = self.value_proj(h).squeeze(-1)
        return logits, value
