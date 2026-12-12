"""Convert observable Wordle game states into batched PyTorch tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import torch

from wordlenet.engine.feedback import decode_pattern
from wordlenet.engine.game import extract_constraints

MAX_HISTORY_TURNS = 6
SEQ_LEN = MAX_HISTORY_TURNS * 5  # 30 tile positions across up to 6 turns
PAD_CHAR_ID = 26
PAD_FEEDBACK_ID = 3
PAD_TURN_ID = 6

# 5*26 (green) + 5*26 (yellow) + 5*26 (forbidden) + 26*4 (min_cnt) + 26*5 (max_cnt) + 26 (tried) + 7 (turn)
CONSTRAINT_DIM = 130 + 130 + 130 + 104 + 130 + 26 + 7  # = 657


@dataclass
class EncodedBatch:
    """Batched tensor representation of observable Wordle game states."""

    token_chars: torch.Tensor  # (B, 30) int64 in [0..26]
    token_feedback: torch.Tensor  # (B, 30) int64 in [0..3]
    token_turns: torch.Tensor  # (B, 30) int64 in [0..6]
    token_positions: torch.Tensor  # (B, 30) int64 in [0..4]
    token_pad_mask: torch.Tensor  # (B, 30) bool (True = padded)
    constraint_vec: torch.Tensor  # (B, 657) float32

    def to(self, device: torch.device | str) -> "EncodedBatch":
        return EncodedBatch(
            token_chars=self.token_chars.to(device),
            token_feedback=self.token_feedback.to(device),
            token_turns=self.token_turns.to(device),
            token_positions=self.token_positions.to(device),
            token_pad_mask=self.token_pad_mask.to(device),
            constraint_vec=self.constraint_vec.to(device),
        )


def encode_single_constraint_vec(history: Sequence[Tuple[str, int]]) -> np.ndarray:
    """Encode observable game history into the 657-dim exact constraint vector."""
    cs = extract_constraints(history)
    min_oh = np.zeros((26, 4), dtype=np.float32)
    min_idx = np.clip(cs.min_count.astype(np.int64), 0, 3)
    min_oh[np.arange(26), min_idx] = 1.0

    max_oh = np.zeros((26, 5), dtype=np.float32)
    max_idx = np.clip(cs.max_count.astype(np.int64), 0, 4)
    max_oh[np.arange(26), max_idx] = 1.0

    turn_oh = np.zeros(7, dtype=np.float32)
    turn_oh[min(cs.num_turns, 6)] = 1.0

    return np.concatenate(
        [
            cs.green_pos.ravel(),
            cs.yellow_pos.ravel(),
            cs.forbidden_pos.ravel(),
            min_oh.ravel(),
            max_oh.ravel(),
            cs.tried_letter,
            turn_oh,
        ],
        axis=0,
    )


def encode_game_states_numpy(
    histories: Sequence[Sequence[Tuple[str, int]]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy encoding of a batch of Wordle game histories."""
    bsz = len(histories)
    token_chars = np.full((bsz, SEQ_LEN), PAD_CHAR_ID, dtype=np.int64)
    token_feedback = np.full((bsz, SEQ_LEN), PAD_FEEDBACK_ID, dtype=np.int64)
    token_turns = np.full((bsz, SEQ_LEN), PAD_TURN_ID, dtype=np.int64)
    token_positions = np.tile(np.arange(5, dtype=np.int64), (bsz, MAX_HISTORY_TURNS))
    token_pad_mask = np.ones((bsz, SEQ_LEN), dtype=bool)
    constraint_vec = np.empty((bsz, CONSTRAINT_DIM), dtype=np.float32)

    for bi, hist in enumerate(histories):
        truncated = hist[:MAX_HISTORY_TURNS]
        for ti, (guess, pat) in enumerate(truncated):
            g = guess.lower()
            tiles = decode_pattern(pat)
            base = ti * 5
            for p in range(5):
                token_chars[bi, base + p] = ord(g[p]) - 97
                token_feedback[bi, base + p] = tiles[p]
                token_turns[bi, base + p] = ti
                token_pad_mask[bi, base + p] = False
        constraint_vec[bi] = encode_single_constraint_vec(truncated)

    return (
        token_chars,
        token_feedback,
        token_turns,
        token_positions,
        token_pad_mask,
        constraint_vec,
    )


def encode_game_states(
    histories: Sequence[Sequence[Tuple[str, int]]],
    device: torch.device | str = "cpu",
) -> EncodedBatch:
    """Encode a batch of game histories directly into an `EncodedBatch` on `device`."""
    tc, tf, tt, tp, pm, cv = encode_game_states_numpy(histories)
    return EncodedBatch(
        token_chars=torch.from_numpy(tc).to(device),
        token_feedback=torch.from_numpy(tf).to(device),
        token_turns=torch.from_numpy(tt).to(device),
        token_positions=torch.from_numpy(tp).to(device),
        token_pad_mask=torch.from_numpy(pm).to(device),
        constraint_vec=torch.from_numpy(cv).to(device),
    )
