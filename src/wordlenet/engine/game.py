"""Wordle game state machine and exact observable constraint extractor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from wordlenet.engine.feedback import (
    GREEN,
    WIN_PATTERN,
    YELLOW,
    compute_feedback,
    decode_pattern,
)


@dataclass
class TurnRecord:
    """One completed turn consisting of a valid 5-letter guess and its base-3 pattern."""

    guess: str
    pattern: int

    @property
    def tiles(self) -> Tuple[int, int, int, int, int]:
        return decode_pattern(self.pattern)


@dataclass
class ConstraintState:
    """Exact symbolic summary extracted strictly from observable game history.

    This contains zero knowledge of the secret word or candidate dictionary; it is
    a pure deterministic transformation of the observed (guess, feedback) pairs.
    """

    green_pos: np.ndarray  # (5, 26) float32: confirmed green letter at position
    yellow_pos: np.ndarray  # (5, 26) float32: yellow at position (letter present, NOT here)
    forbidden_pos: np.ndarray  # (5, 26) float32: letter definitely NOT at position
    min_count: np.ndarray  # (26,) float32: exact lower bound on letter multiplicity [0..5]
    max_count: np.ndarray  # (26,) float32: exact upper bound on letter multiplicity [0..5]
    tried_letter: np.ndarray  # (26,) float32: letter appeared in at least one guess
    num_turns: int  # number of completed turns in [0, 6]


def extract_constraints(history: Sequence[Tuple[str, int]]) -> ConstraintState:
    """Derive exact per-slot and per-letter multiplicity bounds from game history."""
    green_pos = np.zeros((5, 26), dtype=np.float32)
    yellow_pos = np.zeros((5, 26), dtype=np.float32)
    forbidden_pos = np.zeros((5, 26), dtype=np.float32)
    min_count = np.zeros(26, dtype=np.float32)
    max_count = np.full(26, 5.0, dtype=np.float32)
    tried_letter = np.zeros(26, dtype=np.float32)

    for guess, pattern in history:
        tiles = decode_pattern(pattern)
        g = guess.lower()
        non_gray_counts = np.zeros(26, dtype=np.int32)
        has_gray = np.zeros(26, dtype=bool)

        for pos in range(5):
            ch = ord(g[pos]) - 97
            t = tiles[pos]
            tried_letter[ch] = 1.0
            if t == GREEN:
                green_pos[pos, ch] = 1.0
                # If a letter is green here, all other letters are forbidden here
                forbidden_pos[pos, :] = 1.0
                forbidden_pos[pos, ch] = 0.0
                non_gray_counts[ch] += 1
            elif t == YELLOW:
                yellow_pos[pos, ch] = 1.0
                forbidden_pos[pos, ch] = 1.0
                non_gray_counts[ch] += 1
            else:
                forbidden_pos[pos, ch] = 1.0
                has_gray[ch] = True

        # Update exact lower and upper multiplicity bounds for every letter in this guess
        for ch in range(26):
            if non_gray_counts[ch] > min_count[ch]:
                min_count[ch] = float(non_gray_counts[ch])
            if has_gray[ch]:
                # Seeing a gray tile for `ch` bounds total occurrences at `non_gray_counts[ch]`
                if non_gray_counts[ch] < max_count[ch]:
                    max_count[ch] = float(non_gray_counts[ch])

    # Any letter whose max_count == 0 is forbidden at every position
    eliminated = max_count <= 0.5
    forbidden_pos[:, eliminated] = 1.0

    # Preserve confirmed greens cleanly
    for pos in range(5):
        if green_pos[pos].sum() > 0:
            g_ch = int(np.argmax(green_pos[pos]))
            forbidden_pos[pos, :] = 1.0
            forbidden_pos[pos, g_ch] = 0.0

    return ConstraintState(
        green_pos=green_pos,
        yellow_pos=yellow_pos,
        forbidden_pos=forbidden_pos,
        min_count=min_count,
        max_count=max_count,
        tried_letter=tried_letter,
        num_turns=len(history),
    )


def is_word_consistent(word: str, history: Sequence[Tuple[str, int]]) -> bool:
    """Return True iff `word` produces the exact observed feedback for every past guess."""
    w = word.strip().lower()
    for guess, pattern in history:
        if compute_feedback(guess, w) != pattern:
            return False
    return True


@dataclass
class WordleGame:
    """Stateful Wordle episode container."""

    secret: Optional[str] = None
    max_turns: int = 6
    turns: List[TurnRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.secret is not None:
            self.secret = self.secret.strip().lower()
            if len(self.secret) != 5 or not self.secret.isalpha():
                raise ValueError(f"Secret word must be 5 alphabetic letters, got {self.secret!r}")

    @property
    def history(self) -> List[Tuple[str, int]]:
        return [(t.guess, t.pattern) for t in self.turns]

    @property
    def num_turns(self) -> int:
        return len(self.turns)

    @property
    def is_won(self) -> bool:
        return len(self.turns) > 0 and self.turns[-1].pattern == WIN_PATTERN

    @property
    def is_over(self) -> bool:
        return self.is_won or len(self.turns) >= self.max_turns

    def step(self, guess: str, pattern: Optional[int] = None) -> TurnRecord:
        """Apply a guess (computing feedback against `secret` if `pattern` is omitted)."""
        if self.is_over:
            raise RuntimeError("Game is already over.")
        g = guess.strip().lower()
        if pattern is None:
            if self.secret is None:
                raise ValueError("Either `secret` or explicit `pattern` must be provided.")
            pattern = compute_feedback(g, self.secret)
        rec = TurnRecord(guess=g, pattern=int(pattern))
        self.turns.append(rec)
        return rec
