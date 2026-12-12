"""Exact Wordle feedback rules (including duplicate letters) and vectorized pattern matrix."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

GRAY = 0
YELLOW = 1
GREEN = 2
NUM_PATTERNS = 243  # 3^5
POWERS_OF_3 = (1, 3, 9, 27, 81)
WIN_PATTERN = 242  # (2, 2, 2, 2, 2)


def encode_pattern(tiles: Sequence[int]) -> int:
    """Encode a 5-tile feedback sequence (0=gray, 1=yellow, 2=green) into [0, 242]."""
    if len(tiles) != 5:
        raise ValueError(f"Expected 5 tiles, got {len(tiles)}")
    return (
        int(tiles[0])
        + 3 * int(tiles[1])
        + 9 * int(tiles[2])
        + 27 * int(tiles[3])
        + 81 * int(tiles[4])
    )


def decode_pattern(pattern_id: int) -> Tuple[int, int, int, int, int]:
    """Decode a base-3 pattern integer in [0, 242] into a 5-tuple of tile codes."""
    p = int(pattern_id)
    t0 = p % 3
    p //= 3
    t1 = p % 3
    p //= 3
    t2 = p % 3
    p //= 3
    t3 = p % 3
    t4 = p // 3
    return (t0, t1, t2, t3, t4)


def format_pattern_emoji(pattern_id: int) -> str:
    """Format a pattern integer as Wordle square emojis."""
    mapping = {GRAY: "⬛", YELLOW: "🟨", GREEN: "🟩"}
    return "".join(mapping[t] for t in decode_pattern(pattern_id))


def compute_feedback(guess: str, secret: str) -> int:
    """Compute the exact Wordle feedback pattern for `guess` against `secret`.

    Follows official NYT Wordle duplicate-letter rules:
      1. Exact positional matches are marked GREEN first and consume secret letters.
      2. Remaining guess positions are scanned left-to-right; if the letter still has
         unused count in `secret`, it is marked YELLOW and decrements that count.
      3. All other positions are marked GRAY.
    """
    g = guess.strip().lower()
    s = secret.strip().lower()
    if len(g) != 5 or len(s) != 5:
        raise ValueError(f"Guess ({g!r}) and secret ({s!r}) must both be 5 characters.")

    tiles = [GRAY, GRAY, GRAY, GRAY, GRAY]
    remaining = [0] * 26

    # Pass 1: exact matches (GREEN)
    for i in range(5):
        if g[i] == s[i]:
            tiles[i] = GREEN
        else:
            remaining[ord(s[i]) - 97] += 1

    # Pass 2: misplaced matches (YELLOW), left-to-right
    for i in range(5):
        if tiles[i] == GRAY:
            idx = ord(g[i]) - 97
            if remaining[idx] > 0:
                tiles[i] = YELLOW
                remaining[idx] -= 1

    return encode_pattern(tiles)


def compute_pattern_table(guess_chars: np.ndarray, secret_chars: np.ndarray) -> np.ndarray:
    """Vectorized exact pattern matrix of shape (N_guesses, N_secrets), dtype uint8.

    Parameters
    ----------
    guess_chars:
        Integer array of shape (N_g, 5) with values in [0, 25].
    secret_chars:
        Integer array of shape (N_s, 5) with values in [0, 25].

    Returns
    -------
    np.ndarray
        uint8 matrix `M` where `M[i, j]` is the exact base-3 feedback pattern in [0, 242]
        for `guess i` against `secret j`.
    """
    n_g = guess_chars.shape[0]
    n_s = secret_chars.shape[0]
    table = np.empty((n_g, n_s), dtype=np.uint8)

    # Precompute per-secret letter counts: shape (26, N_s)
    secret_counts = np.zeros((26, n_s), dtype=np.int8)
    for pos in range(5):
        np.add.at(secret_counts, (secret_chars[:, pos], np.arange(n_s)), 1)

    for gi in range(n_g):
        g = guess_chars[gi]
        g0, g1, g2, g3, g4 = int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4])

        # Exact matches per position
        gr0 = secret_chars[:, 0] == g0
        gr1 = secret_chars[:, 1] == g1
        gr2 = secret_chars[:, 2] == g2
        gr3 = secret_chars[:, 3] == g3
        gr4 = secret_chars[:, 4] == g4

        t0 = np.where(gr0, 2, 0).astype(np.uint8)
        t1 = np.where(gr1, 2, 0).astype(np.uint8)
        t2 = np.where(gr2, 2, 0).astype(np.uint8)
        t3 = np.where(gr3, 2, 0).astype(np.uint8)
        t4 = np.where(gr4, 2, 0).astype(np.uint8)

        # Fast path when all 5 letters of the guess are distinct (most words!)
        if len({g0, g1, g2, g3, g4}) == 5:
            t0 = np.where((~gr0) & (secret_counts[g0] > 0), 1, t0)
            t1 = np.where((~gr1) & (secret_counts[g1] > 0), 1, t1)
            t2 = np.where((~gr2) & (secret_counts[g2] > 0), 1, t2)
            t3 = np.where((~gr3) & (secret_counts[g3] > 0), 1, t3)
            t4 = np.where((~gr4) & (secret_counts[g4] > 0), 1, t4)
        else:
            # General duplicate-letter handling
            tiles_list = [t0, t1, t2, t3, t4]
            greens_list = [gr0, gr1, gr2, gr3, gr4]
            g_list = [g0, g1, g2, g3, g4]
            rem = {}
            for pos in range(5):
                ch = g_list[pos]
                if ch not in rem:
                    rem[ch] = secret_counts[ch].copy()
                if greens_list[pos].any():
                    rem[ch] = rem[ch] - greens_list[pos].astype(np.int8)
            for pos in range(5):
                ch = g_list[pos]
                is_y = (~greens_list[pos]) & (rem[ch] > 0)
                tiles_list[pos] = np.where(is_y, 1, tiles_list[pos])
                rem[ch] = rem[ch] - is_y.astype(np.int8)
            t0, t1, t2, t3, t4 = tiles_list

        table[gi] = t0 + 3 * t1 + 9 * t2 + 27 * t3 + 81 * t4

    return table
