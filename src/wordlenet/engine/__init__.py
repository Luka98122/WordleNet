"""Exact Wordle game mechanics, pattern matrix, and information-theoretic oracle."""

from wordlenet.engine.feedback import (
    GRAY,
    GREEN,
    NUM_PATTERNS,
    WIN_PATTERN,
    YELLOW,
    compute_feedback,
    compute_pattern_table,
    decode_pattern,
    encode_pattern,
    format_pattern_emoji,
)
from wordlenet.engine.game import (
    ConstraintState,
    WordleGame,
    extract_constraints,
    is_word_consistent,
)
from wordlenet.engine.oracle import EntropyOracle

__all__ = [
    "GRAY",
    "YELLOW",
    "GREEN",
    "NUM_PATTERNS",
    "WIN_PATTERN",
    "compute_feedback",
    "compute_pattern_table",
    "encode_pattern",
    "decode_pattern",
    "format_pattern_emoji",
    "ConstraintState",
    "WordleGame",
    "extract_constraints",
    "is_word_consistent",
    "EntropyOracle",
]
