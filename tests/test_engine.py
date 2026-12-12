"""Exhaustive unit tests for Wordle feedback, duplicate-letter rules, constraints, and oracle."""

import numpy as np
import pytest

from wordlenet.data.vocab import load_vocab
from wordlenet.engine.feedback import (
    GRAY,
    GREEN,
    WIN_PATTERN,
    YELLOW,
    compute_feedback,
    compute_pattern_table,
    decode_pattern,
    encode_pattern,
)
from wordlenet.engine.game import WordleGame, extract_constraints, is_word_consistent
from wordlenet.engine.oracle import EntropyOracle


@pytest.mark.parametrize(
    "guess,secret,expected",
    [
        ("crane", "crane", (GREEN, GREEN, GREEN, GREEN, GREEN)),
        ("geese", "crepe", (GRAY, GRAY, GREEN, GRAY, GREEN)),
        ("speed", "abide", (GRAY, GRAY, YELLOW, GRAY, YELLOW)),
        ("speed", "erase", (YELLOW, GRAY, YELLOW, YELLOW, GRAY)),
        ("mamma", "maxim", (GREEN, GREEN, YELLOW, GRAY, GRAY)),
        ("allee", "eagle", (YELLOW, YELLOW, GRAY, YELLOW, GREEN)),
        ("sissy", "mushy", (GRAY, GRAY, GREEN, GRAY, GREEN)),
        ("aaaaa", "bbbbb", (GRAY, GRAY, GRAY, GRAY, GRAY)),
    ],
)
def test_duplicate_letter_feedback_rules(guess: str, secret: str, expected: tuple[int, ...]) -> None:
    pat = compute_feedback(guess, secret)
    assert decode_pattern(pat) == expected
    assert encode_pattern(expected) == pat


def test_vectorized_pattern_table_matches_scalar_exact() -> None:
    vocab = load_vocab()
    rng = np.random.default_rng(123)
    g_idx = rng.choice(vocab.vocab_size, size=150, replace=False)
    s_idx = rng.choice(vocab.num_answers, size=150, replace=False)

    table = compute_pattern_table(vocab.char_ids[g_idx], vocab.answer_char_ids[s_idx])
    assert table.shape == (150, 150)

    for i, gi in enumerate(g_idx[:25]):
        for j, si in enumerate(s_idx[:25]):
            assert int(table[i, j]) == compute_feedback(vocab.allowed[gi], vocab.answers[si])


def test_constraint_extraction_duplicate_bounds() -> None:
    # Guess GEESE against CREPE -> (GRAY, GRAY, GREEN, GRAY, GREEN)
    # Exact deduction: secret has AT LEAST 2 E's and AT MOST 2 E's!
    pat = compute_feedback("geese", "crepe")
    cs = extract_constraints([("geese", pat)])
    e_idx = ord("e") - 97
    g_idx = ord("g") - 97
    s_idx = ord("s") - 97

    assert cs.min_count[e_idx] == 2.0
    assert cs.max_count[e_idx] == 2.0
    assert cs.max_count[g_idx] == 0.0
    assert cs.max_count[s_idx] == 0.0
    assert cs.green_pos[2, e_idx] == 1.0
    assert cs.green_pos[4, e_idx] == 1.0
    assert is_word_consistent("crepe", [("geese", pat)])
    assert not is_word_consistent("geese", [("geese", pat)])


def test_wordle_game_lifecycle() -> None:
    game = WordleGame(secret="crane")
    assert not game.is_won
    assert not game.is_over
    r1 = game.step("soare")
    assert r1.pattern != WIN_PATTERN
    assert game.num_turns == 1
    r2 = game.step("crane")
    assert r2.pattern == WIN_PATTERN
    assert game.is_won
    assert game.is_over


def test_oracle_solves_sample_words() -> None:
    vocab = load_vocab()
    oracle = EntropyOracle(vocab)
    for w in ["crane", "mummy", "wight", "quart", "jazzy"]:
        won, turns, _ = oracle.solve(w)
        assert won
        assert 1 <= turns <= 6
