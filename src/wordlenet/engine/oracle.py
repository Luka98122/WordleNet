"""Fast vectorized Information-Theoretic Entropy Oracle for Wordle.

Used both as:
  1. The exact information-theoretic teacher for Stage-1 soft-policy distillation.
  2. The analytical baseline benchmark in our research paper.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from wordlenet.data.vocab import WordleVocab
from wordlenet.engine.feedback import NUM_PATTERNS, compute_pattern_table


class EntropyOracle:
    """Computes exact Shannon entropy and expected information gain over all 12,953 words."""

    def __init__(
        self,
        vocab: WordleVocab,
        cache_path: Optional[Path] = None,
        candidate_bonus: float = 0.5,
    ) -> None:
        self.vocab = vocab
        self.candidate_bonus = candidate_bonus

        if cache_path is not None and cache_path.exists():
            self.pattern_table = np.load(cache_path)
            if self.pattern_table.shape != (vocab.vocab_size, vocab.num_answers):
                self.pattern_table = compute_pattern_table(vocab.char_ids, vocab.answer_char_ids)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, self.pattern_table)
        else:
            self.pattern_table = compute_pattern_table(vocab.char_ids, vocab.answer_char_ids)
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, self.pattern_table)

        # Precompute turn-0 utility vector once for speed
        all_candidates = np.arange(vocab.num_answers, dtype=np.int64)
        self._initial_utilities = self.score_all_words(all_candidates)
        self._initial_best_id = int(np.argmax(self._initial_utilities))

    def filter_candidates(
        self,
        candidate_ans_ids: np.ndarray,
        guess_vocab_id: int,
        pattern: int,
    ) -> np.ndarray:
        """Filter remaining candidate answer indices given `(guess_vocab_id, pattern)`."""
        matches = self.pattern_table[guess_vocab_id, candidate_ans_ids] == pattern
        return candidate_ans_ids[matches]

    def candidates_from_history(self, history: Sequence[Tuple[str, int]]) -> np.ndarray:
        """Compute all remaining consistent answer indices from a full game history."""
        cands = np.arange(self.vocab.num_answers, dtype=np.int64)
        for guess, pat in history:
            gid = self.vocab.encode_word(guess)
            cands = self.filter_candidates(cands, gid, pat)
        return cands

    def score_all_words(self, candidate_ans_ids: np.ndarray) -> np.ndarray:
        """Compute information-theoretic utility U(w | C_t) for every valid 5-letter word.

        Utility:
          - If |C_t| == 1: assigns high utility to the sole remaining candidate.
          - If |C_t| == 2: assigns high utility to the two remaining candidates (guaranteed <=2).
          - If |C_t| >= 3:
                U(w | C_t) = H(w | C_t) + candidate_bonus * P(w is secret | C_t)
            balancing Shannon entropy H(w | C_t) (in bits) with immediate-win probability.
        """
        n_c = len(candidate_ans_ids)
        n_v = self.vocab.vocab_size

        if n_c == 0:
            return np.zeros(n_v, dtype=np.float32)

        if n_c <= 2:
            scores = np.full(n_v, -10.0, dtype=np.float32)
            cand_vocab_ids = self.vocab.answer_vocab_ids[candidate_ans_ids]
            scores[cand_vocab_ids] = 10.0
            return scores

        # Submatrix of patterns: shape (N_v, N_c), uint8 in [0..242]
        sub = self.pattern_table[:, candidate_ans_ids]

        # Fast vectorized histogram per row using flat offsets
        # row_offsets = arange(N_v) * 243 -> bincount over N_v * 243 bins
        offsets = (np.arange(n_v, dtype=np.int32) * NUM_PATTERNS)[:, None]
        flat = (sub.astype(np.int32) + offsets).ravel()
        counts = np.bincount(flat, minlength=n_v * NUM_PATTERNS).reshape(n_v, NUM_PATTERNS)

        # Shannon entropy H(w | C_t) = log2(N_c) - (1 / N_c) * sum(c * log2(c))
        # Using lookup table for c * log2(c) avoids computing log2 on zeros!
        c_vals = np.arange(n_c + 1, dtype=np.float64)
        clogc = np.zeros(n_c + 1, dtype=np.float64)
        clogc[1:] = c_vals[1:] * np.log2(c_vals[1:])
        entropies = np.log2(n_c) - clogc[counts].sum(axis=1) / float(n_c)

        # Immediate win probability bonus for remaining valid candidates
        scores = entropies.astype(np.float32)
        cand_vocab_ids = self.vocab.answer_vocab_ids[candidate_ans_ids]
        scores[cand_vocab_ids] += np.float32(self.candidate_bonus / float(n_c))
        return scores

    def best_guess(self, candidate_ans_ids: np.ndarray) -> int:
        """Return vocab index of the optimal 1-step entropy word."""
        if len(candidate_ans_ids) == self.vocab.num_answers:
            return self._initial_best_id
        scores = self.score_all_words(candidate_ans_ids)
        return int(np.argmax(scores))

    def soft_policy_topk(
        self,
        candidate_ans_ids: np.ndarray,
        top_k: int = 16,
        temperature: float = 0.08,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (top_k_word_ids, probabilities) soft teacher policy over valid words.

        When |C_t| <= 2, places uniform mass strictly on the remaining candidate(s).
        Otherwise applies a temperature-scaled Boltzmann distribution over the top-K
        highest-utility words (capturing near-optimal probing and exploitation moves).
        """
        n_c = len(candidate_ans_ids)
        if n_c == 0:
            # Fallback to initial distribution if secret was outside official answers
            scores = self._initial_utilities
        elif n_c <= 2:
            cand_vocab_ids = self.vocab.answer_vocab_ids[candidate_ans_ids].astype(np.int64)
            probs = np.full(n_c, 1.0 / n_c, dtype=np.float32)
            return cand_vocab_ids, probs
        elif n_c == self.vocab.num_answers:
            scores = self._initial_utilities
        else:
            scores = self.score_all_words(candidate_ans_ids)

        k = min(top_k, len(scores))
        top_idx = np.argpartition(scores, -k)[-k:]
        top_scores = scores[top_idx]
        order = np.argsort(-top_scores)
        top_idx = top_idx[order].astype(np.int64)
        top_scores = top_scores[order].astype(np.float64)

        scaled = (top_scores - top_scores[0]) / max(temperature, 1e-6)
        exp_s = np.exp(np.clip(scaled, -50.0, 0.0))
        probs = (exp_s / exp_s.sum()).astype(np.float32)
        return top_idx, probs

    def solve(self, secret_word: str, max_turns: int = 6) -> Tuple[bool, int, list[Tuple[str, int]]]:
        """Play a full game against `secret_word` using the greedy entropy oracle."""
        s = secret_word.strip().lower()
        cands = np.arange(self.vocab.num_answers, dtype=np.int64)
        history: list[Tuple[str, int]] = []
        ans_id = self.vocab.answer_to_ans_id.get(s)

        for turn in range(1, max_turns + 1):
            gid = self.best_guess(cands)
            guess = self.vocab.decode_word(gid)
            if ans_id is not None:
                pat = int(self.pattern_table[gid, ans_id])
            else:
                from wordlenet.engine.feedback import compute_feedback

                pat = compute_feedback(guess, s)
            history.append((guess, pat))
            if pat == 242:
                return True, turn, history
            cands = self.filter_candidates(cands, gid, pat)
            if len(cands) == 0:
                break
        return False, max_turns, history
