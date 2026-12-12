"""Comprehensive neural Wordle evaluation and single-episode trace inspection."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wordlenet.data.vocab import WordleVocab
from wordlenet.engine.feedback import WIN_PATTERN, compute_feedback, decode_pattern
from wordlenet.engine.game import is_word_consistent
from wordlenet.models.encoding import encode_game_states


@dataclass
class StepTrace:
    """Rich diagnostic trace for a single neural network Wordle turn."""

    turn: int
    guess: str
    pattern: int
    tiles: Tuple[int, int, int, int, int]
    top_predictions: List[Tuple[str, float]]  # (word, probability)
    policy_entropy_bits: float
    value_estimate: float
    latency_ms: float
    is_consistent_guess: bool
    is_repeat_guess: bool


@dataclass
class EpisodeTrace:
    """Complete trace of a single Wordle game played by a neural network."""

    secret: str
    won: bool
    num_turns: int
    steps: List[StepTrace] = field(default_factory=list)


@dataclass
class EvaluationResult:
    """Aggregate benchmark metrics over a set of secret words."""

    num_games: int
    wins: int
    win_rate: float
    avg_guesses: float  # Losses counted as 7
    avg_guesses_won: float  # Conditional on solved games
    guess_distribution: Dict[str, int]  # "1".."6", "fail"
    repeat_rate: float  # Fraction of moves that repeated an earlier guess
    consistency_rate: float  # Fraction of moves (turn >= 2) consistent with all clues
    mean_latency_ms: float
    failed_words: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_games": self.num_games,
            "wins": self.wins,
            "win_rate": round(self.win_rate, 6),
            "avg_guesses": round(self.avg_guesses, 4),
            "avg_guesses_won": round(self.avg_guesses_won, 4),
            "guess_distribution": self.guess_distribution,
            "repeat_rate": round(self.repeat_rate, 6),
            "consistency_rate": round(self.consistency_rate, 6),
            "mean_latency_ms": round(self.mean_latency_ms, 3),
            "failed_words": self.failed_words,
        }


@torch.no_grad()
def predict_next_move(
    model: nn.Module,
    vocab: WordleVocab,
    history: Sequence[Tuple[str, int]],
    device: torch.device | str = "cpu",
    top_k: int = 10,
    temperature: float = 0.0,
    allow_repeats: bool = True,
) -> Dict[str, Any]:
    """Run a single neural network forward pass for `history` and return rich diagnostics.

    Strictly outputs a valid 5-letter English word from `vocab.allowed` (12,953 words).
    """
    model.eval()
    t0 = time.perf_counter()
    enc = encode_game_states([history], device=device)
    logits, value = model(enc)
    logits_1d = logits[0]

    # Optionally mask already-guessed words (off by default in pure unconstrained mode)
    eval_logits = logits_1d.clone()
    guessed_words = {g.lower() for g, _ in history}
    if not allow_repeats and guessed_words:
        for gw in guessed_words:
            if gw in vocab:
                eval_logits[vocab.encode_word(gw)] = -1e9

    probs = F.softmax(eval_logits, dim=-1)
    log_probs = F.log_softmax(eval_logits, dim=-1)
    entropy_nats = float(-(probs * log_probs).sum().item())
    entropy_bits = entropy_nats / math.log(2.0)

    if temperature > 1e-4:
        sample_probs = F.softmax(eval_logits / temperature, dim=-1)
        chosen_id = int(torch.multinomial(sample_probs, num_samples=1).item())
    else:
        chosen_id = int(torch.argmax(eval_logits).item())

    k = min(top_k, vocab.vocab_size)
    top_p, top_i = torch.topk(probs, k=k)
    top_predictions = [
        (vocab.decode_word(int(idx.item())), float(pr.item()))
        for idx, pr in zip(top_i, top_p)
    ]

    latency_ms = (time.perf_counter() - t0) * 1000.0
    chosen_word = vocab.decode_word(chosen_id)
    return {
        "word": chosen_word,
        "word_id": chosen_id,
        "top_predictions": top_predictions,
        "policy_entropy_bits": entropy_bits,
        "value_estimate": float(value[0].item()),
        "latency_ms": latency_ms,
        "is_consistent": is_word_consistent(chosen_word, history) if history else True,
        "is_repeat": chosen_word in guessed_words,
    }


@torch.no_grad()
def play_episode(
    model: nn.Module,
    vocab: WordleVocab,
    secret_word: str,
    device: torch.device | str = "cpu",
    max_turns: int = 6,
    top_k: int = 10,
    temperature: float = 0.0,
    allow_repeats: bool = True,
) -> EpisodeTrace:
    """Play a complete Wordle game against `secret_word` and record full neural diagnostics."""
    secret = secret_word.strip().lower()
    history: List[Tuple[str, int]] = []
    steps: List[StepTrace] = []

    for turn in range(1, max_turns + 1):
        pred = predict_next_move(
            model=model,
            vocab=vocab,
            history=history,
            device=device,
            top_k=top_k,
            temperature=temperature,
            allow_repeats=allow_repeats,
        )
        guess = pred["word"]
        pat = compute_feedback(guess, secret)
        steps.append(
            StepTrace(
                turn=turn,
                guess=guess,
                pattern=pat,
                tiles=decode_pattern(pat),
                top_predictions=pred["top_predictions"],
                policy_entropy_bits=pred["policy_entropy_bits"],
                value_estimate=pred["value_estimate"],
                latency_ms=pred["latency_ms"],
                is_consistent_guess=pred["is_consistent"],
                is_repeat_guess=pred["is_repeat"],
            )
        )
        history.append((guess, pat))
        if pat == WIN_PATTERN:
            return EpisodeTrace(secret=secret, won=True, num_turns=turn, steps=steps)

    return EpisodeTrace(secret=secret, won=False, num_turns=max_turns, steps=steps)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    vocab: WordleVocab,
    secret_words: Sequence[str],
    device: torch.device | str = "cpu",
    allow_repeats: bool = True,
    batch_size: int = 256,
) -> EvaluationResult:
    """Fast batched evaluation of `model` over `secret_words`."""
    model.eval()
    if hasattr(model, "head") and hasattr(model.head, "invalidate_cache"):
        model.head.invalidate_cache()

    n_games = len(secret_words)
    secrets = [w.strip().lower() for w in secret_words]
    histories: List[List[Tuple[str, int]]] = [[] for _ in range(n_games)]
    guessed_ids: List[set[int]] = [set() for _ in range(n_games)]
    won = [False] * n_games
    turns_taken = [6] * n_games
    active = list(range(n_games))

    total_moves = 0
    repeat_moves = 0
    post_turn1_moves = 0
    consistent_moves = 0
    total_infer_sec = 0.0
    total_batches_moves = 0

    for turn in range(1, 7):
        if not active:
            break
        next_active: List[int] = []
        for start in range(0, len(active), batch_size):
            chunk = active[start : start + batch_size]
            batch_hists = [histories[i] for i in chunk]
            enc = encode_game_states(batch_hists, device=device)

            t0 = time.perf_counter()
            logits, _ = model(enc)
            total_infer_sec += time.perf_counter() - t0
            total_batches_moves += len(chunk)

            if not allow_repeats:
                logits = logits.clone()
                for bi, gi in enumerate(chunk):
                    if guessed_ids[gi]:
                        for prev_id in guessed_ids[gi]:
                            logits[bi, prev_id] = -1e9

            preds = logits.argmax(dim=-1).cpu().tolist()
            for bi, gi in enumerate(chunk):
                pred_id = int(preds[bi])
                guess_word = vocab.decode_word(pred_id)
                total_moves += 1
                if pred_id in guessed_ids[gi]:
                    repeat_moves += 1
                if turn >= 2:
                    post_turn1_moves += 1
                    if is_word_consistent(guess_word, histories[gi]):
                        consistent_moves += 1

                guessed_ids[gi].add(pred_id)
                pat = compute_feedback(guess_word, secrets[gi])
                histories[gi].append((guess_word, pat))
                if pat == WIN_PATTERN:
                    won[gi] = True
                    turns_taken[gi] = turn
                else:
                    next_active.append(gi)
        active = next_active

    dist = {str(k): 0 for k in range(1, 7)}
    dist["fail"] = 0
    failed_words: List[str] = []
    solved_turns: List[int] = []
    all_turns_penalized: List[int] = []

    for i in range(n_games):
        if won[i]:
            dist[str(turns_taken[i])] += 1
            solved_turns.append(turns_taken[i])
            all_turns_penalized.append(turns_taken[i])
        else:
            dist["fail"] += 1
            failed_words.append(secrets[i])
            all_turns_penalized.append(7)

    wins = sum(won)
    return EvaluationResult(
        num_games=n_games,
        wins=wins,
        win_rate=wins / max(n_games, 1),
        avg_guesses=float(np.mean(all_turns_penalized)) if all_turns_penalized else 0.0,
        avg_guesses_won=float(np.mean(solved_turns)) if solved_turns else 0.0,
        guess_distribution=dist,
        repeat_rate=repeat_moves / max(total_moves, 1),
        consistency_rate=consistent_moves / max(post_turn1_moves, 1),
        mean_latency_ms=(total_infer_sec / max(total_batches_moves, 1)) * 1000.0,
        failed_words=failed_words,
    )
