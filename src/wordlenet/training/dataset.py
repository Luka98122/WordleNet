"""Zero-leakage diverse Wordle trajectory dataset generator for soft-policy distillation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from wordlenet.data.vocab import WordleVocab
from wordlenet.engine.feedback import WIN_PATTERN
from wordlenet.engine.oracle import EntropyOracle
from wordlenet.models.encoding import encode_game_states_numpy


@dataclass
class TrajectoryDataset(Dataset):
    """Pre-encoded tensor dataset of Wordle game states and soft teacher policies."""

    token_chars: np.ndarray  # (N, 30) int64
    token_feedback: np.ndarray  # (N, 30) int64
    token_turns: np.ndarray  # (N, 30) int64
    token_positions: np.ndarray  # (N, 30) int64
    token_pad_mask: np.ndarray  # (N, 30) bool
    constraint_vec: np.ndarray  # (N, 657) float32
    target_ids: np.ndarray  # (N, K) int64
    target_probs: np.ndarray  # (N, K) float32
    value_targets: np.ndarray  # (N,) float32

    def __len__(self) -> int:
        return int(self.token_chars.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        return (
            torch.from_numpy(self.token_chars[idx]),
            torch.from_numpy(self.token_feedback[idx]),
            torch.from_numpy(self.token_turns[idx]),
            torch.from_numpy(self.token_positions[idx]),
            torch.from_numpy(self.token_pad_mask[idx]),
            torch.from_numpy(self.constraint_vec[idx]),
            torch.from_numpy(self.target_ids[idx]),
            torch.from_numpy(self.target_probs[idx]),
            torch.tensor(self.value_targets[idx], dtype=torch.float32),
        )

    @classmethod
    def from_samples(
        cls,
        histories: Sequence[Sequence[Tuple[str, int]]],
        target_ids: np.ndarray,
        target_probs: np.ndarray,
        value_targets: np.ndarray,
    ) -> "TrajectoryDataset":
        tc, tf, tt, tp, pm, cv = encode_game_states_numpy(histories)
        return cls(
            token_chars=tc,
            token_feedback=tf,
            token_turns=tt,
            token_positions=tp,
            token_pad_mask=pm,
            constraint_vec=cv,
            target_ids=target_ids,
            target_probs=target_probs,
            value_targets=value_targets,
        )

    @classmethod
    def concat(cls, datasets: Sequence["TrajectoryDataset"]) -> "TrajectoryDataset":
        return cls(
            token_chars=np.concatenate([d.token_chars for d in datasets], axis=0),
            token_feedback=np.concatenate([d.token_feedback for d in datasets], axis=0),
            token_turns=np.concatenate([d.token_turns for d in datasets], axis=0),
            token_positions=np.concatenate([d.token_positions for d in datasets], axis=0),
            token_pad_mask=np.concatenate([d.token_pad_mask for d in datasets], axis=0),
            constraint_vec=np.concatenate([d.constraint_vec for d in datasets], axis=0),
            target_ids=np.concatenate([d.target_ids for d in datasets], axis=0),
            target_probs=np.concatenate([d.target_probs for d in datasets], axis=0),
            value_targets=np.concatenate([d.value_targets for d in datasets], axis=0),
        )


def _pad_soft_target(ids: np.ndarray, probs: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pad variable-length soft target (e.g. when |C_t| <= 2) to fixed width `top_k`."""
    out_ids = np.zeros(top_k, dtype=np.int64)
    out_probs = np.zeros(top_k, dtype=np.float32)
    n = min(len(ids), top_k)
    out_ids[:n] = ids[:n]
    out_probs[:n] = probs[:n]
    s = float(out_probs.sum())
    if s > 0:
        out_probs /= s
    return out_ids, out_probs


def generate_distillation_dataset(
    vocab: WordleVocab,
    oracle: EntropyOracle,
    train_answer_ids: np.ndarray,
    num_episodes: int = 16000,
    top_k: int = 12,
    teacher_temp: float = 0.08,
    optimal_only: bool = False,
    seed: int = 42,
) -> TrajectoryDataset:
    """Generate a diverse, zero-leakage distillation dataset strictly from `train_answer_ids`.

    Crucially, BOTH the secret answers and the EntropyOracle's candidate pool are restricted
    exclusively to `train_answer_ids` so held-out validation/test words are never leaked into
    either states or entropy targets.

    When `optimal_only=False` (default), trajectories span three regimes:
      - 45% Near-optimal rollouts (top-K stochastic openings, sharp teacher play)
      - 35% Exploratory rollouts (random valid opening word(s), then teacher recovery)
      - 20% Noisy mid-game rollouts (occasional suboptimal turn to prevent covariate shift)
    """
    rng = np.random.default_rng(seed)
    train_pool = np.asarray(train_answer_ids, dtype=np.int64)
    n_train = len(train_pool)

    # Precompute turn-0 teacher soft policy strictly over train_pool
    init_scores = oracle.score_all_words(train_pool)
    top_open_k = 32
    top_open_idx = np.argpartition(init_scores, -top_open_k)[-top_open_k:]
    top_open_idx = top_open_idx[np.argsort(-init_scores[top_open_idx])]
    init_ids_raw, init_probs_raw = oracle.soft_policy_topk(
        train_pool, top_k=top_k, temperature=teacher_temp
    )
    init_ids, init_probs = _pad_soft_target(init_ids_raw, init_probs_raw, top_k)
    init_best_id = int(init_ids_raw[0])

    # Cache turn-1 teacher targets for the optimal opener to accelerate generation dramatically!
    turn1_cache: dict[tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    histories: List[List[Tuple[str, int]]] = []
    t_ids_list: List[np.ndarray] = []
    t_probs_list: List[np.ndarray] = []
    val_list: List[float] = []

    for ep in range(num_episodes):
        # Cycle through every training secret word evenly, then sample randomly
        if ep < n_train:
            secret_ans_id = int(train_pool[ep])
        else:
            secret_ans_id = int(train_pool[rng.integers(0, n_train)])

        if optimal_only:
            regime = "optimal"
        else:
            r = rng.random()
            if r < 0.60:
                regime = "near_optimal"
            elif r < 0.85:
                regime = "random_open"
            else:
                regime = "noisy_mid"

        cands = train_pool.copy()
        hist: List[Tuple[str, int]] = []
        ep_states: List[Tuple[List[Tuple[str, int]], np.ndarray, np.ndarray]] = []

        for turn in range(6):
            # Query exact teacher soft policy on current state (over train_pool candidates ONLY)
            if turn == 0:
                t_ids, t_probs = init_ids, init_probs
            elif turn == 1 and len(hist) == 1:
                cache_key = (vocab.encode_word(hist[0][0]), hist[0][1])
                cached = turn1_cache.get(cache_key)
                if cached is None:
                    raw_i, raw_p = oracle.soft_policy_topk(
                        cands, top_k=top_k, temperature=teacher_temp
                    )
                    cached = _pad_soft_target(raw_i, raw_p, top_k)
                    if len(turn1_cache) < 40000:
                        turn1_cache[cache_key] = cached
                t_ids, t_probs = cached
            else:
                raw_i, raw_p = oracle.soft_policy_topk(
                    cands, top_k=top_k, temperature=teacher_temp
                )
                t_ids, t_probs = _pad_soft_target(raw_i, raw_p, top_k)

            ep_states.append((list(hist), t_ids, t_probs))

            # Choose the executed move according to rollout regime
            if regime == "optimal":
                guess_id = init_best_id if turn == 0 else int(t_ids[0])
            elif regime == "near_optimal":
                if turn == 0:
                    # Mix optimal opener (50%) and top-32 strong openers (50%)
                    if rng.random() < 0.50:
                        guess_id = init_best_id
                    else:
                        guess_id = int(top_open_idx[rng.integers(0, len(top_open_idx))])
                elif turn == 1 and len(cands) > 2 and rng.random() < 0.40:
                    guess_id = int(rng.choice(t_ids, p=t_probs))
                else:
                    guess_id = int(t_ids[0])
            elif regime == "random_open":
                if turn == 0:
                    guess_id = int(rng.integers(0, vocab.vocab_size))
                elif turn == 1 and rng.random() < 0.25 and len(cands) > 3:
                    guess_id = int(rng.integers(0, vocab.vocab_size))
                else:
                    guess_id = int(t_ids[0])
            else:  # noisy_mid
                if turn == 0:
                    guess_id = int(top_open_idx[rng.integers(0, len(top_open_idx))])
                elif len(cands) > 2 and rng.random() < 0.35:
                    if rng.random() < 0.7:
                        guess_id = int(rng.choice(t_ids, p=t_probs))
                    else:
                        # Pick a consistent candidate directly (mimicking naive greedy neural mistake)
                        guess_id = int(vocab.answer_vocab_ids[cands[rng.integers(0, len(cands))]])
                else:
                    guess_id = int(t_ids[0])

            pat = int(oracle.pattern_table[guess_id, secret_ans_id])
            hist.append((vocab.decode_word(guess_id), pat))

            if pat == WIN_PATTERN:
                total_turns = turn + 1
                # Assign calibrated remaining-turns value target for each state in this episode
                for idx_s, (h_s, ids_s, pr_s) in enumerate(ep_states):
                    rem = total_turns - idx_s
                    val = float(1.5 - 0.35 * rem)
                    histories.append(h_s)
                    t_ids_list.append(ids_s)
                    t_probs_list.append(pr_s)
                    val_list.append(val)
                break

            cands = oracle.filter_candidates(cands, guess_id, pat)
            if len(cands) == 0:
                break
        else:
            # Unsolved episode: still record states with lower value target
            for h_s, ids_s, pr_s in ep_states:
                histories.append(h_s)
                t_ids_list.append(ids_s)
                t_probs_list.append(pr_s)
                val_list.append(-1.5)

    return TrajectoryDataset.from_samples(
        histories=histories,
        target_ids=np.stack(t_ids_list, axis=0),
        target_probs=np.stack(t_probs_list, axis=0),
        value_targets=np.array(val_list, dtype=np.float32),
    )


def collect_dagger_dataset(
    model: torch.nn.Module,
    vocab: WordleVocab,
    oracle: EntropyOracle,
    train_answer_ids: np.ndarray,
    device: torch.device | str = "cpu",
    top_k: int = 12,
    teacher_temp: float = 0.08,
    max_states: int = 8000,
    seed: int = 123,
) -> Optional[TrajectoryDataset]:
    """Roll out the student neural network on training words and query teacher on visited states (DAgger).

    Strictly uses only `train_answer_ids` so zero validation/test leakage occurs.
    """
    from wordlenet.models.encoding import encode_game_states

    model.eval()
    if hasattr(model, "head") and hasattr(model.head, "invalidate_cache"):
        model.head.invalidate_cache()

    rng = np.random.default_rng(seed)
    train_pool = np.asarray(train_answer_ids, dtype=np.int64)
    order = rng.permutation(train_pool)

    histories: List[List[Tuple[str, int]]] = []
    t_ids_list: List[np.ndarray] = []
    t_probs_list: List[np.ndarray] = []
    val_list: List[float] = []

    with torch.no_grad():
        for secret_ans_id in order:
            if len(histories) >= max_states:
                break
            cands = train_pool.copy()
            hist: List[Tuple[str, int]] = []
            guessed_ids: set[int] = set()

            for turn in range(6):
                batch = encode_game_states([hist], device=device)
                logits, _ = model(batch)
                logits_1d = logits[0]
                # Evaluate raw student choice (and prevent infinite loop on exact repeat)
                pred_id = int(torch.argmax(logits_1d).item())

                # Query teacher on this exact student-visited state
                raw_i, raw_p = oracle.soft_policy_topk(
                    cands, top_k=top_k, temperature=teacher_temp
                )
                t_ids, t_probs = _pad_soft_target(raw_i, raw_p, top_k)

                # Prioritize collecting states where student disagrees with teacher OR repeats!
                if pred_id != int(t_ids[0]) or turn >= 1:
                    histories.append(list(hist))
                    t_ids_list.append(t_ids)
                    t_probs_list.append(t_probs)
                    val_list.append(float(1.5 - 0.35 * max(1, 5 - turn)))

                # Step with student's move (avoid repeat freeze so we see deeper recovery states)
                if pred_id in guessed_ids:
                    sorted_ids = torch.argsort(logits_1d, descending=True).tolist()
                    for cand_g in sorted_ids:
                        if cand_g not in guessed_ids:
                            pred_id = cand_g
                            break
                guessed_ids.add(pred_id)

                pat = int(oracle.pattern_table[pred_id, int(secret_ans_id)])
                hist.append((vocab.decode_word(pred_id), pat))
                if pat == WIN_PATTERN:
                    break
                cands = oracle.filter_candidates(cands, pred_id, pat)
                if len(cands) == 0:
                    break

    if not histories:
        return None

    return TrajectoryDataset.from_samples(
        histories=histories,
        target_ids=np.stack(t_ids_list, axis=0),
        target_probs=np.stack(t_probs_list, axis=0),
        value_targets=np.array(val_list, dtype=np.float32),
    )
