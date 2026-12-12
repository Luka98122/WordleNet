"""Stage 2: Self-play Reinforcement Learning (PPO with KL anchoring) and Pure-RL baseline."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wordlenet.data.vocab import WordleVocab
from wordlenet.engine.feedback import GREEN, WIN_PATTERN, YELLOW, compute_feedback, decode_pattern
from wordlenet.engine.oracle import EntropyOracle
from wordlenet.models.encoding import EncodedBatch, encode_game_states
from wordlenet.training.evaluate import evaluate_model


@dataclass
class RLConfig:
    iterations: int = 40
    episodes_per_iter: int = 256
    ppo_epochs: int = 3
    minibatch_size: int = 256
    lr: float = 1.5e-4
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    vf_coef: float = 0.4
    ent_coef: float = 0.005
    kl_coef: float = 0.04  # KL anchor to Stage-1 reference policy (0.0 for pure RL from scratch)
    grad_clip: float = 0.8
    eval_every: int = 5
    temperature: float = 1.0
    seed: int = 77


def _collect_rollout_batch(
    model: nn.Module,
    ref_model: Optional[nn.Module],
    vocab: WordleVocab,
    train_words: Sequence[str],
    num_episodes: int,
    rng: np.random.Generator,
    oracle: Optional[EntropyOracle] = None,
    device: torch.device | str = "cpu",
    temperature: float = 1.0,
) -> Dict[str, Any]:
    """Run `num_episodes` parallel self-play Wordle episodes strictly on `train_words`."""
    model.eval()
    if hasattr(model, "head") and hasattr(model.head, "invalidate_cache"):
        model.head.invalidate_cache()

    secrets = [train_words[int(i)] for i in rng.integers(0, len(train_words), size=num_episodes)]
    secret_ans_ids = [vocab.answer_to_ans_id.get(s) for s in secrets]

    active = list(range(num_episodes))
    histories: List[List[Tuple[str, int]]] = [[] for _ in range(num_episodes)]
    guessed_sets: List[set[int]] = [set() for _ in range(num_episodes)]
    known_greens: List[set[int]] = [set() for _ in range(num_episodes)]
    known_letters: List[set[str]] = [set() for _ in range(num_episodes)]

    # Per-episode trajectory buffers
    ep_states: List[List[List[Tuple[str, int]]]] = [[] for _ in range(num_episodes)]
    ep_actions: List[List[int]] = [[] for _ in range(num_episodes)]
    ep_logprobs: List[List[float]] = [[] for _ in range(num_episodes)]
    ep_values: List[List[float]] = [[] for _ in range(num_episodes)]
    ep_rewards: List[List[float]] = [[] for _ in range(num_episodes)]
    ep_won = [False] * num_episodes
    ep_turns = [6] * num_episodes

    with torch.no_grad():
        for turn in range(6):
            if not active:
                break
            batch_hists = [histories[i] for i in active]
            enc = encode_game_states(batch_hists, device=device)
            logits, values = model(enc)
            scaled_logits = logits / max(temperature, 1e-4)
            log_probs_all = F.log_softmax(scaled_logits, dim=-1)
            probs = log_probs_all.exp()

            actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
            chosen_lp = log_probs_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)

            next_active: List[int] = []
            for bi, ep_i in enumerate(active):
                act = int(actions[bi].item())
                lp = float(chosen_lp[bi].item())
                val = float(values[bi].item())

                ep_states[ep_i].append(list(histories[ep_i]))
                ep_actions[ep_i].append(act)
                ep_logprobs[ep_i].append(lp)
                ep_values[ep_i].append(val)

                guess_word = vocab.decode_word(act)
                s_aid = secret_ans_ids[ep_i]
                if oracle is not None and s_aid is not None:
                    pat = int(oracle.pattern_table[act, s_aid])
                else:
                    pat = compute_feedback(guess_word, secrets[ep_i])

                # Reward calculation
                reward = -0.15  # Turn cost encouraging fast solves
                if act in guessed_sets[ep_i]:
                    reward -= 0.75  # Discourage repeating an already-guessed word
                guessed_sets[ep_i].add(act)

                tiles = decode_pattern(pat)
                for pos in range(5):
                    if tiles[pos] == GREEN and pos not in known_greens[ep_i]:
                        known_greens[ep_i].add(pos)
                        reward += 0.08
                    if tiles[pos] in (GREEN, YELLOW) and guess_word[pos] not in known_letters[ep_i]:
                        known_letters[ep_i].add(guess_word[pos])
                        reward += 0.04

                histories[ep_i].append((guess_word, pat))

                if pat == WIN_PATTERN:
                    # Strong win bonus + speed bonus for fewer turns
                    reward += 2.5 + 0.35 * (5 - turn)
                    ep_rewards[ep_i].append(reward)
                    ep_won[ep_i] = True
                    ep_turns[ep_i] = turn + 1
                elif turn == 5:
                    reward -= 2.5
                    ep_rewards[ep_i].append(reward)
                    ep_turns[ep_i] = 6
                else:
                    ep_rewards[ep_i].append(reward)
                    next_active.append(ep_i)

            active = next_active

    # Compute GAE advantages & returns across all transitions
    flat_states: List[List[Tuple[str, int]]] = []
    flat_actions: List[int] = []
    flat_old_lp: List[float] = []
    flat_returns: List[float] = []
    flat_advs: List[float] = []

    gamma = 0.99
    lam = 0.95
    for ep_i in range(num_episodes):
        T = len(ep_rewards[ep_i])
        advs = [0.0] * T
        gae = 0.0
        for t in reversed(range(T)):
            next_v = ep_values[ep_i][t + 1] if t + 1 < T else 0.0
            delta = ep_rewards[ep_i][t] + gamma * next_v - ep_values[ep_i][t]
            gae = delta + gamma * lam * gae
            advs[t] = gae
        for t in range(T):
            flat_states.append(ep_states[ep_i][t])
            flat_actions.append(ep_actions[ep_i][t])
            flat_old_lp.append(ep_logprobs[ep_i][t])
            flat_advs.append(advs[t])
            flat_returns.append(advs[t] + ep_values[ep_i][t])

    # Precompute reference log-probs for KL anchoring if ref_model provided
    ref_logprobs: Optional[torch.Tensor] = None
    if ref_model is not None and len(flat_states) > 0:
        ref_model.eval()
        with torch.no_grad():
            enc_all = encode_game_states(flat_states, device=device)
            r_logits, _ = ref_model(enc_all)
            r_lp = F.log_softmax(r_logits, dim=-1)
            act_t = torch.tensor(flat_actions, dtype=torch.long, device=device)
            ref_logprobs = r_lp.gather(1, act_t.unsqueeze(-1)).squeeze(-1).cpu()

    return {
        "states": flat_states,
        "actions": np.array(flat_actions, dtype=np.int64),
        "old_logprobs": np.array(flat_old_lp, dtype=np.float32),
        "returns": np.array(flat_returns, dtype=np.float32),
        "advantages": np.array(flat_advs, dtype=np.float32),
        "ref_logprobs": ref_logprobs,
        "win_rate": float(np.mean(ep_won)),
        "avg_turns": float(np.mean([t if w else 7 for t, w in zip(ep_turns, ep_won)])),
        "mean_reward": float(np.mean([sum(r) for r in ep_rewards])),
    }


def train_rl(
    model: nn.Module,
    vocab: WordleVocab,
    train_words: Sequence[str],
    val_words: Sequence[str],
    config: RLConfig,
    oracle: Optional[EntropyOracle] = None,
    device: torch.device | str = "cpu",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Fine-tune `model` (or train from scratch when kl_coef=0) via PPO self-play."""
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model.to(device)

    ref_model: Optional[nn.Module] = None
    if config.kl_coef > 0.0:
        ref_model = copy.deepcopy(model).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-3)

    # Evaluate initial policy before RL updates
    init_ev = evaluate_model(model, vocab, val_words, device=device, allow_repeats=True)
    best_score = init_ev.win_rate * 100.0 - init_ev.avg_guesses * 3.0
    best_state = copy.deepcopy(model.state_dict())

    history: List[Dict[str, Any]] = [
        {
            "iter": 0,
            "rollout_win_rate": init_ev.win_rate,
            "rollout_avg_turns": init_ev.avg_guesses,
            "val_win_rate": init_ev.win_rate,
            "val_avg_guesses": init_ev.avg_guesses,
            "policy_loss": 0.0,
            "entropy": 0.0,
            "kl": 0.0,
        }
    ]
    if verbose:
        print(
            f"[rl] iter=00/{config.iterations:02d} init_val_win={init_ev.win_rate*100:.1f}% "
            f"init_val_avg={init_ev.avg_guesses:.3f}",
            flush=True,
        )

    for it in range(1, config.iterations + 1):
        t0 = time.perf_counter()
        rollout = _collect_rollout_batch(
            model=model,
            ref_model=ref_model,
            vocab=vocab,
            train_words=train_words,
            num_episodes=config.episodes_per_iter,
            rng=rng,
            oracle=oracle,
            device=device,
            temperature=config.temperature,
        )

        n_steps = len(rollout["states"])
        enc_all = encode_game_states(rollout["states"], device=device)
        actions_t = torch.from_numpy(rollout["actions"]).to(device)
        old_lp_t = torch.from_numpy(rollout["old_logprobs"]).to(device)
        returns_t = torch.from_numpy(rollout["returns"]).to(device)
        advs_np = rollout["advantages"]
        advs_np = (advs_np - advs_np.mean()) / (advs_np.std() + 1e-8)
        advs_t = torch.from_numpy(advs_np).to(device)
        ref_lp_t = rollout["ref_logprobs"].to(device) if rollout["ref_logprobs"] is not None else None

        model.train()
        if hasattr(model, "head") and hasattr(model.head, "invalidate_cache"):
            model.head.invalidate_cache()

        pol_losses, ent_vals, kl_vals = [], [], []

        for _ in range(config.ppo_epochs):
            perm = torch.randperm(n_steps, device=device)
            for start in range(0, n_steps, config.minibatch_size):
                idx = perm[start : start + config.minibatch_size]
                mb = EncodedBatch(
                    token_chars=enc_all.token_chars[idx],
                    token_feedback=enc_all.token_feedback[idx],
                    token_turns=enc_all.token_turns[idx],
                    token_positions=enc_all.token_positions[idx],
                    token_pad_mask=enc_all.token_pad_mask[idx],
                    constraint_vec=enc_all.constraint_vec[idx],
                )
                logits, values = model(mb)
                log_probs_all = F.log_softmax(logits, dim=-1)
                probs_all = log_probs_all.exp()
                new_lp = log_probs_all.gather(1, actions_t[idx].unsqueeze(-1)).squeeze(-1)

                ratio = (new_lp - old_lp_t[idx]).exp()
                s1 = ratio * advs_t[idx]
                s2 = torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * advs_t[idx]
                pol_loss = -torch.min(s1, s2).mean()

                val_loss = F.smooth_l1_loss(values, returns_t[idx])
                entropy = -(probs_all * log_probs_all).sum(dim=-1).mean()

                kl = torch.tensor(0.0, device=device)
                if ref_lp_t is not None and config.kl_coef > 0.0:
                    # Non-negative approx KL: exp(r - p) - (r - p) - 1
                    log_r = ref_lp_t[idx] - new_lp
                    kl = (torch.exp(torch.clamp(log_r, -10.0, 10.0)) - 1.0 - log_r).mean()

                loss = (
                    pol_loss
                    + config.vf_coef * val_loss
                    - config.ent_coef * entropy
                    + config.kl_coef * kl
                )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()

                pol_losses.append(float(pol_loss.item()))
                ent_vals.append(float(entropy.item()))
                kl_vals.append(float(kl.item()))

        elapsed = time.perf_counter() - t0
        rec: Dict[str, Any] = {
            "iter": it,
            "rollout_win_rate": rollout["win_rate"],
            "rollout_avg_turns": rollout["avg_turns"],
            "mean_reward": rollout["mean_reward"],
            "policy_loss": float(np.mean(pol_losses)),
            "entropy": float(np.mean(ent_vals)),
            "kl": float(np.mean(kl_vals)),
            "seconds": elapsed,
        }

        if (it % config.eval_every == 0) or (it == config.iterations):
            ev = evaluate_model(model, vocab, val_words, device=device, allow_repeats=True)
            rec["val_win_rate"] = ev.win_rate
            rec["val_avg_guesses"] = ev.avg_guesses
            sel_score = ev.win_rate * 100.0 - ev.avg_guesses * 3.0
            if sel_score > best_score:
                best_score = sel_score
                best_state = copy.deepcopy(model.state_dict())
            if verbose:
                print(
                    f"[rl] iter={it:02d}/{config.iterations:02d} "
                    f"roll_win={rollout['win_rate']*100:.1f}% roll_avg={rollout['avg_turns']:.3f} "
                    f"val_win={ev.win_rate*100:.1f}% val_avg={ev.avg_guesses:.3f} "
                    f"ent={rec['entropy']:.2f} kl={rec['kl']:.3f} ({elapsed:.1f}s)",
                    flush=True,
                )
        elif verbose:
            print(
                f"[rl] iter={it:02d}/{config.iterations:02d} "
                f"roll_win={rollout['win_rate']*100:.1f}% roll_avg={rollout['avg_turns']:.3f} "
                f"ent={rec['entropy']:.2f} ({elapsed:.1f}s)",
                flush=True,
            )

        history.append(rec)

    model.load_state_dict(best_state)
    model.eval()
    if hasattr(model, "head") and hasattr(model.head, "invalidate_cache"):
        model.head.invalidate_cache()
    return {"history": history, "best_selection_score": best_score}
