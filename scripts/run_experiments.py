"""Reproducible end-to-end training, ablation, RL fine-tuning, and evaluation suite for WordleNet.

Trains strictly on `splits.train_answer_ids` (1,616 secret words) with zero leakage of
held-out validation (231) or test (462) secret words, logs all training curves, gate
interpretability trajectories, and benchmark evaluations to `results/experiments.json`,
and saves the flagship checkpoint to `checkpoints/wordlenet_best.pt`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from wordlenet.data.vocab import WordleVocab, load_vocab
from wordlenet.engine.oracle import EntropyOracle
from wordlenet.models import build_model, encode_game_states
from wordlenet.models.wordlenet import save_checkpoint
from wordlenet.training.dataset import TrajectoryDataset, generate_distillation_dataset
from wordlenet.training.distill import DistillConfig, train_distillation
from wordlenet.training.evaluate import evaluate_model, play_episode
from wordlenet.training.rl import RLConfig, train_rl

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".cache"
CHECKPOINTS_DIR = ROOT / "checkpoints"
RESULTS_PATH = ROOT / "results" / "experiments.json"

TRAP_SUFFIXES = ("ight", "atch", "ound", "ower", "ould", "aker", "arer", "ater", "over", "aste", "eary")


def has_duplicate_letter(word: str) -> bool:
    return len(set(word)) < len(word)


def is_trap_word(word: str) -> bool:
    return any(word.endswith(sfx) for sfx in TRAP_SUFFIXES)


def eval_oracle_on_words(oracle: EntropyOracle, words: Sequence[str]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dist = {str(k): 0 for k in range(1, 7)}
    dist["fail"] = 0
    solved_turns: List[int] = []
    all_turns: List[int] = []
    wins = 0
    total_moves = 0
    for w in words:
        ok, turns, hist = oracle.solve(w)
        total_moves += len(hist)
        if ok:
            wins += 1
            dist[str(turns)] += 1
            solved_turns.append(turns)
            all_turns.append(turns)
        else:
            dist["fail"] += 1
            all_turns.append(7)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "num_games": len(words),
        "wins": wins,
        "win_rate": round(wins / max(len(words), 1), 6),
        "avg_guesses": round(float(np.mean(all_turns)), 4),
        "avg_guesses_won": round(float(np.mean(solved_turns)) if solved_turns else 0.0, 4),
        "guess_distribution": dist,
        "repeat_rate": 0.0,
        "consistency_rate": None,
        "mean_latency_ms": round(elapsed_ms / max(total_moves, 1), 3),
    }


@torch.no_grad()
def measure_gate_trajectory(
    model: torch.nn.Module,
    vocab: WordleVocab,
    words: Sequence[str],
    device: str = "cpu",
) -> Dict[str, Dict[str, float]]:
    """Measure mean values of the 7 learned Probe-vs-Solve gates at each turn (1..6)."""
    if not hasattr(model, "head") or not getattr(model.head, "use_state_gating", False):
        return {}

    model.eval()
    per_turn: Dict[int, List[Dict[str, float]]] = {t: [] for t in range(1, 7)}

    for w in words:
        hist: List[tuple[str, int]] = []
        for turn in range(1, 7):
            enc = encode_game_states([hist], device=device)
            logits, _ = model(enc)
            gates = model.head.get_last_gates()
            if gates is not None:
                per_turn[turn].append(gates)
            pred_id = int(logits[0].argmax().item())
            guess = vocab.decode_word(pred_id)
            from wordlenet.engine.feedback import WIN_PATTERN, compute_feedback

            pat = compute_feedback(guess, w)
            hist.append((guess, pat))
            if pat == WIN_PATTERN:
                break

    summary: Dict[str, Dict[str, float]] = {}
    for turn, records in per_turn.items():
        if not records:
            continue
        keys = records[0].keys()
        summary[str(turn)] = {
            "count": len(records),
            **{k: round(float(np.mean([r[k] for r in records])), 4) for k in keys},
        }
    return summary


def evaluate_suite(
    model: torch.nn.Module,
    vocab: WordleVocab,
    splits: Any,
    ood_words: Sequence[str],
    device: str = "cpu",
) -> Dict[str, Any]:
    dup_test = [w for w in splits.test_words if has_duplicate_letter(w)]
    trap_test = [w for w in splits.test_words if is_trap_word(w)]

    ev_test_pure = evaluate_model(model, vocab, splits.test_words, device=device, allow_repeats=True)
    ev_test_norep = evaluate_model(model, vocab, splits.test_words, device=device, allow_repeats=False)
    ev_all_pure = evaluate_model(model, vocab, vocab.answers, device=device, allow_repeats=True)
    ev_dup = evaluate_model(model, vocab, dup_test, device=device, allow_repeats=True)
    ev_trap = evaluate_model(model, vocab, trap_test, device=device, allow_repeats=True)
    ev_ood = evaluate_model(model, vocab, ood_words, device=device, allow_repeats=True)

    return {
        "test_unseen_pure": ev_test_pure.to_dict(),
        "test_unseen_norepeat": ev_test_norep.to_dict(),
        "all_answers_pure": ev_all_pure.to_dict(),
        "duplicate_test": ev_dup.to_dict(),
        "trap_test": ev_trap.to_dict(),
        "ood_broad_dict": ev_ood.to_dict(),
    }


def save_or_load_dataset(
    vocab: WordleVocab,
    oracle: EntropyOracle,
    train_answer_ids: np.ndarray,
    num_episodes: int = 12000,
    seed: int = 42,
) -> TrajectoryDataset:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"distill_ds_ep{num_episodes}_s{seed}.npz"
    if cache_file.exists():
        print(f"Loading cached distillation dataset from {cache_file}...", flush=True)
        d = np.load(cache_file)
        return TrajectoryDataset(
            token_chars=d["token_chars"],
            token_feedback=d["token_feedback"],
            token_turns=d["token_turns"],
            token_positions=d["token_positions"],
            token_pad_mask=d["token_pad_mask"],
            constraint_vec=d["constraint_vec"],
            target_ids=d["target_ids"],
            target_probs=d["target_probs"],
            value_targets=d["value_targets"],
        )

    t0 = time.perf_counter()
    print(f"Generating zero-leakage distillation dataset ({num_episodes} episodes)...", flush=True)
    ds = generate_distillation_dataset(
        vocab=vocab,
        oracle=oracle,
        train_answer_ids=train_answer_ids,
        num_episodes=num_episodes,
        top_k=12,
        teacher_temp=0.08,
        seed=seed,
    )
    print(f"Generated {len(ds)} game states in {time.perf_counter() - t0:.1f}s.", flush=True)
    np.savez_compressed(
        cache_file,
        token_chars=ds.token_chars,
        token_feedback=ds.token_feedback,
        token_turns=ds.token_turns,
        token_positions=ds.token_positions,
        token_pad_mask=ds.token_pad_mask,
        constraint_vec=ds.constraint_vec,
        target_ids=ds.target_ids,
        target_probs=ds.target_probs,
        value_targets=ds.value_targets,
    )
    return ds


def main() -> None:
    t_start = time.perf_counter()
    device = "cpu"
    vocab = load_vocab()
    splits = vocab.get_or_create_splits()
    oracle = EntropyOracle(vocab, cache_path=CACHE_DIR / "pattern_table.npy")

    # Deterministic 200 out-of-distribution broad-dictionary 5-letter English words (non-answers)
    rng = np.random.default_rng(2026)
    non_answers = [w for w in vocab.allowed if not vocab.is_answer_mask[vocab.word_to_id[w]]]
    ood_words = sorted(rng.choice(non_answers, size=200, replace=False).tolist())

    dup_test = [w for w in splits.test_words if has_duplicate_letter(w)]
    trap_test = [w for w in splits.test_words if is_trap_word(w)]

    results: Dict[str, Any] = {
        "metadata": {
            "vocab_size": vocab.vocab_size,
            "num_answers": vocab.num_answers,
            "train_words": len(splits.train_words),
            "val_words": len(splits.val_words),
            "test_words": len(splits.test_words),
            "duplicate_test_words": len(dup_test),
            "trap_test_words": len(trap_test),
            "ood_broad_words": len(ood_words),
            "seed": 42,
        },
        "models": {},
    }

    # ------------------------------------------------------------------
    # 1. Analytical Reference: Exact 1-Step Entropy Oracle
    # ------------------------------------------------------------------
    print("\n=== [1/8] Evaluating Analytical Reference: EntropyOracle ===", flush=True)
    results["models"]["EntropyOracle"] = {
        "description": "Exact 1-step Shannon entropy solver over all 12,953 words",
        "num_parameters": 0,
        "eval": {
            "test_unseen_pure": eval_oracle_on_words(oracle, splits.test_words),
            "all_answers_pure": eval_oracle_on_words(oracle, vocab.answers),
            "duplicate_test": eval_oracle_on_words(oracle, dup_test),
            "trap_test": eval_oracle_on_words(oracle, trap_test),
        },
    }
    print(
        f"EntropyOracle test_unseen: win={results['models']['EntropyOracle']['eval']['test_unseen_pure']['win_rate']*100:.2f}%, "
        f"avg={results['models']['EntropyOracle']['eval']['test_unseen_pure']['avg_guesses']:.3f}",
        flush=True,
    )

    # Shared zero-leakage distillation dataset (strictly train_answer_ids)
    dataset = save_or_load_dataset(vocab, oracle, splits.train_answer_ids, num_episodes=10000, seed=42)
    results["metadata"]["distill_states"] = len(dataset)

    flagship_cfg = {
        "d_stream": 192,
        "d_model": 256,
        "n_heads": 4,
        "n_transformer_layers": 3,
        "n_constraint_blocks": 3,
        "dropout": 0.15,
        "d_word": 64,
    }

    # ------------------------------------------------------------------
    # 2. Baseline: Pure PPO RL from Scratch (demonstrates exploration barrier)
    # ------------------------------------------------------------------
    print("\n=== [2/8] Training Baseline: PureRL_Scratch (PPO from scratch) ===", flush=True)
    m_pure_rl = build_model("wordlenet", vocab, head_type="gated_compositional", **flagship_cfg)
    rl_scratch_log = train_rl(
        model=m_pure_rl,
        vocab=vocab,
        train_words=splits.train_words,
        val_words=splits.val_words,
        config=RLConfig(
            iterations=25,
            episodes_per_iter=256,
            ppo_epochs=3,
            lr=4e-4,
            ent_coef=0.015,
            kl_coef=0.0,
            eval_every=5,
            seed=101,
        ),
        oracle=oracle,
        device=device,
        verbose=True,
    )
    results["models"]["PureRL_Scratch"] = {
        "description": "WordleNet trained purely via PPO self-play from random init (no distillation)",
        "num_parameters": sum(p.numel() for p in m_pure_rl.parameters()),
        "rl_history": rl_scratch_log["history"],
        "eval": evaluate_suite(m_pure_rl, vocab, splits, ood_words, device=device),
    }

    # ------------------------------------------------------------------
    # 3. Ablation: Standard Linear Head (nn.Linear(d, 12953))
    # ------------------------------------------------------------------
    print("\n=== [3/8] Training Ablation: WordleNet_LinearHead ===", flush=True)
    m_linear = build_model("wordlenet", vocab, head_type="linear", **flagship_cfg)
    lin_log = train_distillation(
        model=m_linear,
        dataset=dataset,
        vocab=vocab,
        val_words=splits.val_words,
        config=DistillConfig(epochs=10, batch_size=256, lr=2e-3, weight_decay=2e-2, dagger_rounds=0, eval_every=2, seed=42),
        device=device,
        verbose=True,
    )
    results["models"]["WordleNet_LinearHead"] = {
        "description": "Dual-stream backbone with unstructured nn.Linear(d, 12953) head",
        "num_parameters": sum(p.numel() for p in m_linear.parameters()),
        "distill_history": lin_log["history"],
        "eval": evaluate_suite(m_linear, vocab, splits, ood_words, device=device),
    }

    # ------------------------------------------------------------------
    # 4. Ablation: Ungated Compositional Head
    # ------------------------------------------------------------------
    print("\n=== [4/8] Training Ablation: WordleNet_UngatedComp ===", flush=True)
    m_ungated = build_model("wordlenet", vocab, head_type="compositional", **flagship_cfg)
    ung_log = train_distillation(
        model=m_ungated,
        dataset=dataset,
        vocab=vocab,
        val_words=splits.val_words,
        config=DistillConfig(epochs=10, batch_size=256, lr=2e-3, weight_decay=2e-2, dagger_rounds=0, eval_every=2, seed=42),
        device=device,
        verbose=True,
    )
    results["models"]["WordleNet_UngatedComp"] = {
        "description": "Dual-stream backbone with compositional head WITHOUT Probe-vs-Solve state gating",
        "num_parameters": sum(p.numel() for p in m_ungated.parameters()),
        "distill_history": ung_log["history"],
        "eval": evaluate_suite(m_ungated, vocab, splits, ood_words, device=device),
    }

    # ------------------------------------------------------------------
    # 5. Ablation: History-Only Transformer + Gated Compositional Head
    # ------------------------------------------------------------------
    print("\n=== [5/8] Training Ablation: HistoryTransformer ===", flush=True)
    m_trans = build_model(
        "transformer", vocab, head_type="gated_compositional", d_model=256, n_heads=4, n_layers=4, dropout=0.12
    )
    trans_log = train_distillation(
        model=m_trans,
        dataset=dataset,
        vocab=vocab,
        val_words=splits.val_words,
        config=DistillConfig(epochs=12, batch_size=256, lr=2e-3, weight_decay=2e-2, dagger_rounds=0, eval_every=2, seed=42),
        device=device,
        verbose=True,
    )
    results["models"]["HistoryTransformer"] = {
        "description": "Turn-History Transformer encoder only (no constraint MLP stream)",
        "num_parameters": sum(p.numel() for p in m_trans.parameters()),
        "distill_history": trans_log["history"],
        "eval": evaluate_suite(m_trans, vocab, splits, ood_words, device=device),
    }

    # ------------------------------------------------------------------
    # 6. Ablation: Constraint-Only ResMLP + Gated Compositional Head
    # ------------------------------------------------------------------
    print("\n=== [6/8] Training Ablation: ConstraintResMLP ===", flush=True)
    m_mlp = build_model(
        "constraint_mlp", vocab, head_type="gated_compositional", d_model=256, n_blocks=4, dropout=0.12
    )
    mlp_log = train_distillation(
        model=m_mlp,
        dataset=dataset,
        vocab=vocab,
        val_words=splits.val_words,
        config=DistillConfig(epochs=12, batch_size=256, lr=2e-3, weight_decay=2e-2, dagger_rounds=0, eval_every=2, seed=42),
        device=device,
        verbose=True,
    )
    results["models"]["ConstraintResMLP"] = {
        "description": "Observable constraint ResMLP only (no turn-history Transformer stream)",
        "num_parameters": sum(p.numel() for p in m_mlp.parameters()),
        "distill_history": mlp_log["history"],
        "eval": evaluate_suite(m_mlp, vocab, splits, ood_words, device=device),
    }

    # ------------------------------------------------------------------
    # 7. Flagship Stage 1: WordleNet (Distillation + DAgger)
    # ------------------------------------------------------------------
    print("\n=== [7/8] Training Flagship Stage 1: WordleNet_Distill (Distillation + DAgger) ===", flush=True)
    m_flag = build_model("wordlenet", vocab, head_type="gated_compositional", **flagship_cfg)
    distill_log = train_distillation(
        model=m_flag,
        dataset=dataset,
        vocab=vocab,
        val_words=splits.val_words,
        config=DistillConfig(
            epochs=14,
            batch_size=256,
            lr=2e-3,
            weight_decay=2e-2,
            dagger_rounds=2,
            dagger_epochs=3,
            dagger_max_states=6000,
            eval_every=2,
            seed=42,
        ),
        oracle=oracle,
        train_answer_ids=splits.train_answer_ids,
        device=device,
        verbose=True,
    )
    stage1_eval = evaluate_suite(m_flag, vocab, splits, ood_words, device=device)
    results["models"]["WordleNet_Distill"] = {
        "description": "Flagship WordleNet after Stage 1 soft-policy distillation + 2 DAgger rounds",
        "num_parameters": sum(p.numel() for p in m_flag.parameters()),
        "distill_history": distill_log["history"],
        "eval": stage1_eval,
    }
    print(
        f"Stage-1 WordleNet test_unseen (pure): win={stage1_eval['test_unseen_pure']['win_rate']*100:.2f}%, "
        f"avg={stage1_eval['test_unseen_pure']['avg_guesses']:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 8. Flagship Stage 2: WordleNet_Full (+ KL-Anchored PPO Self-Play RL)
    # ------------------------------------------------------------------
    print("\n=== [8/8] Training Flagship Stage 2: WordleNet_Full (PPO Self-Play Fine-Tuning) ===", flush=True)
    rl_log = train_rl(
        model=m_flag,
        vocab=vocab,
        train_words=splits.train_words,
        val_words=splits.val_words,
        config=RLConfig(
            iterations=25,
            episodes_per_iter=256,
            ppo_epochs=3,
            minibatch_size=256,
            lr=1.2e-4,
            ent_coef=0.003,
            kl_coef=0.05,
            eval_every=5,
            temperature=0.85,
            seed=77,
        ),
        oracle=oracle,
        device=device,
        verbose=True,
    )
    full_eval = evaluate_suite(m_flag, vocab, splits, ood_words, device=device)
    gate_traj = measure_gate_trajectory(m_flag, vocab, splits.test_words, device=device)

    results["models"]["WordleNet_Full"] = {
        "description": "Flagship WordleNet: Dual-Stream + Gated Compositional Head + Soft Distillation + DAgger + PPO RL",
        "num_parameters": sum(p.numel() for p in m_flag.parameters()),
        "distill_history": distill_log["history"],
        "rl_history": rl_log["history"],
        "gate_trajectory": gate_traj,
        "eval": full_eval,
    }

    # Record rich case-study gameplay traces on iconic words
    case_words = ["crane", "quart", "mummy", "vivid", "wight", "jazzy", "parer", "fjord", "bytes"]
    sample_traces = {}
    for cw in case_words:
        if cw in vocab:
            tr = play_episode(m_flag, vocab, cw, device=device, allow_repeats=True)
            sample_traces[cw] = {
                "secret": cw,
                "won": tr.won,
                "num_turns": tr.num_turns,
                "is_unseen_test": cw in set(splits.test_words),
                "steps": [
                    {
                        "turn": s.turn,
                        "guess": s.guess,
                        "tiles": list(s.tiles),
                        "top5": [(w, round(p, 4)) for w, p in s.top_predictions[:5]],
                        "entropy_bits": round(s.policy_entropy_bits, 4),
                        "value": round(s.value_estimate, 4),
                        "latency_ms": round(s.latency_ms, 3),
                        "is_consistent": s.is_consistent_guess,
                    }
                    for s in tr.steps
                ],
            }
    results["sample_traces"] = sample_traces
    results["metadata"]["total_runtime_seconds"] = round(time.perf_counter() - t_start, 1)

    # Save flagship checkpoint compactly (fp16 weights ~5.6 MB — fits cleanly in git!)
    ckpt_metrics = {
        "test_win_rate": full_eval["test_unseen_pure"]["win_rate"],
        "test_avg_guesses": full_eval["test_unseen_pure"]["avg_guesses"],
        "all_win_rate": full_eval["all_answers_pure"]["win_rate"],
        "all_avg_guesses": full_eval["all_answers_pure"]["avg_guesses"],
        "ood_win_rate": full_eval["ood_broad_dict"]["win_rate"],
    }
    ckpt_path = CHECKPOINTS_DIR / "wordlenet_best.pt"
    save_checkpoint(
        path=ckpt_path,
        model=m_flag,
        arch="wordlenet",
        head_type="gated_compositional",
        config=flagship_cfg,
        metrics=ckpt_metrics,
        fp16_weights=True,
    )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))

    print("\n================ FINAL BENCHMARK SUMMARY (HELD-OUT UNSEEN TEST, N=462) ================")
    for name, mdata in results["models"].items():
        ev = mdata["eval"]["test_unseen_pure"]
        print(
            f"{name:24s} | win={ev['win_rate']*100:6.2f}% | avg={ev['avg_guesses']:.3f} | "
            f"lat={ev['mean_latency_ms']:.3f}ms"
        )
    print(f"\nSaved checkpoint -> {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved results    -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
