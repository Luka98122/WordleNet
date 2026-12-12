"""Stage 1: Soft-policy information-theoretic distillation trainer (with optional DAgger)."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from wordlenet.data.vocab import WordleVocab
from wordlenet.engine.oracle import EntropyOracle
from wordlenet.models.encoding import EncodedBatch
from wordlenet.training.dataset import TrajectoryDataset, collect_dagger_dataset
from wordlenet.training.evaluate import evaluate_model


@dataclass
class DistillConfig:
    epochs: int = 18
    batch_size: int = 256
    lr: float = 1.5e-3
    weight_decay: float = 1e-2
    value_loss_weight: float = 0.15
    grad_clip: float = 1.0
    hard_labels: bool = False  # True = hard 1-hot BC ablation; False = soft KL distillation
    dagger_rounds: int = 2
    dagger_epochs: int = 4
    dagger_max_states: int = 12000
    eval_every: int = 2
    seed: int = 42


def _batch_from_loader(batch_tuple: Sequence[torch.Tensor], device: torch.device | str):
    tc, tf, tt, tp, pm, cv, tids, tprobs, vals = batch_tuple
    enc = EncodedBatch(
        token_chars=tc.to(device),
        token_feedback=tf.to(device),
        token_turns=tt.to(device),
        token_positions=tp.to(device),
        token_pad_mask=pm.to(device),
        constraint_vec=cv.to(device),
    )
    return enc, tids.to(device), tprobs.to(device), vals.to(device)


def train_distillation(
    model: nn.Module,
    dataset: TrajectoryDataset,
    vocab: WordleVocab,
    val_words: Sequence[str],
    config: DistillConfig,
    oracle: Optional[EntropyOracle] = None,
    train_answer_ids: Optional[np.ndarray] = None,
    device: torch.device | str = "cpu",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train `model` via soft-policy distillation (plus optional DAgger refinement)."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    model.to(device)
    total_epochs = config.epochs + (
        config.dagger_rounds * config.dagger_epochs
        if (oracle is not None and train_answer_ids is not None and config.dagger_rounds > 0)
        else 0
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_epochs, 1), eta_min=config.lr * 0.03
    )

    active_dataset = dataset
    history: List[Dict[str, Any]] = []
    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())

    def run_epoch(ep_idx: int, phase: str) -> Dict[str, Any]:
        nonlocal best_score, best_state
        t0 = time.perf_counter()
        model.train()
        if hasattr(model, "head") and hasattr(model.head, "invalidate_cache"):
            model.head.invalidate_cache()

        loader = DataLoader(
            active_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=False,
        )

        total_pol_loss = 0.0
        total_val_loss = 0.0
        total_top1 = 0
        total_n = 0

        for batch_tuple in loader:
            enc, tids, tprobs, vals = _batch_from_loader(batch_tuple, device)
            optimizer.zero_grad(set_to_none=True)
            logits, v_pred = model(enc)

            log_probs = F.log_softmax(logits, dim=-1)
            if config.hard_labels:
                pol_loss = F.nll_loss(log_probs, tids[:, 0])
            else:
                gathered = log_probs.gather(dim=-1, index=tids)
                pol_loss = -(tprobs * gathered).sum(dim=-1).mean()

            val_loss = F.smooth_l1_loss(v_pred, vals)
            loss = pol_loss + config.value_loss_weight * val_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

            bsz = tids.shape[0]
            total_pol_loss += float(pol_loss.item()) * bsz
            total_val_loss += float(val_loss.item()) * bsz
            total_top1 += int((logits.argmax(dim=-1) == tids[:, 0]).sum().item())
            total_n += bsz

        scheduler.step()
        elapsed = time.perf_counter() - t0
        rec: Dict[str, Any] = {
            "epoch": ep_idx,
            "phase": phase,
            "policy_loss": total_pol_loss / max(total_n, 1),
            "value_loss": total_val_loss / max(total_n, 1),
            "train_top1": total_top1 / max(total_n, 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "dataset_size": len(active_dataset),
            "seconds": elapsed,
        }

        should_eval = (ep_idx % config.eval_every == 0) or (ep_idx == total_epochs)
        if should_eval:
            ev = evaluate_model(
                model=model,
                vocab=vocab,
                secret_words=val_words,
                device=device,
                allow_repeats=True,  # Pure unconstrained validation
            )
            rec["val_win_rate"] = ev.win_rate
            rec["val_avg_guesses"] = ev.avg_guesses
            # Selection score prioritizes win rate strongly, then fewer guesses
            sel_score = ev.win_rate * 100.0 - ev.avg_guesses * 3.0
            if sel_score > best_score:
                best_score = sel_score
                best_state = copy.deepcopy(model.state_dict())
            if verbose:
                print(
                    f"[{phase}] ep={ep_idx:02d}/{total_epochs:02d} "
                    f"loss={rec['policy_loss']:.4f} top1={rec['train_top1']*100:.1f}% "
                    f"val_win={ev.win_rate*100:.1f}% val_avg={ev.avg_guesses:.3f} "
                    f"({elapsed:.1f}s)",
                    flush=True,
                )
        elif verbose:
            print(
                f"[{phase}] ep={ep_idx:02d}/{total_epochs:02d} "
                f"loss={rec['policy_loss']:.4f} top1={rec['train_top1']*100:.1f}% "
                f"({elapsed:.1f}s)",
                flush=True,
            )

        history.append(rec)
        return rec

    ep_counter = 0
    for _ in range(config.epochs):
        ep_counter += 1
        run_epoch(ep_counter, "distill")

    # Optional DAgger rounds: collect on-policy states on training words only
    if oracle is not None and train_answer_ids is not None and config.dagger_rounds > 0:
        for r_idx in range(1, config.dagger_rounds + 1):
            dagger_ds = collect_dagger_dataset(
                model=model,
                vocab=vocab,
                oracle=oracle,
                train_answer_ids=train_answer_ids,
                device=device,
                max_states=config.dagger_max_states,
                seed=config.seed + 100 * r_idx,
            )
            if dagger_ds is not None and len(dagger_ds) > 0:
                active_dataset = TrajectoryDataset.concat([active_dataset, dagger_ds])
                if verbose:
                    print(
                        f"[dagger-{r_idx}] Added {len(dagger_ds)} on-policy states -> total {len(active_dataset)}",
                        flush=True,
                    )
            for _ in range(config.dagger_epochs):
                ep_counter += 1
                run_epoch(ep_counter, f"dagger-{r_idx}")

    model.load_state_dict(best_state)
    model.eval()
    if hasattr(model, "head") and hasattr(model.head, "invalidate_cache"):
        model.head.invalidate_cache()
    return {"history": history, "best_selection_score": best_score}
