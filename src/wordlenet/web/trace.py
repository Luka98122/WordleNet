"""Record what each layer of WordleNet computes on one forward pass, for the web visualisation.

`trace_layers` repeats `WordleNet.encode_streams` step by step so it can keep the intermediate
activations and the attention weights, which the plain forward pass throws away. A test checks
that it produces exactly the same word scores as the model itself.
"""

from __future__ import annotations

import base64
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from wordlenet.models.encoding import encode_game_states
from wordlenet.models.wordlenet import WordleNet

MAX_LIT_WORDS = 1500     # words sent to the page per turn (the rest are effectively zero)
MIN_WORD_PROB = 1e-8     # ...and the faintest probability still drawn


def _signed(t: torch.Tensor) -> str:
    """Activations as base64 int8, scaled so the strongest unit in the layer is +-127."""
    scale = float(t.abs().max().item()) or 1.0
    q = torch.clamp((t / scale * 127.0).round(), -127, 127).to(torch.int8)
    return base64.b64encode(q.cpu().numpy().tobytes()).decode("ascii")


def _unit(t: torch.Tensor) -> str:
    """Values in [0, 1] as base64 uint8."""
    q = torch.clamp((t * 255.0).round(), 0, 255).to(torch.uint8)
    return base64.b64encode(q.cpu().numpy().tobytes()).decode("ascii")


@torch.no_grad()
def forward_with_trace(
    model: WordleNet, history: Sequence[Tuple[str, int]], device: torch.device | str = "cpu"
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Run one forward pass. Returns (word logits, raw per-layer tensors)."""
    model.eval()
    enc = encode_game_states([history], device=device)
    n_tiles = 5 * min(len(history), 6)

    # Stream 1: transformer over the tiles played so far, read out at the summary (CLS) token.
    x = (
        model.char_emb(enc.token_chars)
        + model.feedback_emb(enc.token_feedback)
        + model.turn_emb(enc.token_turns)
        + model.pos_emb(enc.token_positions)
    )
    h = model.seq_in_norm(torch.cat([model.cls_token.expand(1, -1, -1), x], dim=1))
    cls_mask = torch.zeros((1, 1), dtype=torch.bool, device=enc.token_pad_mask.device)
    pad_mask = torch.cat([cls_mask, enc.token_pad_mask], dim=1)

    history_layers: List[torch.Tensor] = []
    attention: List[torch.Tensor] = []
    for layer in model.transformer.layers:
        if not layer.norm_first:
            raise ValueError("trace_layers expects pre-norm transformer layers")
        y = layer.norm1(h)
        attended, weights = layer.self_attn(
            y, y, y, key_padding_mask=pad_mask, need_weights=True, average_attn_weights=True
        )
        h = h + attended
        h = h + layer.linear2(layer.activation(layer.linear1(layer.norm2(h))))
        history_layers.append(h[0, 0])
        attention.append(weights[0, 0, 1 : 1 + n_tiles])  # how much the summary looks at each tile
    if model.transformer.norm is not None:
        h = model.transformer.norm(h)
    h_seq = model.seq_out_norm(h[:, 0])

    # Stream 2: residual MLP over the exact clue summary.
    c = model.con_in(enc.constraint_vec)
    clue_layers = [c[0]]
    for block in model.con_blocks:
        c = block(c)
        clue_layers.append(c[0])
    h_con = model.con_out_norm(c)

    # Fusion: a learned per-unit gate decides how much of each stream to keep.
    gate = model.fusion_gate(torch.cat([h_seq, h_con], dim=-1))
    h_blend = gate * h_seq + (1.0 - gate) * h_con
    mixed = model.fusion_proj(torch.cat([h_seq, h_con, h_blend], dim=-1))
    refined = model.final_norm(model.fusion_refine(mixed))

    logits, _value = model.head(refined, enc.constraint_vec)
    raw = {
        "history": history_layers,
        "attention": attention,
        "clues": clue_layers,
        "gate": gate[0],
        "mixed": [mixed[0], refined[0]],
        "probs": F.softmax(logits[0], dim=-1),
    }
    return logits[0], raw


def trace_layers(
    model: torch.nn.Module, history: Sequence[Tuple[str, int]], device: torch.device | str = "cpu"
) -> Optional[Dict[str, Any]]:
    """JSON-ready record of one forward pass, or None for architectures without the two streams."""
    if not isinstance(model, WordleNet):
        return None
    _, raw = forward_with_trace(model, history, device=device)

    probs = raw["probs"]
    k = min(MAX_LIT_WORDS, probs.numel())
    top_p, top_i = torch.topk(probs, k=k)
    # [word index, brightness 1..255]. Brightness is on a log scale (1e-8 -> 0, 1.0 -> 255) because
    # the network is usually sure of a handful of words and gives the rest almost nothing.
    span = -math.log10(MIN_WORD_PROB)
    words = [
        [int(i), max(1, round(255 * (math.log10(p) + span) / span))]
        for i, p in zip(top_i.tolist(), top_p.tolist())
        if p >= MIN_WORD_PROB
    ]
    return {
        "history": [_signed(t) for t in raw["history"]],
        "attention": [[round(float(v), 3) for v in a.tolist()] for a in raw["attention"]],
        "clues": [_signed(t) for t in raw["clues"]],
        "gate": _unit(raw["gate"]),
        "history_share": round(float(raw["gate"].mean().item()), 3),
        "mixed": [_signed(t) for t in raw["mixed"]],
        "words": words,
    }
