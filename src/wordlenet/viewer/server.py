"""FastAPI interactive web server for watching WordleNet play live in the browser."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from wordlenet.data.vocab import WordleVocab, load_vocab
from wordlenet.engine.feedback import WIN_PATTERN, encode_pattern
from wordlenet.models.wordlenet import load_checkpoint
from wordlenet.training.evaluate import play_episode, predict_next_move

STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[3] / "checkpoints" / "wordlenet_best.pt"
DEFAULT_RESULTS = Path(__file__).resolve().parents[3] / "results" / "experiments.json"

CURATED_CHALLENGES = [
    {"word": "crane", "tag": "Classic"},
    {"word": "quart", "tag": "Unseen Test"},
    {"word": "mummy", "tag": "Triple Letter"},
    {"word": "vivid", "tag": "Double Pair"},
    {"word": "wight", "tag": "_IGHT Trap"},
    {"word": "jazzy", "tag": "Rare Letters"},
    {"word": "parer", "tag": "_ARER Trap"},
    {"word": "fjord", "tag": "Consonant Heavy"},
    {"word": "bytes", "tag": "Non-Answer Plural"},
]


class SolveRequest(BaseModel):
    secret: str = Field(..., min_length=5, max_length=5, description="Valid 5-letter English word")
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    allow_repeats: bool = Field(True)
    top_k: int = Field(10, ge=1, le=25)


class HistoryItem(BaseModel):
    guess: str = Field(..., min_length=5, max_length=5)
    tiles: List[int] = Field(..., min_length=5, max_length=5)


class NextMoveRequest(BaseModel):
    history: List[HistoryItem] = Field(default_factory=list)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    allow_repeats: bool = Field(False)
    top_k: int = Field(10, ge=1, le=25)


def _strategy_label(turn: int, entropy_bits: float, is_consistent: bool, is_win: bool) -> str:
    if is_win:
        return "Solved!"
    if turn == 1:
        return "Opening Probe"
    if not is_consistent and entropy_bits > 0.8:
        return "Information Probe"
    if entropy_bits < 0.35:
        return "Locked On"
    if entropy_bits < 1.5:
        return "Narrowing Candidates"
    return "Exploring Space"


def create_app(
    checkpoint_path: Path | str | None = None,
    vocab: Optional[WordleVocab] = None,
    model: Optional[torch.nn.Module] = None,
    device: str = "cpu",
) -> FastAPI:
    """Create the interactive WordleNet FastAPI application."""
    app = FastAPI(title="WordleNet Live Viewer", version="1.0.0")
    v = vocab or load_vocab()
    splits = v.get_or_create_splits()
    test_set = set(splits.test_words)

    ckpt_meta: Dict[str, Any] = {}
    if model is None:
        ckpt_p = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT
        if not ckpt_p.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at {ckpt_p}. Train a model first or pass --checkpoint."
            )
        loaded_model, ckpt_meta = load_checkpoint(ckpt_p, v, device=device)
    else:
        loaded_model = model.to(device)
        loaded_model.eval()

    num_params = sum(p.numel() for p in loaded_model.parameters())
    exp_summary: Dict[str, Any] = {}
    if DEFAULT_RESULTS.exists():
        try:
            exp_summary = json.loads(DEFAULT_RESULTS.read_text())
        except Exception:
            exp_summary = {}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(STATIC_HTML.read_text(encoding="utf-8"))

    @app.get("/api/info")
    def get_info() -> Dict[str, Any]:
        challenges = []
        for item in CURATED_CHALLENGES:
            w = item["word"]
            if w in v:
                challenges.append(
                    {
                        "word": w,
                        "tag": item["tag"],
                        "is_unseen_test": w in test_set,
                        "is_official_answer": w in v.answer_to_ans_id,
                    }
                )
        return {
            "model_name": "WordleNet",
            "arch": ckpt_meta.get("arch", type(loaded_model).__name__),
            "head_type": ckpt_meta.get("head_type", "compositional"),
            "num_parameters": num_params,
            "vocab_size": v.vocab_size,
            "num_answers": v.num_answers,
            "num_test_words": len(splits.test_words),
            "metrics": ckpt_meta.get("metrics", {}),
            "challenges": challenges,
            "has_experiment_results": bool(exp_summary),
        }

    @app.get("/api/validate/{word}")
    def validate_word(word: str) -> Dict[str, Any]:
        w = word.strip().lower()
        valid = w in v
        return {
            "word": w,
            "valid": valid,
            "is_official_answer": w in v.answer_to_ans_id,
            "is_unseen_test": w in test_set,
        }

    @app.get("/api/random")
    def random_word(pool: str = "test") -> Dict[str, Any]:
        if pool == "test":
            w = random.choice(splits.test_words)
        elif pool == "allowed":
            w = random.choice(v.allowed)
        else:
            w = random.choice(v.answers)
        return {
            "word": w,
            "pool": pool,
            "is_unseen_test": w in test_set,
            "is_official_answer": w in v.answer_to_ans_id,
        }

    @app.post("/api/solve")
    def solve_word(req: SolveRequest) -> Dict[str, Any]:
        secret = req.secret.strip().lower()
        if secret not in v:
            raise HTTPException(
                status_code=400,
                detail=f"'{secret.upper()}' is not in the 12,953-word valid 5-letter English dictionary.",
            )

        trace = play_episode(
            model=loaded_model,
            vocab=v,
            secret_word=secret,
            device=device,
            top_k=req.top_k,
            temperature=req.temperature,
            allow_repeats=req.allow_repeats,
        )

        steps_out = []
        for st in trace.steps:
            steps_out.append(
                {
                    "turn": st.turn,
                    "guess": st.guess,
                    "pattern": st.pattern,
                    "tiles": list(st.tiles),
                    "top_predictions": [
                        {"word": w, "prob": round(p, 6)} for w, p in st.top_predictions
                    ],
                    "policy_entropy_bits": round(st.policy_entropy_bits, 4),
                    "value_estimate": round(st.value_estimate, 4),
                    "latency_ms": round(st.latency_ms, 3),
                    "is_consistent": st.is_consistent_guess,
                    "is_repeat": st.is_repeat_guess,
                    "strategy": _strategy_label(
                        st.turn, st.policy_entropy_bits, st.is_consistent_guess, st.pattern == WIN_PATTERN
                    ),
                }
            )

        return {
            "secret": secret,
            "is_unseen_test": secret in test_set,
            "is_official_answer": secret in v.answer_to_ans_id,
            "won": trace.won,
            "num_turns": trace.num_turns,
            "steps": steps_out,
        }

    @app.post("/api/next-move")
    def next_move(req: NextMoveRequest) -> Dict[str, Any]:
        history: List[Tuple[str, int]] = []
        for item in req.history:
            g = item.guess.strip().lower()
            if g not in v:
                raise HTTPException(status_code=400, detail=f"Invalid guess word: {g}")
            if any(t not in (0, 1, 2) for t in item.tiles):
                raise HTTPException(status_code=400, detail="Tile codes must be 0, 1, or 2.")
            history.append((g, encode_pattern(item.tiles)))

        pred = predict_next_move(
            model=loaded_model,
            vocab=v,
            history=history,
            device=device,
            top_k=req.top_k,
            temperature=req.temperature,
            allow_repeats=req.allow_repeats,
        )
        turn_num = len(history) + 1
        return {
            "turn": turn_num,
            "guess": pred["word"],
            "top_predictions": [
                {"word": w, "prob": round(p, 6)} for w, p in pred["top_predictions"]
            ],
            "policy_entropy_bits": round(pred["policy_entropy_bits"], 4),
            "value_estimate": round(pred["value_estimate"], 4),
            "latency_ms": round(pred["latency_ms"], 3),
            "is_consistent": pred["is_consistent"],
            "is_repeat": pred["is_repeat"],
            "strategy": _strategy_label(
                turn_num, pred["policy_entropy_bits"], pred["is_consistent"], False
            ),
        }

    return app
