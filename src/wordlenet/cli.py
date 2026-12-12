"""Command-line interface for WordleNet (`play`, `watch`, `serve`, `eval`)."""

from __future__ import annotations

import argparse
import random
import sys
import webbrowser
from pathlib import Path
from typing import Optional, Sequence

import uvicorn

from wordlenet.data.vocab import load_vocab
from wordlenet.models.wordlenet import load_checkpoint
from wordlenet.training.evaluate import evaluate_model
from wordlenet.viewer.server import DEFAULT_CHECKPOINT, create_app
from wordlenet.viewer.terminal import watch_terminal_episode


def _cmd_watch(args: argparse.Namespace) -> int:
    app = create_app(checkpoint_path=args.checkpoint, device=args.device)
    url = f"http://{args.host}:{args.port}"
    print(f"\n  WordleNet Live Viewer running at {url}\n  Press Ctrl+C to stop.\n")
    if args.open:
        webbrowser.open(url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from wordlenet.web import create_web_app

    app = create_web_app(analytics_db=args.analytics_db, checkpoint_path=args.checkpoint)
    print(f"\n  WordleNet hosted site running at http://{args.host}:{args.port}/projects\n")
    # Behind nginx: the app reads the visitor IP from X-Real-IP itself (see web.app.client_ip).
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", proxy_headers=False)
    return 0


def _cmd_play(args: argparse.Namespace) -> int:
    vocab = load_vocab()
    splits = vocab.get_or_create_splits()
    model, _ = load_checkpoint(args.checkpoint, vocab, device=args.device)

    if args.word:
        secret = args.word.strip().lower()
        if secret not in vocab:
            print(
                f"Error: '{secret}' is not in the 12,953-word valid 5-letter English vocabulary.",
                file=sys.stderr,
            )
            return 1
    else:
        secret = random.choice(splits.test_words)

    watch_terminal_episode(
        model=model,
        vocab=vocab,
        secret_word=secret,
        delay=args.delay,
        temperature=args.temperature,
        allow_repeats=not args.no_repeats,
        device=args.device,
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    vocab = load_vocab()
    splits = vocab.get_or_create_splits()
    model, ckpt = load_checkpoint(args.checkpoint, vocab, device=args.device)

    if args.split == "test":
        words = splits.test_words
    elif args.split == "val":
        words = splits.val_words
    elif args.split == "train":
        words = splits.train_words
    else:
        words = vocab.answers

    ev = evaluate_model(
        model=model,
        vocab=vocab,
        secret_words=words,
        device=args.device,
        allow_repeats=not args.no_repeats,
    )
    print(f"\nCheckpoint : {args.checkpoint} ({ckpt.get('arch')}, {ckpt.get('head_type')} head)")
    print(f"Split      : {args.split} ({ev.num_games} words)")
    print(f"Mode       : {'Non-repeat' if args.no_repeats else 'Pure unconstrained argmax'}")
    print(f"Win Rate   : {ev.win_rate * 100:.2f}% ({ev.wins}/{ev.num_games})")
    print(f"Avg Guesses: {ev.avg_guesses:.3f} (won-only: {ev.avg_guesses_won:.3f})")
    print(f"Consistency: {ev.consistency_rate * 100:.2f}% | Repeat Rate: {ev.repeat_rate * 100:.3f}%")
    print(f"Latency    : {ev.mean_latency_ms:.3f} ms/move")
    print(f"Histogram  : {ev.guess_distribution}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wordlenet",
        description="WordleNet: End-to-end neural network Wordle solver and live interactive viewer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_watch = sub.add_parser("watch", help="Launch interactive web viewer to watch WordleNet play")
    p_watch.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p_watch.add_argument("--host", type=str, default="127.0.0.1")
    p_watch.add_argument("--port", type=int, default=8000)
    p_watch.add_argument("--device", type=str, default="cpu")
    p_watch.add_argument("--open", action="store_true", help="Open browser tab automatically")
    p_watch.set_defaults(func=_cmd_watch)

    p_serve = sub.add_parser("serve", help="Run the public hosted site (/projects + game + run analytics)")
    p_serve.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7500)
    p_serve.add_argument(
        "--analytics-db", type=Path, default=None,
        help="SQLite file for run analytics (default: $WORDLENET_ANALYTICS_DB or .cache/analytics.db)",
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_play = sub.add_parser("play", help="Watch WordleNet solve a word in the terminal")
    p_play.add_argument("--word", "-w", type=str, default=None, help="5-letter secret word (random unseen if omitted)")
    p_play.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p_play.add_argument("--delay", type=float, default=0.75, help="Seconds between moves (0 for instant)")
    p_play.add_argument("--temperature", type=float, default=0.0)
    p_play.add_argument("--no-repeats", action="store_true")
    p_play.add_argument("--device", type=str, default="cpu")
    p_play.set_defaults(func=_cmd_play)

    p_eval = sub.add_parser("eval", help="Evaluate a trained checkpoint on Wordle benchmark splits")
    p_eval.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p_eval.add_argument("--split", choices=["test", "val", "train", "all"], default="test")
    p_eval.add_argument("--no-repeats", action="store_true")
    p_eval.add_argument("--device", type=str, default="cpu")
    p_eval.set_defaults(func=_cmd_eval)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
