"""Animated Rich terminal viewer for watching WordleNet solve any 5-letter English word."""

from __future__ import annotations

import time
from typing import Optional

import torch
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from wordlenet.data.vocab import WordleVocab
from wordlenet.engine.feedback import GRAY, GREEN, YELLOW
from wordlenet.training.evaluate import EpisodeTrace, StepTrace, play_episode

TILE_STYLES = {
    GRAY: "bold white on #3a3a3c",
    YELLOW: "bold white on #b59f3b",
    GREEN: "bold white on #538d4e",
}


def _render_board(steps: list[StepTrace], revealed_turns: int, max_turns: int = 6) -> Panel:
    lines: list[Text] = []
    for row in range(max_turns):
        t = Text("  ")
        if row < revealed_turns:
            st = steps[row]
            for pos, ch in enumerate(st.guess.upper()):
                style = TILE_STYLES[st.tiles[pos]]
                t.append(f" {ch} ", style=style)
                t.append(" ")
            tag = "  ✓ SOLVED" if st.pattern == 242 else ("  [probe]" if not st.is_consistent_guess else "")
            if tag:
                t.append(tag, style="bold #6ee7b7" if st.pattern == 242 else "dim #94a3b8")
        else:
            for _ in range(5):
                t.append(" · ", style="dim white on #1e222d")
                t.append(" ")
        lines.append(t)

    body = Text("\n\n").join(lines)
    return Panel(
        body,
        title="[bold cyan]WordleNet Board[/bold cyan]",
        border_style="#334155",
        padding=(1, 2),
    )


def _render_inspector(step: Optional[StepTrace]) -> Panel:
    if step is None:
        return Panel(
            "[dim]Initializing neural forward pass...[/dim]",
            title="[bold magenta]Neural Policy Inspector[/bold magenta]",
            border_style="#334155",
        )

    table = Table(show_header=True, header_style="bold #94a3b8", box=None, expand=True)
    table.add_column("Rank", width=4, justify="right")
    table.add_column("Word", width=7)
    table.add_column("Prob", width=7, justify="right")
    table.add_column("Distribution", ratio=1)

    for rank, (w, prob) in enumerate(step.top_predictions[:8], start=1):
        bar_len = int(round(prob * 22))
        bar = "█" * bar_len + "░" * (22 - bar_len)
        is_chosen = w == step.guess
        style = "bold #6ee7b7" if is_chosen else "white"
        table.add_row(
            f"#{rank}",
            f"[{style}]{w.upper()}[/{style}]",
            f"{prob * 100:5.1f}%",
            f"[#38bdf8]{bar}[/#38bdf8]" if is_chosen else f"[dim #64748b]{bar}[/dim #64748b]",
        )

    footer = (
        f"\n[bold]Turn:[/bold] {step.turn}/6   "
        f"[bold]Entropy:[/bold] {step.policy_entropy_bits:.2f} bits   "
        f"[bold]Value:[/bold] {step.value_estimate:+.2f}   "
        f"[bold]Latency:[/bold] {step.latency_ms:.2f} ms"
    )
    wrapper = Table.grid(expand=True)
    wrapper.add_row(table)
    wrapper.add_row(footer)
    return Panel(
        wrapper,
        title="[bold magenta]Neural Policy Inspector (12,953-word Softmax)[/bold magenta]",
        border_style="#334155",
        padding=(1, 1),
    )


def watch_terminal_episode(
    model: torch.nn.Module,
    vocab: WordleVocab,
    secret_word: str,
    delay: float = 0.85,
    temperature: float = 0.0,
    allow_repeats: bool = True,
    device: torch.device | str = "cpu",
    console: Optional[Console] = None,
) -> EpisodeTrace:
    """Animate WordleNet solving `secret_word` step-by-step in the terminal."""
    cons = console or Console()
    trace = play_episode(
        model=model,
        vocab=vocab,
        secret_word=secret_word,
        device=device,
        temperature=temperature,
        allow_repeats=allow_repeats,
    )

    def make_view(revealed: int) -> Layout:
        layout = Layout()
        layout.split_row(
            Layout(_render_board(trace.steps, revealed), name="board", ratio=5),
            Layout(
                _render_inspector(trace.steps[revealed - 1] if revealed > 0 else None),
                name="inspector",
                ratio=7,
            ),
        )
        return layout

    cons.print(
        f"\n[bold white]Target Secret:[/bold white] [bold yellow]{secret_word.upper()}[/bold yellow]  "
        f"[dim](valid 5-letter English word; pure neural forward pass)[/dim]\n"
    )

    if delay <= 0:
        cons.print(make_view(len(trace.steps)))
    else:
        with Live(make_view(0), console=cons, refresh_per_second=10, transient=False) as live:
            for k in range(1, len(trace.steps) + 1):
                time.sleep(delay)
                live.update(make_view(k))

    if trace.won:
        cons.print(
            f"\n[bold #6ee7b7]Solved '{secret_word.upper()}' in {trace.num_turns}/6 guesses![/bold #6ee7b7]\n"
        )
    else:
        cons.print(
            f"\n[bold red]Did not solve '{secret_word.upper()}' within 6 guesses.[/bold red]\n"
        )
    return trace
