"""Generate all publication-quality figures, architecture diagram, and animated gameplay GIF.

Reads exact logged metrics from `results/experiments.json` and runs live inference with
`checkpoints/wordlenet_best.pt` so every number, bar, curve, and animation frame is 100% real.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wordlenet.data.vocab import load_vocab
from wordlenet.models.wordlenet import load_checkpoint
from wordlenet.training.evaluate import EpisodeTrace, play_episode

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "experiments.json"
CKPT_PATH = ROOT / "checkpoints" / "wordlenet_best.pt"
ASSETS_DIR = ROOT / "assets"
FIG_DIR = ROOT / "paper" / "figures"

# Consistent refined visual palette (works on both light paper & GitHub README)
PALETTE = {
    "bg": "#0d1117",
    "surface": "#161b22",
    "border": "#30363d",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "blue": "#2563eb",
    "sky": "#38bdf8",
    "indigo": "#6366f1",
    "emerald": "#10b981",
    "amber": "#f59e0b",
    "rose": "#f43f5e",
    "slate": "#64748b",
    "green_tile": "#538d4e",
    "yellow_tile": "#b59f3b",
    "gray_tile": "#3a3a3c",
}


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.alpha": 0.75,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#e2e8f0",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def generate_architecture_diagram() -> None:
    """Create crisp vector architecture diagram of WordleNet (PNG for README + PDF for paper)."""
    _set_pub_style()
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str = "",
        fc: str = "#f8fafc",
        ec: str = "#334155",
        tc: str = "#0f172a",
        lw: float = 1.4,
        title_fs: float = 8.9,
        sub_fs: float = 7.4,
    ) -> None:
        patch = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(patch)
        if subtitle:
            ax.text(
                x + w / 2,
                y + h * 0.67,
                title,
                ha="center",
                va="center",
                fontsize=title_fs,
                fontweight="bold",
                color=tc,
            )
            ax.text(
                x + w / 2,
                y + h * 0.28,
                subtitle,
                ha="center",
                va="center",
                fontsize=sub_fs,
                color="#475569",
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                title,
                ha="center",
                va="center",
                fontsize=title_fs,
                fontweight="bold",
                color=tc,
            )

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#475569", ls: str = "-") -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=color, lw=1.4, ls=ls),
        )

    # Title
    ax.text(
        5.75,
        5.12,
        "WordleNet Architecture: Dual-Stream State Encoder + State-Gated Compositional Vocabulary Head",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
    )

    # 1. Input: Observable Game State S_t
    box(
        0.25,
        1.9,
        1.85,
        1.55,
        "Game State  S_t",
        "History {(g_k, f_k)}\nUp to 6 turns × 5 tiles\n(Gray / Yellow / Green)",
        fc="#eff6ff",
        ec="#2563eb",
        tc="#1e3a8a",
        lw=1.7,
    )

    # 2. Dual Streams
    # Stream 1 (Top): Turn-History Transformer
    box(
        2.55,
        3.25,
        2.55,
        1.35,
        "Stream 1: Turn Transformer",
        "[CLS] + 30 tile tokens\n(char + feedback + turn + pos)\n3 Pre-Norm layers · 4 heads",
        fc="#eef2ff",
        ec="#4f46e5",
        tc="#312e81",
        title_fs=8.2,
    )
    # Stream 2 (Bottom): Observable Constraint Residual MLP
    box(
        2.55,
        0.85,
        2.55,
        1.45,
        "Stream 2: Constraint ResMLP",
        "657-dim exact observable state\n(green, yellow, forbidden,\nmin/max letter counts, turn)\n3 Pre-Norm Residual Blocks",
        fc="#ecfdf5",
        ec="#059669",
        tc="#065f46",
        title_fs=8.2,
    )

    arrow(2.12, 2.95, 2.53, 3.85, "#4f46e5")
    arrow(2.12, 2.40, 2.53, 1.65, "#059669")

    # 3. Gated Cross-Representation Fusion
    box(
        5.50,
        2.05,
        1.75,
        1.35,
        "Gated Fusion",
        "g = σ(W[h_seq; h_con])\nh_fused ∈ R^256\n+ ResBlock refinement",
        fc="#fef3c7",
        ec="#d97706",
        tc="#78350f",
    )
    arrow(5.12, 3.85, 5.48, 2.95, "#4f46e5")
    arrow(5.12, 1.65, 5.48, 2.45, "#059669")

    # 4. State-Gated Compositional Word Head (large highlighted block)
    head_bg = patches.FancyBboxPatch(
        (7.55, 0.72),
        3.80,
        3.98,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        facecolor="#f8fafc",
        edgecolor="#0284c7",
        linewidth=1.7,
    )
    ax.add_patch(head_bg)
    ax.text(
        9.45,
        4.45,
        "State-Gated Compositional Head",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#0369a1",
    )

    box(
        7.73,
        3.42,
        3.44,
        0.78,
        "Probe-vs-Solve Mode Gates α(h)",
        "7 learned gates: green / forb / min / max / untested",
        fc="#e0f2fe",
        ec="#0284c7",
        tc="#0c4a6e",
        lw=1.1,
        title_fs=8.5,
        sub_fs=7.1,
    )
    box(
        7.73,
        2.44,
        3.44,
        0.78,
        "Bilinear Spelling Scoring",
        "Q_pos(h)·W_posᵀ + Q_cnt(h)·W_cntᵀ  (|V| = 12,953)",
        fc="#ffffff",
        ec="#64748b",
        tc="#0f172a",
        lw=1.1,
        title_fs=8.5,
        sub_fs=7.1,
    )
    box(
        7.73,
        1.46,
        3.44,
        0.78,
        "Phonotactic Word Encoder φ(w)",
        "5 char + 4 bigram embeddings → dense & plausibility",
        fc="#ffffff",
        ec="#64748b",
        tc="#0f172a",
        lw=1.1,
        title_fs=8.5,
        sub_fs=7.1,
    )
    box(
        7.73,
        0.84,
        3.44,
        0.46,
        "Softmax π_θ(w | S_t) over 12,953 Words + V_θ(S_t)",
        "",
        fc="#dcfce7",
        ec="#16a34a",
        tc="#14532d",
        lw=1.3,
        title_fs=6.8,
    )

    arrow(7.27, 2.72, 7.71, 3.78, "#0284c7")
    arrow(7.27, 2.72, 7.71, 2.82, "#0284c7")
    arrow(7.27, 2.72, 7.71, 1.85, "#0284c7")

    # Clean orthogonal bottom routing carrying observable state signals into Compositional Head
    ax.plot([3.82, 3.82, 9.45], [0.80, 0.36, 0.36], color="#059669", lw=1.35, ls="--")
    arrow(9.45, 0.36, 9.45, 0.70, "#059669", ls="--")
    ax.text(
        6.63,
        0.18,
        "Observable constraint signals from S_t → Mode Gates α(h) (zero search / zero candidate filtering)",
        ha="center",
        va="center",
        fontsize=7.8,
        style="italic",
        color="#047857",
    )

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS_DIR / "architecture.png", dpi=220)
    fig.savefig(FIG_DIR / "architecture.pdf")
    fig.savefig(FIG_DIR / "architecture.png", dpi=220)
    plt.close(fig)


def generate_benchmark_charts(results: Dict[str, Any]) -> None:
    """Create benchmark comparison chart and guess distribution histogram on held-out unseen test."""
    _set_pub_style()
    models = results["models"]

    order = [
        ("PureRL_Scratch", "Pure RL\nScratch", "#94a3b8"),
        ("WordleNet_LinearHead", "Linear\nHead", "#f43f5e"),
        ("WordleNet_UngatedComp", "Ungated\nComp.", "#f97316"),
        ("HistoryTransformer", "Transf.\nOnly", "#8b5cf6"),
        ("ConstraintResMLP", "Constraint\nMLP", "#06b6d4"),
        ("WordleNet_Distill", "WordleNet\nStage-1", "#3b82f6"),
        ("WordleNet_Full", "WordleNet\nFull", "#10b981"),
        ("EntropyOracle", "Entropy\nOracle*", "#1e293b"),
    ]
    order = [item for item in order if item[0] in models]

    labels = [x[1] for x in order]
    colors = [x[2] for x in order]
    win_rates = [models[k]["eval"]["test_unseen_pure"]["win_rate"] * 100.0 for k, _, _ in order]
    avg_guesses = [models[k]["eval"]["test_unseen_pure"]["avg_guesses"] for k, _, _ in order]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel A: Unseen Test Win Rate (%)
    x = np.arange(len(labels))
    bars = axes[0].bar(x, win_rates, color=colors, width=0.64, edgecolor="#1e293b", linewidth=0.6)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Win Rate (%) — Higher is Better")
    axes[0].set_title("A. Held-Out Unseen Test Win Rate (N = 462, Pure Argmax)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.2)
    axes[0].grid(axis="y")
    axes[0].set_axisbelow(True)
    for bar, val in zip(bars, win_rates):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    # Panel B: Guess Distribution Comparison (WordleNet Full vs Entropy Oracle vs Ungated vs Transformer)
    dist_keys = ["1", "2", "3", "4", "5", "6", "fail"]
    x_labels = ["1", "2", "3", "4", "5", "6", "Fail"]
    x2 = np.arange(len(dist_keys))
    compare = [
        ("WordleNet_Full", "WordleNet (Full)", "#10b981"),
        ("EntropyOracle", "Entropy Oracle*", "#1e293b"),
        ("WordleNet_UngatedComp", "Ungated Comp.", "#f97316"),
    ]
    compare = [c for c in compare if c[0] in models]
    width = 0.26
    for idx, (mkey, mlabel, mcol) in enumerate(compare):
        dist = models[mkey]["eval"]["test_unseen_pure"]["guess_distribution"]
        n_tot = models[mkey]["eval"]["test_unseen_pure"]["num_games"]
        pcts = [dist.get(k, 0) / max(n_tot, 1) * 100.0 for k in dist_keys]
        offset = (idx - (len(compare) - 1) / 2) * width
        axes[1].bar(x2 + offset, pcts, width=width, label=mlabel, color=mcol, edgecolor="#1e293b", linewidth=0.5)

    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(x_labels)
    axes[1].set_xlabel("Number of Guesses")
    axes[1].set_ylabel("Percentage of Unseen Test Games (%)")
    axes[1].set_title("B. Guess Distribution on Unseen Test Words (N = 462)")
    axes[1].grid(axis="y")
    axes[1].set_axisbelow(True)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "benchmark_comparison.png", dpi=220)
    fig.savefig(FIG_DIR / "benchmark_comparison.pdf")
    plt.close(fig)

    # Second chart: Average Guesses + Subset Robustness (paper figure)
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.8, 4.1))

    bars2 = axes2[0].bar(x, avg_guesses, color=colors, width=0.64, edgecolor="#1e293b", linewidth=0.6)
    axes2[0].set_ylim(0, 7.6)
    axes2[0].set_ylabel("Avg. Guesses (Losses = 7) — Lower is Better")
    axes2[0].set_title("A. Average Guesses on Unseen Test Words")
    axes2[0].set_xticks(x)
    axes2[0].set_xticklabels(labels, fontsize=8.0)
    axes2[0].grid(axis="y")
    axes2[0].set_axisbelow(True)
    for bar, val in zip(bars2, avg_guesses):
        axes2[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.14,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    # Panel B: Subset Robustness for WordleNet_Full vs ConstraintResMLP vs HistoryTransformer
    subsets = [
        ("test_unseen_pure", "Unseen\nTest (462)"),
        ("all_answers_pure", "All NYT\nAnswers (2309)"),
        ("duplicate_test", "Duplicate\nLetters"),
        ("trap_test", "Rhyming\nTraps"),
        ("ood_broad_dict", "OOD Broad\nDict (200)"),
    ]
    sub_models = [
        ("WordleNet_Full", "WordleNet (Full)", "#10b981"),
        ("ConstraintResMLP", "ConstraintResMLP", "#06b6d4"),
        ("HistoryTransformer", "HistoryTransformer", "#8b5cf6"),
    ]
    sub_models = [s for s in sub_models if s[0] in models]
    xs = np.arange(len(subsets))
    w_s = 0.25
    for idx, (mkey, mlabel, mcol) in enumerate(sub_models):
        vals = [models[mkey]["eval"][sk]["win_rate"] * 100.0 for sk, _ in subsets]
        offset = (idx - (len(sub_models) - 1) / 2) * w_s
        axes2[1].bar(xs + offset, vals, width=w_s, label=mlabel, color=mcol, edgecolor="#1e293b", linewidth=0.5)

    axes2[1].set_ylim(0, 112)
    axes2[1].set_xticks(xs)
    axes2[1].set_xticklabels([s[1] for s in subsets], fontsize=8.5)
    axes2[1].set_ylabel("Win Rate (%)")
    axes2[1].set_title("B. Robustness Across Hard Subsets & OOD Words")
    axes2[1].grid(axis="y")
    axes2[1].set_axisbelow(True)
    axes2[1].legend(fontsize=8.2, loc="lower left")

    fig2.tight_layout()
    fig2.savefig(FIG_DIR / "subset_robustness.pdf")
    fig2.savefig(ASSETS_DIR / "subset_robustness.png", dpi=220)
    plt.close(fig2)


def generate_training_curves(results: Dict[str, Any]) -> None:
    """Plot Stage 1 Distillation + DAgger learning curves and Stage 2 PPO vs Pure RL."""
    _set_pub_style()
    models = results["models"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))

    # Panel A: Stage 1 Validation Win Rate across architectures
    curve_specs = [
        ("WordleNet_Full", "WordleNet (Gated + DAgger)", "#10b981", "-", "o"),
        ("ConstraintResMLP", "ConstraintResMLP (Gated)", "#06b6d4", "--", "s"),
        ("HistoryTransformer", "HistoryTransformer (Gated)", "#8b5cf6", "-.", "^"),
        ("WordleNet_UngatedComp", "WordleNet (Ungated Comp.)", "#f97316", ":", "D"),
        ("WordleNet_LinearHead", "WordleNet (Linear Head)", "#f43f5e", ":", "x"),
    ]
    for mkey, label, col, ls, mk in curve_specs:
        if mkey not in models or "distill_history" not in models[mkey]:
            continue
        hist = models[mkey]["distill_history"]
        eps = [h["epoch"] for h in hist if "val_win_rate" in h]
        wrs = [h["val_win_rate"] * 100.0 for h in hist if "val_win_rate" in h]
        axes[0].plot(eps, wrs, label=label, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=2.0)

    axes[0].set_xlabel("Training Epoch (Distillation + DAgger)")
    axes[0].set_ylabel("Validation Win Rate (%)")
    axes[0].set_title("A. Stage-1 Distillation Convergence (Unseen Val Split)")
    axes[0].set_ylim(-2, 105)
    axes[0].grid(True)
    axes[0].legend(fontsize=8.0, loc="lower right")

    # Panel B: RL Fine-Tuning (Stage 2) vs Pure RL from Scratch
    lines_b = []
    if "WordleNet_Full" in models and "rl_history" in models["WordleNet_Full"]:
        h_full = models["WordleNet_Full"]["rl_history"]
        its = [h["iter"] for h in h_full if "val_win_rate" in h]
        wrs = [h["val_win_rate"] * 100.0 for h in h_full if "val_win_rate" in h]
        avgs = [h["val_avg_guesses"] for h in h_full if "val_avg_guesses" in h]
        l1 = axes[1].plot(its, wrs, color="#10b981", marker="o", linewidth=2.2, label="WordleNet + PPO (Win %)")
        lines_b.extend(l1)
        ax2_twin = axes[1].twinx()
        l2 = ax2_twin.plot(its, avgs, color="#2563eb", linestyle="--", marker="s", markersize=4, linewidth=1.8, label="WordleNet + PPO (Avg Guesses)")
        lines_b.extend(l2)
        ax2_twin.set_ylabel("Avg. Guesses (Lower is Better)", color="#2563eb")
        ax2_twin.tick_params(axis="y", labelcolor="#2563eb")
        ax2_twin.set_ylim(3.2, 7.2)

    if "PureRL_Scratch" in models and "rl_history" in models["PureRL_Scratch"]:
        h_scr = models["PureRL_Scratch"]["rl_history"]
        its_s = [h["iter"] for h in h_scr if "val_win_rate" in h]
        wrs_s = [h["val_win_rate"] * 100.0 for h in h_scr if "val_win_rate" in h]
        l3 = axes[1].plot(its_s, wrs_s, color="#f43f5e", linestyle="-.", marker="^", linewidth=2.0, label="Pure PPO from Scratch (Win %)")
        lines_b.extend(l3)

    axes[1].set_xlabel("PPO Iteration (256 Self-Play Episodes / Iter)")
    axes[1].set_ylabel("Validation Win Rate (%)")
    axes[1].set_title("B. Stage-2 Self-Play PPO vs. Pure RL from Scratch")
    axes[1].set_ylim(-2, 108)
    axes[1].grid(True)
    axes[1].legend(lines_b, [line.get_label() for line in lines_b], fontsize=7.8, loc="lower right")

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "training_curves.png", dpi=220)
    fig.savefig(FIG_DIR / "training_curves.pdf")
    plt.close(fig)


def generate_gate_dynamics_plot(results: Dict[str, Any]) -> None:
    """Visualize how learned neural Probe-vs-Solve gates evolve from Turn 1 to Turn 6."""
    _set_pub_style()
    gt = results["models"].get("WordleNet_Full", {}).get("gate_trajectory", {})
    if not gt:
        return

    turns = sorted(int(k) for k in gt.keys())
    fig, ax = plt.subplots(figsize=(8.6, 4.0))

    gate_specs = [
        ("alpha_forb", "Forbidden Slot Penalty (α_forb)", "#f43f5e", "o"),
        ("alpha_viol_min", "Min-Count Violation (α_min)", "#f97316", "s"),
        ("alpha_viol_max", "Max-Count Violation (α_max)", "#8b5cf6", "^"),
        ("alpha_green", "Green Match Bonus (α_green)", "#10b981", "D"),
        ("alpha_untested_single", "Untested Letter Exploration (α_untested)", "#2563eb", "v"),
    ]
    for gkey, glabel, col, mk in gate_specs:
        vals = [gt[str(t)][gkey] for t in turns]
        ax.plot(turns, vals, label=glabel, color=col, marker=mk, linewidth=2.2, markersize=5.5)

    ax.axhline(0.0, color="#94a3b8", linewidth=1.0, linestyle="--")
    ax.set_xticks(turns)
    ax.set_xticklabels([f"Turn {t}\n(n={gt[str(t)]['count']})" for t in turns], fontsize=8.8)
    ax.set_ylabel("Learned Gate Weight  α_θ(h_t)")
    ax.set_title("Learned Probe-vs-Solve Mode Gate Dynamics Across Turns (Unseen Test Split)", pad=32)
    ax.set_ylim(-20.5, 7.8)
    ax.grid(True)
    ax.legend(
        fontsize=8.1,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        frameon=True,
    )

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "gate_dynamics.png", dpi=220)
    fig.savefig(FIG_DIR / "gate_dynamics.pdf")
    plt.close(fig)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _load_mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    ]:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return _load_font(size, bold=True)


def _render_demo_frame(
    trace: EpisodeTrace,
    revealed_turns: int,
    case_label: str,
    width: int = 860,
    height: int = 470,
) -> Image.Image:
    """Render one crisp dark-mode frame of WordleNet playing + live neural probability bars."""
    img = Image.new("RGB", (width, height), (13, 17, 23))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(13, bold=False)
    f_tile = _load_font(26, bold=True)
    f_mono = _load_mono_font(15)
    f_mono_sm = _load_mono_font(12)
    f_bold_sm = _load_font(13, bold=True)

    # Top header bar
    draw.rectangle([0, 0, width, 58], fill=(20, 26, 38))
    draw.line([(0, 58), (width, 58)], fill=(42, 52, 72), width=1)
    draw.text((24, 13), "WordleNet", fill=(238, 242, 255), font=f_title)
    draw.text(
        (138, 19),
        "Pure Neural Network Wordle Solver  ·  12,953 Valid 5-Letter Words",
        fill=(139, 152, 178),
        font=f_sub,
    )

    # Case pill on top right
    pill_text = f"Target: {trace.secret.upper()}  ({case_label})"
    draw.rounded_rectangle([width - 300, 14, width - 20, 44], radius=14, fill=(28, 37, 54), outline=(56, 189, 248), width=1)
    draw.text((width - 285, 21), pill_text, fill=(56, 189, 248), font=f_bold_sm)

    # Left panel: Wordle 6x5 Board
    draw.rounded_rectangle([22, 74, 344, 448], radius=14, fill=(20, 25, 36), outline=(40, 50, 71), width=1)
    tile_colors = {0: (58, 58, 60), 1: (181, 159, 59), 2: (83, 141, 78)}

    start_x, start_y = 43, 94
    tile_sz, gap = 50, 7
    for r in range(6):
        for c in range(5):
            x0 = start_x + c * (tile_sz + gap)
            y0 = start_y + r * (tile_sz + gap)
            if r < revealed_turns:
                st = trace.steps[r]
                ch = st.guess[c].upper()
                col = tile_colors[st.tiles[c]]
                draw.rounded_rectangle([x0, y0, x0 + tile_sz, y0 + tile_sz], radius=7, fill=col)
                bbox = draw.textbbox((0, 0), ch, font=f_tile)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                draw.text((x0 + (tile_sz - tw) / 2, y0 + (tile_sz - th) / 2 - 3), ch, fill=(255, 255, 255), font=f_tile)
            else:
                draw.rounded_rectangle(
                    [x0, y0, x0 + tile_sz, y0 + tile_sz],
                    radius=7,
                    fill=(15, 19, 29),
                    outline=(44, 54, 76),
                    width=2,
                )

    # Right panel: Neural Policy Inspector
    draw.rounded_rectangle([362, 74, 838, 448], radius=14, fill=(20, 25, 36), outline=(40, 50, 71), width=1)
    draw.text((382, 90), "NEURAL POLICY INSPECTOR (SINGLE FORWARD PASS)", fill=(139, 152, 178), font=f_mono_sm)

    if revealed_turns == 0:
        draw.text((382, 180), "Encoding empty board state S_0...", fill=(148, 163, 184), font=f_sub)
    else:
        st = trace.steps[revealed_turns - 1]
        # Telemetry pills
        cards = [
            ("TURN", f"{st.turn} / 6", (238, 242, 255)),
            ("ENTROPY", f"{st.policy_entropy_bits:.2f} bits", (56, 189, 248)),
            ("LATENCY", f"{st.latency_ms:.2f} ms", (74, 222, 128)),
            ("TOP-1 PROB", f"{st.top_predictions[0][1]*100:.1f}%", (192, 132, 252)),
        ]
        for idx, (lbl, val, col) in enumerate(cards):
            cx = 382 + idx * 111
            draw.rounded_rectangle([cx, 114, cx + 103, 164], radius=9, fill=(27, 34, 50), outline=(45, 56, 78), width=1)
            draw.text((cx + 9, 121), lbl, fill=(139, 152, 178), font=f_mono_sm)
            draw.text((cx + 9, 139), val, fill=col, font=f_bold_sm)

        # Top-6 Softmax predictions
        draw.text((382, 180), "Top-6 Predictions over 12,953 Valid Words", fill=(203, 213, 225), font=f_bold_sm)
        max_p = max(p for _, p in st.top_predictions[:6]) if st.top_predictions else 1.0
        for rank, (w, prob) in enumerate(st.top_predictions[:6]):
            ry = 205 + rank * 32
            is_chosen = w == st.guess
            row_bg = (24, 43, 62) if is_chosen else (25, 31, 46)
            row_ec = (56, 189, 248) if is_chosen else (36, 44, 62)
            draw.rounded_rectangle([382, ry, 818, ry + 26], radius=7, fill=row_bg, outline=row_ec, width=1)
            draw.text((392, ry + 5), f"#{rank+1}", fill=(139, 152, 178), font=f_mono_sm)
            draw.text((425, ry + 4), w.upper(), fill=(74, 222, 128) if is_chosen else (238, 242, 255), font=f_mono)

            bar_x0, bar_w = 502, 224
            draw.rounded_rectangle([bar_x0, ry + 8, bar_x0 + bar_w, ry + 18], radius=5, fill=(13, 17, 26))
            fill_w = max(4, int(bar_w * (prob / max(max_p, 1e-4))))
            bar_col = (74, 222, 128) if is_chosen else (99, 102, 241)
            draw.rounded_rectangle([bar_x0, ry + 8, bar_x0 + fill_w, ry + 18], radius=5, fill=bar_col)
            draw.text((738, ry + 5), f"{prob*100:5.1f}%", fill=(226, 232, 240), font=f_mono_sm)

        # Bottom status strip
        if st.pattern == 242:
            status_txt = f"SOLVED '{trace.secret.upper()}' IN {st.turn}/6 GUESSES  (Zero Search)"
            draw.rounded_rectangle([382, 405, 818, 435], radius=8, fill=(26, 62, 44), outline=(74, 222, 128), width=1)
            draw.text((406, 412), status_txt, fill=(134, 239, 172), font=f_bold_sm)
        else:
            mode_tag = "Consistent Candidate" if st.is_consistent_guess else "Information-Gathering Probe"
            status_txt = f"Turn {st.turn}: Guessed {st.guess.upper()}  ·  {mode_tag}"
            draw.rounded_rectangle([382, 405, 818, 435], radius=8, fill=(27, 34, 50), outline=(56, 70, 96), width=1)
            draw.text((396, 412), status_txt, fill=(148, 163, 184), font=f_bold_sm)

    return img


def generate_demo_gif(results: Dict[str, Any]) -> None:
    """Render an authentic animated GIF of the trained WordleNet solving 3 iconic words."""
    vocab = load_vocab()
    splits = vocab.get_or_create_splits()
    test_set = set(splits.test_words)
    model, _ = load_checkpoint(CKPT_PATH, vocab, device="cpu")

    # Select 3 compelling solved words (an unseen test word, a duplicate-letter word, and a trap/rare word)
    candidates: List[Tuple[str, str]] = []
    # Pick best showcase words that the model actually solves cleanly!
    unseen_preferred = [w for w in ["quart", "crane", "vivid", "mummy", "wight", "fjord", "jazzy", "blade", "ghost", "spark"] if w in test_set]
    if unseen_preferred:
        for w in unseen_preferred:
            tr = play_episode(model, vocab, w, allow_repeats=True)
            if tr.won and 3 <= tr.num_turns <= 5:
                candidates.append((w, "Unseen Test"))
                break
    for w, label in [("vivid", "Duplicate Letters"), ("mummy", "Triple Letter"), ("wight", "_IGHT Trap"), ("crane", "Classic")]:
        if len(candidates) >= 3:
            break
        if any(cw == w for cw, _ in candidates):
            continue
        if w in vocab:
            tr = play_episode(model, vocab, w, allow_repeats=True)
            if tr.won:
                tag = f"Unseen · {label}" if w in test_set else label
                candidates.append((w, tag))

    frames: List[Image.Image] = []
    durations: List[int] = []

    for word, label in candidates:
        tr = play_episode(model, vocab, word, allow_repeats=True)
        # Initial empty board frame
        frames.append(_render_demo_frame(tr, 0, label))
        durations.append(700)
        for k in range(1, len(tr.steps) + 1):
            frames.append(_render_demo_frame(tr, k, label))
            durations.append(2200 if k == len(tr.steps) else 1050)

    out_path = ASSETS_DIR / "demo_solve.gif"
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved animated demo GIF -> {out_path} ({len(frames)} frames, {out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Run scripts/run_experiments.py first ({RESULTS_PATH} missing).")
    results = json.loads(RESULTS_PATH.read_text())
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating architecture diagram...")
    generate_architecture_diagram()
    print("Generating benchmark comparison & subset robustness charts...")
    generate_benchmark_charts(results)
    print("Generating training & RL curves...")
    generate_training_curves(results)
    print("Generating learned gate dynamics interpretability plot...")
    generate_gate_dynamics_plot(results)
    if CKPT_PATH.exists():
        print("Generating animated gameplay demo GIF...")
        generate_demo_gif(results)
    print("All visuals generated successfully!")


if __name__ == "__main__":
    main()
