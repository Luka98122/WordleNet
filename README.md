<div align="center">

# 🟩🟨⬛ WordleNet

**An End-to-End Deep Neural Network That Plays Wordle Directly From Game State**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Unseen Test Win Rate](https://img.shields.io/badge/Unseen%20Test%20Win%20Rate-95.24%25-10b981)](#benchmarks--ablations)
[![All-2309 NYT Win Rate](https://img.shields.io/badge/NYT%20Answers%20Win%20Rate-98.74%25%20(3.66%20avg)-2563eb)](#benchmarks--ablations)
[![Latency](https://img.shields.io/badge/CPU%20Inference-0.144%20ms%2Fmove-6366f1)](#benchmarks--ablations)
[![Research Paper](https://img.shields.io/badge/Paper-PDF%20(7%20pages)-0f172a?logo=adobeacrobatreader&logoColor=white)](paper/wordlenet_paper.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b)](LICENSE)

<br />

<img src="assets/demo_solve.gif" alt="WordleNet Live Neural Gameplay Animation" width="840" />

*Real, unedited pure-neural forward passes from `checkpoints/wordlenet_best.pt` — zero search, zero candidate filtering, strictly selecting from all **12,953** valid 5-letter English words.*

[Watch It Play](#-watch-it-play-interactive-viewer) ·
[Architecture](#-architecture) ·
[Benchmarks](#-benchmarks--ablations) ·
[Emergent Behavior](#-emergent-probe-vs-solve-phase-transition) ·
[Research Paper](#-research-paper) ·
[Reproduce](#-reproducing-experiments)

</div>

---

## ✨ Highlights

- **Pure End-to-End Neural Policy:** Takes **only** the observable Wordle board history $S_t = \{(g_1, f_1), \dots, (g_t, f_t)\}$ and outputs a softmax distribution strictly over all **12,953 valid 5-letter English words** in a single **0.144 ms** CPU forward pass (**10.9× faster** than exact 1-step Shannon entropy search).
- **Structurally Guaranteed Valid English Words:** Every output logit maps directly to a valid word in the canonical 5-letter English dictionary (`data/allowed_guesses.txt`) — it can never hallucinate invalid strings.
- **Zero-Leakage Unseen-Word Generalization:** Trained strictly on 1,616 training answers (with both secrets and teacher candidate pools restricted to the training split), achieving **95.24%** win rate on **462 completely unseen held-out test answers**, **96.32%** on unseen duplicate-letter words, **86.00%** on out-of-distribution non-answer dictionary words, and **98.74% (3.662 avg guesses)** across all 2,309 NYT answers — with an emergent **0.00% repeat rate** without action masking.
- **Watch It Play Live:** Ships with both a sleek **FastAPI + HTML5 interactive web viewer** (pick any 5-letter English word or play Mystery Human-Feedback mode, inspect live Top-10 neural softmax probabilities & entropy collapse) and a **Rich animated terminal viewer**.
- **Complete Research Paper:** Includes a 7-page publication-formatted paper ([`paper/wordlenet_paper.pdf`](paper/wordlenet_paper.pdf)) covering architecture design, strict zero-leakage distillation + DAgger + PPO self-play RL, 8-model ablation studies, mechanistic gate interpretability, and failure-mode case studies.

---

## 🎮 Watch It Play (Interactive Viewer)

A pre-trained flagship checkpoint (`checkpoints/wordlenet_best.pt`) is included so you can watch `WordleNet` play immediately after cloning.

### Installation

```bash
git clone https://github.com/Luka98122/WordleNet.git
cd WordleNet
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```
*(Or with `uv`: `uv venv && uv pip install -e .`)*

### 1. Interactive Web Viewer (Recommended)

Launch the live web app where you can **type any valid 5-letter English word** (or pick random unseen test words / curated duplicate & rhyming traps) and watch `WordleNet` deduce it step-by-step with 3D tile flips, speed controls, temperature sampling, live Top-10 neural softmax bars, and an entropy-collapse sparkline — plus a **Mystery Mode** where you keep a secret word in your head and score the network's guesses interactively!

```bash
wordlenet watch --open
```

Then visit **`http://127.0.0.1:8000`**.

### 2. Animated Terminal Viewer

Watch `WordleNet` play directly in your terminal with a side-by-side Rich board and live 12,953-word softmax inspector:

```bash
# Pick any valid 5-letter English word
wordlenet play --word wight

# Or let it play a random completely unseen held-out test word
wordlenet play
```

### 3. Evaluate on Any Split

```bash
wordlenet eval --split test   # 462 completely held-out unseen answers
wordlenet eval --split all    # All 2,309 official NYT answers
```

---

## 🧠 Architecture

<div align="center">
  <img src="assets/architecture.png" alt="WordleNet Dual-Stream Architecture Diagram" width="900" />
</div>

Naive neural Wordle solvers hit two severe bottlenecks:
1. **Zero-Shot Vocabulary Collapse:** A standard `nn.Linear(d, 12953)` head assigns an independent vector to every word. Held-out secret words receive *exclusively negative* softmax gradients during training — yielding **70.0% training top-1 accuracy** yet just **0.22% unseen test win rate**.
2. **Exploration–Constraint Interference:** Optimal Wordle play demands *violating* known letter clues on Turns 1–2 to probe untested letters (e.g., playing `DRUNK` after `SLATE` even when `E` is green), while strictly *enforcing* every positional and duplicate-letter multiplicity bound on Turns 3–6. An ungated compositional head hits conflicting gradients and stalls at **42.86%** pure-argmax unseen win rate.

**WordleNet (2.72M parameters)** resolves both challenges end-to-end:
- **Stream 1 — Turn-History Transformer:** 3-layer, 4-head Pre-Norm Transformer over `[CLS]` + up to 30 tile tokens `(char, feedback, turn, position)`.
- **Stream 2 — Observable Constraint Residual MLP:** 3 Pre-Norm Residual blocks over a 657-dim exact observable state vector (per-slot green/yellow/forbidden masks, exact lower/upper duplicate-letter multiplicity bounds, tried-letter mask, and turn indicator — derived purely from $S_t$ with zero vocabulary lookup).
- **Gated Cross-Representation Fusion:** Dynamically blends $h_{\text{seq}}$ and $h_{\text{con}}$ into $h_t \in \mathbb{R}^{256}$.
- **State-Gated Compositional Vocabulary Head:** Scores all 12,953 valid 5-letter words via static spelling matrices ($W_{\text{pos}}$, $W_{\text{cnt}}$) and a heavily regularized character + bigram phonotactic encoder $\phi_\theta(w)$, modulated by **seven learned Probe-vs-Solve mode gates** $\alpha_\theta(h_t)$.

---

## 📊 Benchmarks & Ablations

All neural models are evaluated in **pure unconstrained argmax mode** over all 12,953 logits (zero search, zero candidate filtering, zero repeat masking), trained strictly on `splits.train` (1,616 answers) with zero test leakage.

| Model / Variant | Params | Unseen Test Win% *(N=462)* | Unseen Test Avg | All-2309 NYT Win% | All-2309 Avg | Unseen Dup. Win% | OOD Broad Dict *(N=200)* | Repeat% | Latency / Move |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EntropyOracle` *(1-step search ref.)* | — | 100.00% | 3.452 | 100.00% | 3.464 | 100.00% | — | 0.00% | 1.564 ms |
| `PureRL_Scratch` *(PPO only, no teacher)* | 2.72M | 93.51% | 5.032 | 93.59% | 4.988 | 92.02% | 89.50% | 0.00% | 0.163 ms |
| `WordleNet_LinearHead` *(ablation)* | 5.76M | 0.22% | 6.989 | 13.04% | 6.503 | 0.00% | 0.00% | 41.84% | 0.151 ms |
| `WordleNet_UngatedComp` *(ablation)* | 2.67M | 42.86% | 5.881 | 81.03% | 4.200 | 44.79% | 19.00% | 17.29% | 0.163 ms |
| `HistoryTransformer` *(gated)* | 3.48M | 95.02% | 4.459 | 98.22% | 3.782 | **96.93%** | 83.00% | 0.10% | 0.313 ms |
| `ConstraintResMLP` *(gated)* | 1.54M | **95.45%** | **4.448** | 98.61% | 3.704 | 96.32% | 84.00% | 0.00% | **0.027 ms** |
| **`WordleNet_Full` (Flagship)** | **2.72M** | **95.24%** | **4.498** | **98.74%** | **3.662** | **96.32%** | **86.00%** | **0.00%** | **0.144 ms** |

<div align="center">
  <img src="assets/benchmark_comparison.png" alt="Benchmark Comparison and Guess Distribution" width="900" />
  <br />
  <img src="assets/training_curves.png" alt="Stage-1 Distillation and Stage-2 PPO Training Curves" width="900" />
</div>

---

## 🔬 Emergent Probe-vs-Solve Phase Transition

Inspecting the seven learned mode gates $\alpha_\theta(h_t)$ across all 462 unseen test games reveals an **autonomous two-phase transition** learned purely through gradient descent:

<div align="center">
  <img src="assets/gate_dynamics.png" alt="Learned Probe-vs-Solve Mode Gate Dynamics Across Turns" width="780" />
</div>

- **Turns 1–2 (Active Probing):** Untested-letter exploration peaks ($\alpha_{\text{unt1}} = +2.51$) while green-slot weighting is **negative** ($\alpha_{\text{green}} = -4.93$) — causing `WordleNet` to deliberately ignore greens to probe 5 fresh letters (e.g., `CRANE`: `SLATE → DRUNK [probe] → CRANE`; `WIGHT`: `SLATE → TORIC [probe] → UNMEW [probe] → WIGHT`).
- **Turns 3–6 (Exact Constraint Exploitation):** Between Turns 2 and 3, $\alpha_{\text{green}}$ flips from $-4.93 \to +2.57$ (peaking at $+6.00$), while violation penalties plunge ($\alpha_{\text{vmin}} \to -18.59$, $\alpha_{\text{forb}} \to -13.35$, $\alpha_{\text{vmax}} \to -11.55$), locking directly onto consistent candidates and suppressing previously played guesses with **0.00% repeat rate**.

---

## 📄 Research Paper

A full 7-page academic paper detailing the mathematical formulation, zero-leakage protocol, dual-stream architecture, training methodology, ablations, RL phase transition, and case-study failure analysis is included in [`paper/`](paper/):

- 📕 **Compiled PDF:** [`paper/wordlenet_paper.pdf`](paper/wordlenet_paper.pdf)
- 📝 **Typst Source:** [`paper/wordlenet_paper.typ`](paper/wordlenet_paper.typ) + [`paper/references.bib`](paper/references.bib)
- 📝 **LaTeX Source:** [`paper/wordlenet_paper.tex`](paper/wordlenet_paper.tex)

---

## 🗂️ Repository Structure

```text
WordleNet/
├── assets/                   # Animated gameplay GIF, architecture diagram, benchmark & gate plots
├── checkpoints/
│   └── wordlenet_best.pt     # Pre-trained flagship checkpoint (ready to play out of the box)
├── data/
│   ├── answers.txt           # 2,309 canonical official Wordle answer words
│   ├── allowed_guesses.txt   # 12,953 valid 5-letter English words
│   └── splits.json           # Deterministic zero-leakage train / val / test split
├── paper/
│   ├── wordlenet_paper.pdf   # Compiled 7-page research paper
│   ├── wordlenet_paper.typ   # Typst source
│   ├── wordlenet_paper.tex   # LaTeX source
│   ├── references.bib        # Bibliography
│   └── figures/              # Vector PDF figures embedded in the paper
├── results/
│   └── experiments.json      # Complete logged metrics, curves, gate dynamics & sample traces
├── scripts/
│   ├── run_experiments.py    # Reproducible 8-model training, DAgger, PPO & evaluation suite
│   ├── generate_visuals.py   # Regenerates all charts, diagrams & animated demo GIF
│   └── build_paper.py        # Recompiles paper/wordlenet_paper.pdf via Typst
├── src/wordlenet/
│   ├── data/vocab.py         # Canonical vocabulary & deterministic splits
│   ├── engine/               # Exact duplicate-letter feedback, pattern matrix, EntropyOracle
│   ├── models/               # Encoders, State-Gated Compositional Head, Transformer, ResMLP, WordleNet
│   ├── training/             # Zero-leakage trajectory dataset, distillation, DAgger, PPO RL, evaluator
│   ├── viewer/               # FastAPI interactive web app + Rich animated terminal viewer
│   └── cli.py                # `wordlenet` CLI (`watch`, `play`, `eval`)
└── tests/                    # Exhaustive pytest unit & integration tests
```

---

## 🔁 Reproducing Experiments & Running Tests

Install dev dependencies (`pytest`, `ruff`, `matplotlib`, `pillow`, `typst`):

```bash
pip install -e ".[dev]"

# Run unit & integration test suite + linter
pytest -v
ruff check src tests scripts

# Reproduce all 8 models, ablations, PPO RL, and checkpoints/wordlenet_best.pt
python scripts/run_experiments.py

# Regenerate all figures & animated demo GIF from results/experiments.json
python scripts/generate_visuals.py

# Recompile the research paper PDF
python scripts/build_paper.py
```

---

## 📜 License

Released under the [MIT License](LICENSE).
