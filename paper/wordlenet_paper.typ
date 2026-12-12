// WordleNet Research Paper — Typst Publication Source
#set document(
  title: "WordleNet: End-to-End Neural Wordle Solving via State-Gated Compositional Action Representations",
  author: "Luka Markovic",
)

#set page(
  paper: "us-letter",
  margin: (top: 0.78in, bottom: 0.80in, left: 0.72in, right: 0.72in),
  columns: 2,
  numbering: "1",
  footer: context [
    #set text(size: 8pt, fill: luma(110))
    #h(1fr)
    WordleNet: End-to-End Neural Wordle Solving
    #h(1fr)
    #counter(page).display("1")
  ],
)

#set text(
  font: ("New Computer Modern", "Georgia", "Times New Roman"),
  size: 9.2pt,
  fill: rgb("#111827"),
  hyphenate: true,
)

#set par(
  justify: true,
  leading: 0.56em,
  spacing: 0.65em,
)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.75em, weak: true)
  set text(size: 11pt, weight: "bold", fill: rgb("#0f172a"))
  block(below: 0.45em, it)
}
#show heading.where(level: 2): it => {
  v(0.55em, weak: true)
  set text(size: 9.8pt, weight: "bold", fill: rgb("#1e293b"))
  block(below: 0.35em, it)
}

#show figure.caption: it => {
  set text(size: 8.2pt, fill: rgb("#334155"))
  it
}

#show table: set text(size: 7.7pt)

// Full-width title & abstract banner
#place(
  top + center,
  float: true,
  scope: "parent",
  clearance: 1.4em,
)[
  #align(center)[
    #text(size: 16.5pt, weight: "bold", fill: rgb("#0f172a"))[
      WordleNet: End-to-End Neural Wordle Solving via \
      State-Gated Compositional Action Representations
    ]
    #v(0.55em)
    #text(size: 10.2pt, weight: "semibold", fill: rgb("#1e293b"))[
      Luka Marković
    ] \
    #text(size: 8.8pt, fill: rgb("#475569"))[
      Belgrade, Serbia #h(0.8em) #sym.dot.c #h(0.8em) `github.com/Luka98122/WordleNet` #h(0.8em) #sym.dot.c #h(0.8em) December 2026
    ]
  ]

  #v(0.7em)
  #block(
    width: 100%,
    fill: rgb("#f8fafc"),
    stroke: (top: 1.2pt + rgb("#0f172a"), bottom: 0.8pt + rgb("#cbd5e1")),
    inset: (x: 1.1em, y: 0.85em),
  )[
    #align(center)[#text(size: 9.2pt, weight: "bold", tracking: 0.06em)[ABSTRACT]]
    #v(0.25em)
    #set text(size: 8.7pt)
    #set par(leading: 0.54em)
    Solving Wordle with an end-to-end neural network---mapping only the observable game state directly to a valid 5-letter English word without tree search or symbolic candidate filtering---poses a deceptively sharp test of structured neural decision-making. Across the canonical 12,953-word English vocabulary, naive categorical policies fail catastrophically on unseen secret words due to sparse action supervision, while unconstrained compositional networks suffer from *exploration--constraint interference*: early turns require deliberately violating known letter clues to probe high-entropy untested letters, whereas late turns demand exact enforcement of positional and duplicate-letter multiplicity bounds. We introduce *WordleNet*, a 2.72M-parameter dual-stream architecture combining a Pre-Norm Turn-History Transformer with an Observable Constraint Residual MLP via gated cross-representation fusion, coupled to a *State-Gated Compositional Vocabulary Head*. Rather than hard-filtering candidates, the head predicts seven learned neural mode gates $alpha_theta (h_t)$ that smoothly modulate spelling-level positional, multiplicity, and exploration queries over all 12,953 valid words. Under a strict zero-leakage split (1,616 train / 231 val / 462 held-out test secrets), WordleNet trained via soft information-theoretic distillation and DAgger achieves a *95.24%* win rate on completely unseen test words (compared to *0.22%* for an unstructured linear head and *42.86%* for an ungated compositional head), *98.74%* win rate (*3.662* average guesses) across all 2,309 official NYT answers, *96.32%* on unseen duplicate-letter words, and *86.00%* on out-of-distribution non-answer dictionary words---with a *0.00%* repeat rate and *0.144 ms/move* CPU inference (*10.9#sym.times* faster than exact 1-step entropy search). Mechanistic analysis reveals an emergent phase transition in the learned mode gates between Turn 2 (active probing) and Turn 3 (exact constraint exploitation), and further shows that our compositional head enables even pure PPO reinforcement learning from scratch to break the 12,953-action exploration barrier and reach *93.51%* unseen win rate.
  ]
]

= Introduction

Wordle is a finite-horizon partially observable deduction game in which a player attempts to identify a hidden 5-letter English word $w^*$ within six guesses. After each guess $g_t in cal(V)$, the environment returns a 5-tile color pattern indicating exact positional matches (green), misplaced letters (yellow), and absent or excess letters (gray). Although exact combinatorial and dynamic-programming solvers @bertsimas2022exact and information-theoretic heuristics @sanderson2022wordle achieve near-optimal expected lengths of 3.42--3.46 guesses by explicitly enumerating remaining candidate words and computing exact pattern histograms over all $|cal(V)| = 12,953$ allowed guesses, learning a *purely neural* policy $pi_theta (w bar.v S_t)$ that plays directly from raw game states presents substantially deeper machine learning challenges.

First, Wordle has an exceptionally large discrete action space ($|cal(V)| = 12,953$ valid 5-letter English words) paired with a short, sparse-reward horizon ($T <= 6$). Every neural prediction must strictly be a valid English word, yet an unstructured classification head `Linear(d, 12953)` assigns independent weight vectors to every word. Any secret word held out from training receives exclusively negative softmax gradients during supervised learning, making zero-shot generalization to unseen secret words nearly impossible.

Second, optimal Wordle play exhibits a sharp *exploration--constraint interference dilemma*. When an agent has discovered partial clues---for example, `A` yellow and `E` green after opening with `SLATE`---an optimal Turn-2 move often *ignores* those clues entirely (e.g., guessing `DRUNK` or `TORIC`) to test five untested high-frequency consonants and shatter rhyming trap families such as `_IGHT` or `_ARER`. Yet by Turns 3--6, violating even a single forbidden position or duplicate-letter multiplicity bound wastes a precious turn. A standard feed-forward head struggles to learn both non-local constraint violation (probing) and razor-sharp constraint enforcement (solving) within a single fixed mapping.

Third, Wordle's duplicate-letter feedback rules impose subtle exact multiplicity inequalities (both lower and upper bounds on each letter's count), which are non-local across positions and turns. Finally, both imitation learning and reinforcement learning face severe covariate shift and training-vocabulary over-specialization when evaluated strictly on unseen words.

In this paper, we present *WordleNet*, an end-to-end neural network solver and interactive visualization platform designed to address all four challenges cleanly:
- *Dual-Stream Observable State Encoder:* Combines a Pre-Norm Turn-History Transformer @vaswani2017attention with a Pre-Norm Observable Constraint Residual MLP via gated cross-representation fusion, consuming strictly observable history $S_t$ with zero candidate enumeration.
- *State-Gated Compositional Vocabulary Head:* Scores all 12,953 valid 5-letter English words via factorized positional spelling, letter-multiplicity, and character-bigram phonotactic representations modulated by seven learned *Probe-vs-Solve* mode gates $alpha_theta (h_t)$.
- *Zero-Leakage Two-Stage Training & Systematic Ablations:* Evaluates eight models across distillation @hinton2015distilling, DAgger @ross2011dagger, KL-anchored PPO @schulman2017ppo, and pure RL from scratch under strict secret-word and teacher-pool separation.
- *Mechanistic & Open-Vocabulary Analysis:* Directly inspects the learned gate trajectory across Turns 1--6, proves emergent 0.00% repeat behavior without action masking, and analyzes lexical-frequency generalization on unseen and out-of-distribution dictionary words.

= Problem Formulation & Zero-Leakage Protocol

== Exact Wordle POMDP Specification

Let $cal(V)$ denote the canonical vocabulary of $|cal(V)| = 12,953$ valid 5-letter English words, and let $cal(A) subset cal(V)$ denote the canonical subset of $|cal(A)| = 2,309$ official Wordle solution words @sanderson2022wordle. At the start of an episode, a hidden target word $w^* in cal(V)$ is fixed. At turn $t in {1, dots, 6}$, the agent observes the history $S_(t-1) = {(g_1, f_1), dots, (g_(t-1), f_(t-1))}$ (with $S_0 = emptyset$) and selects a valid word $g_t in cal(V)$.

The deterministic feedback operator $Phi(g, w^*) = (f^((0)), dots, f^((4))) in {0, 1, 2}^5$ follows official NYT Wordle two-pass duplicate-letter semantics:
1. *Exact Pass:* For each slot $i in {0, dots, 4}$, if $g_i = w^*_i$, set $f^((i)) = 2$ (Green); otherwise increment the residual multiset count $r(w^*_i)$.
2. *Misplaced Pass:* Scanning remaining slots $i$ left-to-right where $f^((i)) != 2$, if $r(g_i) > 0$, set $f^((i)) = 1$ (Yellow) and decrement $r(g_i)$; else set $f^((i)) = 0$ (Gray).

For instance, guessing `GEESE` against `CREPE` yields `(0, 0, 2, 0, 2)` because the two green `E`'s at positions 2 and 4 consume both `E`'s in `CREPE`, forcing position 1 (`E`) to Gray and proving that `CREPE` contains *exact* multiplicity $n_E (w^*) = 2$. Each 5-tile vector is bijectively encoded as a base-3 pattern $p = sum_(i=0)^4 3^i f^((i)) in {0, dots, 242}$, with $p = 242$ denoting victory.

== Strict Zero-Leakage Data Split

A subtle methodological pitfall in neural Wordle benchmarks is *candidate-pool leakage*: even if held-out secret words are excluded from training episodes, querying an information-theoretic teacher over the full 2,309-word answer list leaks the identity of test answers into the teacher's entropy scores. To enforce strict zero leakage, we partition $cal(A)$ deterministically (seed 42) into $cal(A)_"train"$ (1,616 words, 70%), $cal(A)_"val"$ (231 words, 10%), and $cal(A)_"test"$ (462 words, 20%). Both secret targets *and* the teacher oracle's internal candidate pool during dataset generation are restricted exclusively to $cal(A)_"train"$.

We additionally construct three stress-test benchmarks: (i) *Duplicate Test* (163 unseen test words containing repeated letters), (ii) *Rhyming Trap Test* (unseen words in high-collision suffix families `_IGHT`, `_ATCH`, `_OUND`, `_OWER`, `_OULD`, `_AKER`, `_ARER`, `_ATER`, `_OVER`, `_ASTE`), and (iii) *OOD Broad Dictionary* (200 random valid 5-letter English words sampled from $cal(V) without cal(A)$, such as plurals and uncommon words never appearing in official NYT answers).

= WordleNet Architecture

#figure(
  image("figures/architecture.pdf", width: 100%),
  caption: [Overview of the *WordleNet* dual-stream architecture. Observable game history $S_t$ is encoded in parallel by a Pre-Norm Turn-History Transformer and a Pre-Norm Constraint Residual MLP, fused via gated cross-representation blending, and projected over all 12,953 valid 5-letter English words by a State-Gated Compositional Vocabulary Head with zero search or candidate masking.],
  scope: "parent",
  placement: top,
) <fig:arch>

As illustrated in @fig:arch, WordleNet maps any observable game state $S_t$ to a categorical policy $pi_theta (w bar.v S_t)$ strictly supported on $cal(V)$ and a scalar state-value estimate $V_theta (S_t)$.

== Dual-Stream Observable State Encoding

From $S_t = {(g_k, f_k)}_(k=1)^t$ alone, we construct two complementary tensor views in $O(t)$ time with zero vocabulary lookup:

*Stream 1: Turn-History Transformer.* Each observed tile $(k, p)$ forms a token embedding summing learned character ($26 + "PAD"$), feedback ($3 + "PAD"$), turn ($6 + "PAD"$), and slot-position ($5$) embeddings of dimension $d_s = 192$. Prepended with a learned `[CLS]` token, the 31-token sequence passes through 3 Pre-Norm Transformer encoder layers (4 heads, GELU feed-forward width 768, dropout 0.15) with key padding masks over unplayed turns, yielding $h_"seq" in bb(R)^192$.

*Stream 2: Observable Constraint Residual Encoder.* A pure deterministic transform of $S_t$ extracts exact per-slot indicators $G_"pos", Y_"pos", F_"pos" in {0,1}^(5 times 26)$, exact per-letter multiplicity lower and upper bounds $c_min in {0,1,2,3+}^26$ and $c_max in {0,1,2,3,4+}^26$ (one-hot encoded across 104 and 130 channels), binary tried-letter indicators $tau in {0,1}^26$, and a 7-dim turn one-hot vector, totaling 657 features. Notice that whenever letter $ell$ receives a Gray tile alongside $m$ Green/Yellow tiles in the same turn, $c_max (ell) <= m$ is derived exactly from Wordle's two-pass rule. This 657-dim vector is encoded via 3 Pre-Norm Residual MLP blocks into $h_"con" in bb(R)^192$.

*Gated Cross-Representation Fusion.* The two streams are fused dynamically:
$ g = sigma(W_g [h_"seq" ; h_"con"]), quad h_"blend" = g dot.o h_"seq" + (1 - g) dot.o h_"con", $
$ h_t = "LayerNorm"("ResBlock"(W_f [h_"seq" ; h_"con" ; h_"blend"])) in bb(R)^256. $

== State-Gated Compositional Vocabulary Head

To guarantee valid 5-letter English outputs while enabling zero-shot generalization to unseen words, every word $w = (c_0, dots, c_4) in cal(V)$ is represented strictly by its spelling via three static vocabulary descriptors: positional one-hot matrix $W_"pos" in {0,1}^(|cal(V)| times 130)$, letter-multiplicity one-hot matrix $W_"cnt" in {0,1}^(|cal(V)| times 104)$ (buckets $k in {0,1,2,3+}$ per letter), and character + bigram index tensors $(c_0..c_4, b_0..b_3)$.

A heavily regularized neural phonotactic encoder maps each word's 5 character embeddings ($d_c = 16$) and 4 bigram embeddings ($d_b = 8$) through a dropout-regularized MLP (`Dropout(0.20)` / `Dropout(0.25)`) into $phi_theta (w) in bb(R)^64$ and a scalar English phonotactic plausibility score $s_"plaus" (w) in bb(R)$. Crucially, restricting $phi_theta (w)$ to low-capacity character and bigram features prevents memorizing training word IDs while distinguishing natural English phonotactics (`CRANE`, `QUART`, `WIGHT`) from rare Scrabble strings (`QAJAQ`, `XYLYL`).

To resolve exploration--constraint interference, the head predicts *seven learned Probe-vs-Solve mode gates* $alpha_theta (h_t) = (alpha_"green", alpha_"yforb", alpha_"forb", alpha_"vmin", alpha_"vmax", alpha_"unt1", alpha_"unt2") in bb(R)^7$ and per-letter exploration modulation $m_theta (h_t) in bb(R)^26$. Given the observable constraint slices $(G_"pos", Y_"pos", F_"pos", V_min, V_max, U_1, U_2)$ directly from $x_"con"$---where $V_min [ell, k] = bb(I)[k < c_min (ell)]$, $V_max [ell, k] = bb(I)[k > c_max (ell)]$, $U_1 [ell, k] = bb(I)[tau_ell = 0 and k = 1]$, and $U_2 [ell, k] = bb(I)[tau_ell = 0 and k >= 2]$---the head forms state-modulated bilinear queries:
$ Q_"pos" (h_t) = Delta Q_"pos" (h_t) + alpha_"green" G_"pos" + alpha_"yforb" Y_"pos" + alpha_"forb" F_"pos", $
$ Q_"cnt" (h_t) = Delta Q_"cnt" (h_t) + alpha_"vmin" V_min + alpha_"vmax" V_max + alpha_"unt1" tilde(U)_1 + alpha_"unt2" U_2, $
where $tilde(U)_1 [ell, 1] = U_1 [ell, 1] dot (1 + 0.25 tanh(m_theta (h_t)_ell))$. The unnormalized logit for every valid word $w in cal(V)$ is computed in a single batched matrix multiplication:
$ z_theta (w bar.v S_t) &= Q_"pos" (h_t)^top W_"pos" [w] + Q_"cnt" (h_t)^top W_"cnt" [w] \
  &quad + (Q_"dense" (h_t)^top phi_theta (w)) / sqrt(64) + gamma_theta (h_t) s_"plaus" (w). $

*Structural Validity & Emergent Zero-Repeat Property.* Because $pi_theta (dot bar.v S_t) = "softmax"(z_theta (dot bar.v S_t))$ is normalized over $cal(V)$, WordleNet *cannot* emit an invalid string. Moreover, in Wordle any non-winning guess $g_k$ produces at least one Gray or Yellow tile, immediately violating either $F_"pos"$ or $V_max$ on all subsequent turns. Consequently, once the network learns negative exploitation gates $(alpha_"forb", alpha_"vmax" << 0)$, previously played words are automatically suppressed without explicit action masking. During inference, $phi_theta (w)$ and $s_"plaus" (w)$ are cached once for all 12,953 words, yielding sub-millisecond forward passes.

= Two-Stage Training Methodology

== Stage 1: Zero-Leakage Soft Distillation & DAgger

Exact 1-step Shannon entropy @shannon1948mathematical @sanderson2022wordle assigns each candidate guess $w in cal(V)$ utility
$ U(w bar.v C_t) = H(Phi(w, W) bar.v C_t) + lambda dot (bb(I)[w in C_t]) / (|C_t|), quad lambda = 0.5, $
switching to exact candidate selection when $|C_t| <= 2$. Restricting both secrets and $C_t$ strictly to $cal(A)_"train"$ (1,616 words), we construct a 10,000-episode (34,168-state) dataset spanning three trajectory regimes to mitigate covariate shift: 60% near-optimal rollouts (sampling from top-32 openers and soft teacher policies), 25% random-opening recovery rollouts (starting from arbitrary words in $cal(V)$), and 15% noisy mid-game rollouts.

Rather than one-hot behavioral cloning, we distill the Boltzmann top-12 teacher distribution $q_t (w) prop exp(U(w bar.v C_t) / T)$ ($T = 0.08$) across the *full* 12,953-way log-softmax:
$ cal(L)_"distill" = - sum_(k=1)^12 q_t (w_k) log pi_theta (w_k bar.v S_t) + 0.15 dot "Huber"(V_theta (S_t), y_t), $
where $y_t = 1.5 - 0.35 (T_"win" - t)$ calibrates the value head. Training uses AdamW (`lr=2e-3`, `wd=2e-2`, cosine annealing, 14 epochs), followed by 2 rounds of on-policy DAgger @ross2011dagger rolling out the student exclusively on $cal(A)_"train"$ and querying the zero-leakage teacher on visited states ($+3,839$ and $+3,796$ states; 41,803 total, 3 epochs per round).

== Stage 2: KL-Anchored PPO Self-Play Fine-Tuning

Inspired by the SL-to-RL paradigm @silver2016alphago @schulman2017ppo, Stage 2 fine-tunes WordleNet via Proximal Policy Optimization over 25 iterations (256 parallel self-play episodes/iter strictly on $cal(A)_"train"$). Transitions receive turn cost $-0.15$, duplicate-guess penalty $-0.75$, mild discovery shaping ($+0.08$ per newly discovered green slot, $+0.04$ per newly discovered letter), terminal win bonus $+2.5 + 0.35(6 - t)$, and loss penalty $-2.5$. Advantages are computed via GAE ($gamma = 0.99, lambda_"GAE" = 0.95$) with a KL anchor $beta_"KL" = 0.05$ to the Stage-1 reference policy. To study exploration from scratch, we also train an identical `PureRL_Scratch` model with $beta_"KL" = 0$ from random weights.

= Experimental Results & Ablations

All experiments run deterministically on a single Apple M5 workstation (PyTorch CPU AMX). Unless explicitly noted, *every neural model is evaluated in pure unconstrained argmax mode* over all 12,953 logits---with zero candidate filtering and zero repeat masking.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    inset: 4.5pt,
    align: (left, right, right, right, right, right, right, right),
    stroke: (x: none, y: 0.5pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else if row == 8 { rgb("#ecfdf5") } else { white },
    [*Model / Variant*], [*Params*], [*Unseen Win%*], [*Unseen Avg*], [*All-2309 Win%*], [*All-2309 Avg*], [*Repeat%*], [*Latency*],
    [`EntropyOracle` (Search Ref.)], [---], [100.00%], [3.452], [100.00%], [3.464], [0.00%], [1.564 ms],
    [`PureRL_Scratch` (PPO only)], [2.72M], [93.51%], [5.032], [93.59%], [4.988], [0.00%], [0.163 ms],
    [`WordleNet_LinearHead`], [5.76M], [0.22%], [6.989], [13.04%], [6.503], [41.84%], [0.151 ms],
    [`WordleNet_UngatedComp`], [2.67M], [42.86%], [5.881], [81.03%], [4.200], [17.29%], [0.163 ms],
    [`HistoryTransformer` (Gated)], [3.48M], [95.02%], [4.459], [98.22%], [3.782], [0.10%], [0.313 ms],
    [`ConstraintResMLP` (Gated)], [1.54M], [*95.45%*], [*4.448*], [98.61%], [3.704], [0.00%], [*0.027 ms*],
    [`WordleNet_Distill` (Stage 1)], [2.72M], [95.24%], [4.498], [*98.74%*], [*3.662*], [0.00%], [0.172 ms],
    [*`WordleNet_Full` (Flagship)*], [*2.72M*], [*95.24%*], [*4.498*], [*98.74%*], [*3.662*], [*0.00%*], [*0.144 ms*],
  ),
  caption: [Main benchmark comparison under pure unconstrained argmax over all 12,953 valid 5-letter English words. Unseen Test ($N=462$) contains held-out NYT answers never seen by teacher or student; All-2309 evaluates the complete official NYT answer list. Average guesses count losses as 7.],
  scope: "parent",
  placement: top,
) <tab:main>

== Main Benchmark & Architectural Ablations

@tab:main and @fig:bench reveal four dramatic empirical gaps that directly validate our architectural design:

1. *Collapse of Unstructured Linear Heads:* Despite reaching *70.0%* top-1 training accuracy (`loss = 1.998`), `WordleNet_LinearHead` (5.76M parameters---more than double `WordleNet_Full`) scores just *0.22%* win rate (1/462) on held-out unseen test words and repeats guesses on *41.84%* of moves. Every held-out answer's output row receives solely negative softmax gradients during training, confirming the *Zero-Shot Vocabulary Generalization Bottleneck*.
2. *Exploration--Constraint Interference in Ungated Heads:* Switching to `WordleNet_UngatedComp` immediately breaks the zero-shot barrier (*42.86%* pure argmax, *71.00%* with repeat masking; *81.03%* on all 2,309 answers), proving the value of spelling-based factorized scoring. However, without learned mode gates, conflicting gradients between Turn-1/2 probing and Turn-3--6 solving cap consistency at *41.58%* and leave a *17.29%* repeat rate.
3. *State-Gated Compositional Breakthrough:* Enabling the seven learned Probe-vs-Solve mode gates lifts unseen test performance by *+52.4 percentage points* to *95.24%* (*97.4%* on validation) and drives all-2,309 performance to *98.74%* win rate and *3.662* average guesses (*3.620* on solved games---comfortably outperforming typical human averages of 4.0--4.2), while cutting the repeat rate to *0.00%* with zero masking and running *10.9#sym.times* faster than exact entropy search (0.144 ms vs 1.564 ms/move).
4. *Dual-Stream vs. Single-Stream Trade-offs:* `ConstraintResMLP` (1.54M params, 0.027 ms/move) achieves remarkable speed and edges out unseen test avg guesses slightly (*4.448* vs *4.498*), whereas the dual-stream `WordleNet` achieves the strongest overall NYT answer performance (*98.74%* win, *3.662* avg) and strongest OOD broad-dictionary generalization (*86.00%* vs *84.00%* / *83.00%*). Notably, `HistoryTransformer` shines on unseen rhyming traps (*81.82%* vs *63.64%*), suggesting self-attention over exact previous guess words preserves trap-specific disambiguation history.

#figure(
  image("figures/benchmark_comparison.pdf", width: 100%),
  caption: [(A) Pure-argmax win rates on the 462 completely held-out unseen test words across all eight models. (B) Guess count distributions comparing `WordleNet_Full`, `EntropyOracle`, and `WordleNet_UngatedComp`.],
  scope: "parent",
  placement: top,
) <fig:bench>

#figure(
  image("figures/training_curves.pdf", width: 100%),
  caption: [(A) Stage-1 validation win rate across epochs; gated compositional models surpass 93% within 2 epochs, whereas linear and ungated heads plateau far lower. (B) Stage-2 KL-anchored PPO vs. `PureRL_Scratch`, highlighting the dramatic RL phase transition at iterations 10--25.],
  scope: "parent",
  placement: top,
) <fig:curves>

== Robustness on Hard Subsets & OOD Vocabulary

@tab:subsets and @fig:robust examine how well each neural policy handles challenging linguistic edge cases without ever seeing those test words during training.

#figure(
  {
    set text(size: 7.2pt)
    table(
      columns: (1.55fr, auto, auto, auto, auto),
      inset: (x: 3.5pt, y: 4pt),
      align: (left, right, right, right, right),
      stroke: (x: none, y: 0.5pt + rgb("#cbd5e1")),
      fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else if row == 6 { rgb("#ecfdf5") } else { white },
      [*Model*], [*Dup. (163)*], [*Traps*], [*OOD (200)*], [*Consist.%*],
      [PureRL (Scratch)], [92.02%], [100.00%], [89.50%], [52.31%],
      [Linear Head], [0.00%], [0.00%], [0.00%], [9.88%],
      [Ungated Comp.], [44.79%], [36.36%], [19.00%], [41.58%],
      [HistoryTransf.], [*96.93%*], [*81.82%*], [83.00%], [78.03%],
      [ConstraintMLP], [96.32%], [63.64%], [84.00%], [76.65%],
      [*WordleNet (Full)*], [*96.32%*], [63.64%], [*86.00%*], [*76.78%*],
    )
  },
  caption: [Win rates on hard unseen subsets (duplicate-letter words, rhyming suffix traps, and 200 out-of-distribution non-answer dictionary words) plus post-turn-1 constraint consistency.],
  placement: top,
) <tab:subsets>

Remarkably, on the 163 unseen *duplicate-letter* test words, `WordleNet_Full` achieves *96.32%* win rate---slightly *higher* than its overall unseen test average (*95.24%*)---confirming that the multiplicity channels $(V_min, V_max)$ accurately capture exact repeated-letter constraints. On *OOD broad-dictionary* non-answer words ($cal(V) without cal(A)$, never appearing as official NYT answers), `WordleNet_Full` still wins *86.00%* of games (and `PureRL_Scratch` reaches *89.50%* because it never acquired a strong NYT-answer phonotactic bias!).

#figure(
  image("figures/subset_robustness.pdf", width: 100%),
  caption: [(A) Average guesses (losses counted as 7) on held-out unseen test words. (B) Win-rate robustness of gated models across unseen test, all NYT answers, duplicate-letter words, rhyming traps, and OOD broad-dictionary words.],
  scope: "parent",
  placement: top,
) <fig:robust>

= Mechanistic Analysis & Challenging Aspects

== Emergent Probe-vs-Solve Phase Transition

A core question is whether WordleNet truly learns *when* to explore versus exploit, rather than acting as a static constraint filter. To test this directly, we logged the mean values of the learned mode gates $alpha_theta (h_t)$ at every turn across all 462 unseen test games (@fig:gates).

#figure(
  image("figures/gate_dynamics.pdf", width: 100%),
  caption: [Mean learned Probe-vs-Solve gate weights $alpha_theta (h_t)$ across Turns 1--6 on the 462 held-out unseen test words. WordleNet autonomously shifts from pure letter exploration on Turns 1--2 to intense constraint exploitation on Turns 3--6.],
  scope: "parent",
  placement: top,
) <fig:gates>

The trajectory exhibits a strikingly crisp *two-phase transition* learned entirely via end-to-end gradient descent:
- *Exploration / Probing Phase (Turns 1--2):* The untested-letter exploration gate peaks at $alpha_"unt1" = +2.15$ (Turn 1) and $+2.51$ (Turn 2), while duplicate-untested letters are strongly penalized ($alpha_"unt2" = -2.56$) to maximize distinct letter coverage. Crucially, the green-match weight is *negative* ($alpha_"green" = -4.93$ on Turn 2), causing WordleNet to deliberately avoid reusing already-known green letters in order to harvest maximum Shannon information from five fresh characters!
- *Constraint Exploitation Phase (Turns 3--6):* Between Turn 2 and Turn 3, $alpha_"green"$ flips sign from $-4.93$ to $+2.57$ (peaking at $+6.00$ on Turn 5), while constraint-violation penalties plunge sharply: $alpha_"vmin"$ drops from $-1.08$ to $-18.59$, $alpha_"forb"$ from $-3.15$ to $-13.35$, and $alpha_"vmax"$ from $-4.97$ to $-11.55$, as $alpha_"unt1"$ turns slightly negative ($-0.59$). This explains both the *76.78%* post-turn-1 consistency rate (23.2% of post-turn-1 moves are deliberate non-consistent information probes!) and the emergent *0.00%* repeat rate.

== Breaking the 12,953-Action Barrier in Pure RL

In standard reinforcement learning over 12,953 discrete actions, uniform exploration wins $< 0.05\%$ of 6-turn episodes. Indeed, during PPO iterations 1--10 (@fig:curves B), `PureRL_Scratch` hovers near 0.0%--1.7% validation win rate. However, because our State-Gated Compositional Head exposes a smooth, low-dimensional gradient pathway from dense letter-discovery rewards ($+0.08$ green, $+0.04$ yellow) directly into the seven mode gates $alpha_theta (h_t)$, PPO discovers constraint satisfaction at iteration 15 (*44.6%* win), surges to *81.8%* at iteration 20, and reaches *93.51%* unseen test win rate by iteration 25---*without a single teacher demonstration*. Yet without information-theoretic distillation, `PureRL_Scratch` settles into a slower policy (*5.032* avg guesses vs. *4.448--4.498* for distilled models and *3.452* for the oracle), illustrating the distinct roles of constraint discovery versus multi-step information gathering.

== Case Studies & The Lexical-Frequency Gap

@tab:traces presents verbatim pure-neural gameplay traces from `WordleNet_Full` across classic, duplicate-letter, trap, and unseen words.

#figure(
  table(
    columns: (auto, auto, auto, 1fr),
    inset: 4.5pt,
    align: (left, center, center, left),
    stroke: (x: none, y: 0.5pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else { white },
    [*Secret*], [*Split*], [*Turns*], [*WordleNet Pure-Neural Guess Sequence*],
    [`CRANE`], [Train], [3/6], [`SLATE` #sym.arrow.r `DRUNK` _(probe)_ #sym.arrow.r `CRANE`],
    [`FJORD`], [Train], [3/6], [`SLATE` #sym.arrow.r `POIND` _(probe)_ #sym.arrow.r `FJORD`],
    [`MUMMY`], [Train], [4/6], [`SLATE` #sym.arrow.r `POIND` _(probe)_ #sym.arrow.r `MOCHA` #sym.arrow.r `MUMMY`],
    [`WIGHT`], [Train], [4/6], [`SLATE` #sym.arrow.r `TORIC` _(probe)_ #sym.arrow.r `UNMEW` _(probe)_ #sym.arrow.r `WIGHT`],
    [`PARER`], [Train], [4/6], [`SLATE` #sym.arrow.r `REMEN` _(probe)_ #sym.arrow.r `GAPPY` _(probe)_ #sym.arrow.r `PARER`],
    [`QUART`], [Unseen], [5/6], [`SLATE` #sym.arrow.r `CHIRT` #sym.arrow.r `BOART` #sym.arrow.r `TUART` #sym.arrow.r `QUART`],
    [`VIVID`], [Unseen], [6/6], [`SLATE` #sym.arrow.r `POIND` #sym.arrow.r `HUMID` #sym.arrow.r `RIGID` #sym.arrow.r `BIFID` #sym.arrow.r `VIVID`],
  ),
  caption: [Verbatim gameplay traces from `WordleNet_Full` (zero search, zero masking). On `WIGHT` and `PARER`, WordleNet autonomously executes two consecutive non-consistent probes to shatter rhyming trap families. On unseen `QUART` and `VIVID`, every late guess is 100% constraint-consistent, revealing the lexical-frequency gap between valid Scrabble words (`BOART`, `TUART`, `BIFID`) and common NYT answers.],
  scope: "parent",
  placement: top,
) <tab:traces>

These traces pinpoint the *exact* cause of the $approx 0.84$-guess gap between all-answers (*3.662*) and unseen-test (*4.498*) performance, as well as why Stage-2 PPO drove training rollouts down to *3.379* average guesses (100% win---surpassing the 1-step Entropy Oracle's 3.452!) while validation plateaued at 4.316:
1. *Lexical-Frequency Ambiguity on Unseen Answers:* On unseen `QUART`, after `SLATE` #sym.arrow.r `CHIRT`, WordleNet guesses `BOART`, `TUART`, and finally `QUART`. Every single guess strictly obeys every green, yellow, and gray clue (`_ _ A R T`). Because strict zero-leakage training forbade exposing which unseen words belong to $cal(A)$ (common English words), the model cannot distinguish everyday English `QUART` or `VIVID` from valid but obscure dictionary words `BOART`, `TUART`, or `BIFID`, spending 1--2 extra consistent turns eliminating obscure Scrabble spellings.
2. *RL Training-Set Over-Specialization:* When PPO fine-tunes on the closed 1,616-word training pool, the policy sharpens its phonotactic scores specifically around training answers, driving training rollouts to 3.379 avg guesses without improving held-out validation (4.320). Validation-gated checkpointing therefore preserves generalization cleanly.

= Interactive Live Visualization System

To make WordleNet's decision process transparent and verifiable, the accompanying repository ships two real-time viewers backed by the saved checkpoint (`checkpoints/wordlenet_best.pt`):
- *Interactive Web Viewer (`wordlenet watch`):* A FastAPI + HTML5 single-page application allowing users to pick *any* of the 12,953 valid 5-letter English words (or select curated trap/duplicate challenges or random unseen test words) and watch WordleNet play with 3D tile flips, playback controls, temperature sampling, a live *Top-10 Softmax Policy Inspector*, an entropy-collapse sparkline, and a *Mystery Human-Feedback Mode* where the user holds a secret word in mind and scores the network's guesses interactively.
- *Animated Terminal Viewer (`wordlenet play`):* A Rich-powered CLI renderer displaying side-by-side Wordle boards, probe tags, probability bars, policy entropy, and per-move latency.

= Limitations & Future Work

Three promising directions follow directly from our findings. First, our unseen-word case studies show that nearly all extra turns stem from valid but obscure Scrabble words (`BOART`, `TUART`, `BIFID`); incorporating an external unsupervised English word-frequency prior (e.g., from Wikipedia or Common Crawl unigrams, with zero leakage of Wordle's answer list) into the compositional head would likely close much of the gap toward $approx 3.7$ unseen average guesses. Second, distilling from a 2-step expected-turn dynamic-programming teacher @bertsimas2022exact rather than a 1-step entropy heuristic could further strengthen trap resolution. Third, the *State-Gated Compositional Action Head* pattern generalizes naturally beyond Wordle to other large-vocabulary combinatorial games, Mastermind variants, and constrained neural decoding tasks where policies must dynamically switch between information gathering and exact structural constraint satisfaction.

= Conclusion

We introduced *WordleNet*, an end-to-end neural network that plays Wordle strictly from observable game states to valid 5-letter English words in 0.144 ms per move with zero search or candidate filtering. Through systematic zero-leakage ablations, we identified two core bottlenecks---zero-shot vocabulary collapse in unstructured linear heads (*0.22%* unseen win) and exploration--constraint interference in ungated compositional heads (*42.86%*)---and showed that learned *Probe-vs-Solve* mode gating resolves both simultaneously, achieving *95.24%* win rate on completely unseen test words, *98.74%* (*3.662* avg guesses) across all 2,309 official NYT answers, *86.00%* on out-of-distribution dictionary words, and an emergent *0.00%* repeat rate.

#bibliography("references.bib", style: "ieee")
