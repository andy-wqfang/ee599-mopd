# Low-Rank Adaptation in Two-Teacher On-Policy Distillation: Learning-Rate Scaling, Rank-1 Routing, and Placement on SmolLM3-3B

**EE599 Term Project · Team 16:** Wenqu Fang (`20220827`), Jieon Ahn (`20220389`), Inhyeok Choi (`20255422`)

- **Extended Report (PDF):** [EE599_MOPD_Final_Report_Expanded.pdf](EE599_MOPD_Final_Report_Expanded.pdf)
- **Reproducible LaTeX & Figures:** [report/](report/)
- **Final Presentation & Notes:** [EE599_MOPD_Final_Presentation.pdf](slides/EE599_MOPD_Final_Presentation.pdf) · [Speaker Notes](slides/EE599_MOPD_Speaker_Notes.md)

![Two-Teacher Domain-Routed MOPD Overview](report/figures_expanded/fig1_mopd_overview.png)

---

## Motivation & Hypotheses

Merging distinct reinforcement-learning (RL) specialists into one unified model via **Multi-Teacher On-Policy Distillation (MOPD)** has become standard in frontier LLM post-training. However, updating all 3.08B parameters of `SmolLM3-3B` with mixed-precision AdamW requires **49.2 GB** of parameter and optimizer state (`24.6 GB` for Adam moments alone) before storing frozen teacher checkpoints, whereas Low-Rank Adaptation (LoRA) shrinks trainable weights below **1%** (`<0.5 GB` adapter and optimizer state).

Building on single-task findings from *LoRA Without Regret* (Schulman & Thinking Machines Lab, 2025) and *Open-MOPD* (Gao et al., 2026), we test how low-rank constraints behave under dense token-level supervision from two contrasting domain teachers (`RL-Math` and `RL-IF`) across **three hypotheses**:

- **H1 (Learning-Rate Scaling):** Best tested LoRA learning rates shift substantially above full fine-tuning under two-teacher OPD, while fixed $\alpha = 32$ scaling aligns curves across ranks $r \in \{1, 4, 16\}$.
- **H2 (Rank-1 Routing & Parity):** At its tuned learning rate, rank-1 LoRA (`1.89M` trainable weights, `0.061%` of base parameters) improves both domains simultaneously over single-teacher controls via domain routing and remains competitive with full-weight MOPD.
- **H3 (Parameter-Matched Placement):** At a matched `~7.5M` parameter budget, MLP-containing adapters outperform attention-only adapters, matching where static teacher RL updates concentrate.

---

## Methodology

- **Base Student & Frozen Teachers:** All 34 trained students start from `SmolLM3-3B MixSFT` and distill from frozen `RL-Math` (averaging `16.6k` tokens inside `<think>...</think>` on math prompts) and `RL-IF` (averaging `231` tokens with an immediate empty `<think>\n</think>` prefix on instruction-following prompts).
- **Controlled Training Schedule:** Every student trains in identical order on the same **256 mixed prompts** (`8` batches $\times$ `16` DAPO Math capped at `2,048` rollout tokens + `16` Nemotron IF capped at `1,024` tokens, giving `32` clipped PPO/AdamW updates; training seed `29`).
- **Top-$K$ On-Policy Objective & Length Balancing:** At each student-sampled token position, the routed domain teacher scores the student's top-$K = 16$ next-token candidates via log-ratio advantage $r_{t,v} = \tilde{p}_{\theta_{\text{old}}}(v \mid x, y_{<t})[\log \pi_{T_d} - \log \pi_{\theta_{\text{old}}}]$, weighted inversely by each domain's realized batch token count ($w_d \propto 1 / N_{\text{tokens}, d}$).
- **Controlled Ablation Grid (`34` trained students):**
  - *Group A (Rank $\times$ LR):* Full fine-tuning (`3e-7`–`1e-5`) and all-linear LoRA $r \in \{16, 4, 1\}$ (`1e-5`–`5e-4`, $\alpha = 32$).
  - *Group B (Placement $\times$ LR at `~7.5M`):* `MLP-Only r=5` (`7.05M`, `0.229%`) vs. `Attn-Only r=16` (`7.67M`, `0.249%`) across `1e-5`–`5e-4`.
  - *Group C (Single-Teacher Controls):* FullFT (`3e-6`) and rank-1 LoRA (`5e-5`) trained on the identical 256 mixed prompts using only `RL-Math` or only `RL-IF`.
- **Evaluation (`256` disjoint prompts in vLLM):**
  - **DAPO Math (`128` problems):** `math_verify` symbolic equivalence at $T = 0.6$ up to **30,000 tokens** (essential because an 8,192-token cutoff leaves `75%` of `RL-Math` generations unfinished).
  - **Nemotron Strict IF (`128` prompts, `296` rules):** Verified at $T = 1.0$ up to `1,024` tokens, requiring both all content constraints and the exact empty `<think>\n</think>` prefix.
  - **Uncertainty:** Overall Domain Macro accuracy (equal average of Math and Strict IF) with 10,000-resample domain-stratified paired bootstrap 95% confidence intervals.

---

## Key Results & Conclusions

| Configuration | Trainable | Peak LR | Math (30k) | Strict IF | Macro | Key Takeaway |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `MixSFT` (Base) | `0` | — | `37.50%` | `39.84%` | `38.67%` | Untrained starting student |
| `RL-Math` / `RL-IF` Teachers | `3,075M` | — | `54.69%` / `38.28%` | `42.19%` / `54.69%` | `48.44%` / `46.48%` | Single-domain specialists |
| `FullFT` Multi-Teacher | `3,075M` | `3e-6` | `53.91%` | `53.91%` | `53.91%` | Narrow low-LR optimum; IF fails at `1e-5` |
| `All-Linear r=1` Math / IF Only | `1.89M` | `5e-5` | `54.69%` / `35.16%` | `37.50%` / `52.34%` | `46.09%` / `43.75%` | Improves only its assigned domain |
| `All-Linear r=1` Multi-Teacher | `1.89M` | `5e-5` | `54.69%` | `53.91%` | **`54.30%`** | **`+8.20` / `+10.55 pp` vs. controls; matches FullFT** |
| `All-Linear r=4` Multi-Teacher | `7.56M` | `1e-4` | `54.69%` | `60.16%` | `57.42%` | Strongest all-linear macro (`+3.52 pp` vs. FullFT) |
| `MLP-Only r=5` Multi-Teacher | `7.05M` | `2e-4` | `59.38%` | `56.25%` | **`57.81%`** | Converges within 3 passes of Attn/All-Lin. |
| `Attn-Only r=16` Multi-Teacher | `7.67M` | `2e-4` | `56.25%` | `57.03%` | `56.64%` | Retains `64/128` IF at `5e-4` (MLP drops to `2/128`) |

1. **Higher LoRA Learning Rates Are Essential (H1):** Every LoRA family under-steps near `45%` macro at `1e-5` (where full tuning already collapses) and peaks **17×–67×** higher (`5e-5`–`1e-4` for all-linear ranks, gaining `+7.03` to `+11.72 pp`; `2e-4` for Group B placements, gaining `+15.23` and `+10.55 pp`). Under overshoot, strict IF fails before math because oversized updates destabilize the single immediate `</think>` closing token after `<think>\n`.
2. **Rank-1 Routing Consolidates Both Skills at Full-Tuning Parity (H2):** With only `0.061%` trainable weights, domain-routed rank-1 LoRA beats matched single-teacher controls by **`+8.20 pp`** and **`+10.55 pp`** and finishes within one net prompt of full fine-tuning (`54.30%` vs. `53.91%`, 95% CI `[-5.08, +5.86] pp`).
3. **Placements Converge at Peak Rates, Diverge at Extreme LR (H3):** Tuned `MLP-Only r=5`, `All-Linear r=4`, and `Attn-Only r=16` converge within `1.2 pp` (`56.64%`–`57.81%`), leaving H3's predicted MLP advantage unsupported. Measuring teacher *update density* (average squared RL weight change per parameter) offers one plausible post-hoc explanation: normalized per parameter, teacher weight changes in MLP are near parity with attention (`1.04×` in `RL-Math`, `0.71×` in `RL-IF`). At `5e-4`, strict IF diverges sharply (`64/128` for `Attn-Only r=16` vs. `2/128` for `MLP-Only r=5`).

---

## Repository Structure

| Path | Description |
| --- | --- |
| `EE599_MOPD_Final_Report_Expanded.pdf` | Extended 7-page final report (6-page body + references) |
| `report/` | Reproducible LaTeX source (`main_expanded.tex`), bibliography, CSVs, and figure generator |
| `slides/` | Final presentation PDF and slide-by-slide speaker notes |
| `tml_study/` | Final 34-student sweep configs, training/evaluation/analysis scripts, and verification CSVs |
| `src/`, `scripts/`, `configs/` | Core portable MOPD trainer, top-$k$ KL/PPO objective, checkpointing, and unit tests |
| `mechanistic/` | Earlier diagnostic probes, matched A100 runtime plans, and pilot/stage readouts |
| `tests/` | Unit tests for checkpointing, backup integrity, and resume recovery |

---

## Quick Reproduction

Regenerate report figures and build the extended PDF:

```bash
cd report
python3 scripts/generate_expanded_figures.py
pdflatex main_expanded.tex && bibtex main_expanded && pdflatex main_expanded.tex && pdflatex main_expanded.tex
```

Run the repository unit tests:

```bash
python3 -m unittest discover -s tests
```

See [PROVENANCE.md](PROVENANCE.md) for dataset provenance, model revisions, and Colab workflow details.
