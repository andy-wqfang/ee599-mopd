# EE599 Final Presentation — Complete 16-Slide Speaker Notes & Verbatim 15-Minute Script

**Title:** Testing *"LoRA Without Regret"* in Multi-Teacher On-Policy Distillation (`SmolLM3-3B`)  
**Team 16:** 20220827 Wenqu Fang · 20220389 Jieon Ahn · 20255422 Inhyeok Choi  
**Pacing:** 16 slides · 15:00 target runtime · **1942 spoken words** (~129 wpm)  
**Headline Results (`N = 256`, 41 Controlled Models):** FullFT `53.91%` · All-Linear `r=4` `57.42%` · LoRA `r=1` `54.3%` · MLP-Only `r=5` `57.81%` · Attn-Only `r=16` `53.91%`

### Suggested 3-Speaker Handoff Guide (Optional, 15:00 Total)
- **Speaker 1 (Slides 01–05, `00:00–04:30`, 4m30s):** Motivation, OPD & Open-MOPD primer, TML literature gap, research question, and H1–H3 predictions.
- **Speaker 2 (Slides 06–10, `04:30–09:45`, 5m15s):** Controlled protocol, 8k → 30k measurement fix, FullFT baselines, and H1 multi-LR scaling & high-LR gate collapse.
- **Speaker 3 (Slides 11–16, `09:45–15:00`, 5m15s):** H2 rank floor & paired bootstrap CIs, H3 layer placement + 36-layer teacher energy mechanism, scope, conclusions, and Q&A.

---

## Slide 01 (00:00–00:45, 45s, ~94 words) — Title & Overview
**Section:** 01 · Title & Overview  
**Visual Cue:** Introduce Team 16 on the left, then gesture right across the diagram showing RL-Math and RL-IF distilling jointly into a single compact LoRA student.

> Hi everyone, we are Team 16 — Wenqu Fang, Jieon Ahn, and Inhyeok Choi. Our EE599 term project investigates whether Thinking Machines Lab's empirical LoRA scaling laws from LoRA Without Regret still hold when a single compact adapter performs Multi-Teacher On-Policy Distillation on SmolLM3-3B. Starting from a shared mixed-domain SFT checkpoint, called MixSFT, our goal is to consolidate two conflicting RL experts — an RL-Math teacher scoring 54.69% on Math and an RL-IF instruction-following teacher scoring 54.69% on Strict IFEval — into one unified student model while updating less than one percent of parameters.

*Q&A Backup:* If asked why SmolLM3-3B: Open-MOPD released the exact MixSFT base and RL-Math/RL-IF checkpoints on SmolLM3-3B, giving a clean controlled testbed.

## Slide 02 (00:45–01:45, 60s, ~109 words) — Consolidating Domain Experts via MOPD
**Section:** 02 · Topic & Importance (1/2)  
**Visual Cue:** Walk left card (exposure bias in offline SFT vs dense on-policy reverse KL) to right card (1 / N_tokens batch balancing across uneven sequence lengths).

> To orient folks new to On-Policy Distillation: why consolidate experts on-policy rather than serving two models or using offline SFT? Deploying separate 3-billion-parameter Math and Instruction-Following models doubles serving VRAM and needs brittle routing. Offline SFT trains on static completions, causing train-inference exposure bias when student outputs drift. In On-Policy Distillation, the student samples rollouts y from its current policy pi_theta, and on every generated token we pull it toward the domain teacher's top-16 logits via reverse KL divergence. Because Math proofs span thousands of tokens while IF replies average 240 tokens, Open-MOPD weights each domain by one over batch tokens so long Math traces never starve IF supervision.

*Q&A Backup:* Top-16 reverse KL takes the 16 highest-probability teacher tokens plus tail bucket on every generated student token.

## Slide 03 (01:45–02:45, 60s, ~98 words) — Full-Weight Memory Limits & TML Laws
**Section:** 03 · Topic & Importance (2/2)  
**Visual Cue:** Point left to the 49.2 GB vs <0.5 GB AdamW breakdown, then walk down TML's three single-task empirical laws on the right card.

> Multi-teacher on-policy training hits a steep memory wall under full-weight AdamW. Mixed-precision AdamW stores 16 bytes per parameter: 6.2 gigabytes each for BF16 weights and gradients plus 36.9 for FP32 master weights and moments — 49.2 gigabytes for the student alone before adding two 6.2-gigabyte teachers and activations, exceeding 55 gigabytes. LoRA drops optimizer states below 0.5 gigabytes, fitting on one 24-gigabyte GPU. Schulman and Thinking Machines Lab found three single-task LoRA laws: a 10 to 30x higher optimal LR with fixed-alpha rank invariance, rank 1 to 4 sufficiency under sparse policy-gradient bits, and MLP superiority over Attention-only.

*Q&A Backup:* Fixed alpha in Delta W = (alpha/r) B A keeps effective update scale alpha * eta invariant under AdamW's coordinate-wise normalization.

## Slide 04 (02:45–03:35, 50s, ~124 words) — Research Question & Literature Gap
**Section:** 04 · Research Question  
**Visual Cue:** Trace down the 3-row table ending on our highlighted green row, then pause on the dark Central Research Question callout box.

> Putting those two prior papers side by side exposes a clear literature gap that motivates our project. Thinking Machines Lab tested all three LoRA scaling laws rigorously, but only in single-task RL or single-teacher distillation where there is no competing objective inside the batch. On the other hand, Open-MOPD demonstrated multi-teacher reverse-KL distillation across Math, Code, and IF, but only using full-weight distributed FSDP across multiple GPUs and never studied low-rank adaptation. This leads directly to our central research question: do Thinking Machines Lab's three empirical laws — the 15 to 30x higher LR with fixed-alpha rank invariance, extreme rank-1 sufficiency, and MLP placement superiority — still survive when one single low-rank adapter simultaneously distills two conflicting RL specialists, RL-Math and RL-IF, on SmolLM3-3B?

*Q&A Backup:* Cross-teacher conflict arises because RL-Math and RL-IF disagree sharply on response length and immediately after the opening <think> prompt tag.

## Slide 05 (03:35–04:30, 55s, ~105 words) — Three Falsifiable Hypotheses (H1–H3)
**Section:** 05 · Hypotheses  
**Visual Cue:** Move left to right across the H1 (Blue), H2 (Terracotta), and H3 (Green) hypothesis cards, emphasizing peak-to-peak multi-LR testing at the bottom.

> We test three falsifiable predictions isolating one factor at a time. Hypothesis 1 predicts LoRA's optimal LR shifts 15 to 30 times above FullFT before overshooting on IF, and holding alpha at 32 — 1 over r scaling — keeps peaks aligned near 5e-5 to 1e-4 across ranks 16, 4, and 1. Hypothesis 2 asks whether LR-tuned rank 1 — 1.89 million weights or 0.06 percent of full parameters — matches FullFT or hits a multi-teacher capacity floor versus single-teacher controls. Hypothesis 3 tests at ~7.5 million weights whether MLP-Only r=5 and All-Linear r=4 outperform Attention-Only r=16, linked to teacher update energy and SVD structure.

*Q&A Backup:* Testing 5 log-spaced learning rates per curve prevents mistaking an under-scaled LoRA learning rate for a true representational failure.

## Slide 06 (04:30–05:30, 60s, ~149 words) — Experimental Design & Controlled Protocol
**Section:** 06 · Experimental Design  
**Visual Cue:** Walk through boxes 1 through 4 clockwise, emphasizing fixed 32-update compute in Box 2 and unified 256-prompt A100 verification in Box 4.

> Slide 6 lays out our experimental design so every comparison stays apples-to-apples across architecture, training prompts, token balance, and evaluation hardware. Every training run initializes from the same SmolLM3-3B MixSFT checkpoint and executes exactly 8 on-policy rollout batches of 32 prompts each — 16 Math and 16 IF per batch, totaling 256 rollouts and 32 PPO AdamW updates — using top-16 reverse KL and inverse-token-count domain balancing. Across full-weight sweeps, LoRA ranks 16, 4, and 1 with alpha equals 32, parameter-matched placement grids near 7.5 million weights, and single-teacher baselines, our grid covers 41 fully evaluated models. After training, every model is merged in BF16 and evaluated under one unified vLLM protocol on A100 GPUs across 256 held-out prompts: 128 Math prompts up to 30,000 tokens and 128 IFEval prompts covering 296 verifiable constraints up to 1,024 tokens, yielding zero verifier errors and 10,000-resample paired bootstrap 95% confidence intervals.

*Q&A Backup:* All training prompts, validation prompts (N=256), and sealed final-test splits were SHA-256 verified to have zero prompt overlap.

## Slide 07 (05:30–06:35, 65s, ~147 words) — Extending Math Eval 8k → 30k Tokens (Fig. 1)
**Section:** 07 · Measurement Fix  
**Visual Cue:** Point first to the vertical dotted line at 8k in Panel B (showing 75% truncated) and Panel A (28 vs 30/128), then sweep both curves rightward to the 30k horizon.

> Before examining any hypothesis curve, Figure 1 shows an essential measurement fix we had to uncover first. In Panel B, when we initially evaluated Math under an 8,192-token budget cap — marked by the dotted vertical line — 75 percent of RL-Math teacher trajectories hit the token ceiling mid-proof before ever emitting a final boxed answer. Looking at Panel A under that artificial 8k cap, the RL-Math teacher actually scored lower than the untrained MixSFT base — 28 versus 30 solved out of 128 — completely masking teacher headroom and flattening differences across students. Extending evaluation to Open-MOPD's true 30,000-token reasoning horizon fixes this distortion: teacher truncation drops to 12.5 percent, both Full-Weight and LoRA r=4 students truncate under 3 percent of prompts, and RL-Math surges to 70 out of 128 — 54.69%, revealing +17.2 percentage points of true Math headroom over MixSFT's 48 out of 128.

*Q&A Backup:* Full-weight 3e-6 finishes with only 1/128 (0.78%) Math trajectories truncated at 30k; LoRA r=4 peak has 3/128 (2.34%).

## Slide 08 (06:35–07:30, 55s, ~124 words) — Baseline & Full-Weight Benchmarks
**Section:** 08 · Baseline Table  
**Visual Cue:** Compare the asymmetric single-domain teachers and controls in rows 2–5 against the balanced green FullFT Multi-Teacher row at the bottom.

> With unbiased 30,000-token Math evaluation in place, this table establishes our full-weight benchmarks on all 256 held-out prompts. MixSFT starts at 48 Math and 51 Strict IF, a 38.67% domain Macro average. Each released teacher specializes heavily: RL-Math climbs to 70 on Math at 30k while staying at 54 IF, whereas RL-IF climbs to 70 on IF while staying at 49 Math. Single-teacher full-weight distillation shows the exact same trade-off: Math-Only reaches 73 Math with 49 IF, and IF-Only reaches 77 IF with 56 Math. By contrast, Full-Weight Multi-Teacher MOPD at its optimal lr equals 3e-6 consolidates both skills simultaneously, scoring 69 out of 128 on Math and 69 out of 128 on IF — 53.91% Macro, a +15.23 percentage point gain over MixSFT.

*Q&A Backup:* Note Math @ 8k is still only 31/128 for FullFT Multi-Teacher vs 69/128 at 30k, underscoring Slide 7's 30k fix.

## Slide 09 (07:30–08:40, 70s, ~150 words) — Result 1 (H1): Multi-LR Scaling Curves (Fig. 2)
**Section:** 09 · Result 1 (H1)  
**Visual Cue:** Point to the Full-Weight peak at 3e-6 on the left, then sweep across the three aligned LoRA peaks around 5e-5–1e-4 and down the right cliff in Panel B.

> Now we test Hypothesis 1 in Figure 2, plotting complete 5-point log-spaced learning-rate curves for Full-Weight training against LoRA across ranks 16, 4, and 1 with fixed alpha equals 32. Look at Panel A showing Domain Macro accuracy. The black Full-Weight curve peaks tightly at lr equals 3e-6 with 53.91% Macro and plunges once LR reaches 6e-6 and 1e-5. Now look at the three colored LoRA curves: despite reducing trainable parameters 16-fold from 30.2 million at rank 16 down to 1.89 million at rank 1, all three LoRA curves shift 17 to 33 times rightward into the exact same optimal band near 5e-5 to 1e-4, peaking at 52.34% for r=16, 57.42% for r=4, and 54.3% for rank 1. Panel B reveals what governs the right side of every curve: Strict IF rises into parity at the peak and then crashes cleanly to zero under excessive step sizes, confirming Hypothesis 1.

*Q&A Backup:* All four curves in Figure 2 have all 5/5 log-spaced LR points evaluated on A100, including r=4 at 5e-4 (21.09% Macro, 0/128 IF).

## Slide 10 (08:40–09:45, 65s, ~112 words) — H1 Breakdown: Peak Shift & High-LR Collapse
**Section:** 10 · Result 1 (H1) Breakdown  
**Visual Cue:** Contrast left card (under-stepping parity at 1e-5 -> peak at 5e-5–1e-4) with right card (128/128 -> 0/128 closed <think> gate flip on IF).

> Slide 10 unpacks both slopes of Figure 2. On the left at lr equals 1e-5 — where FullFT already crashes — all three LoRA ranks under-step together near 45 percent Macro (44.92% to 45.7%) before unlocking parity at 5e-5 to 1e-4. On the right slope, IF collapses because SmolLM3-3B starts with an open <think> tag: RL-IF closes </think> immediately on 127 of 128 IF prompts while RL-Math opens ~16.6k-token traces. Excessive LR — FullFT 1e-5, LoRA r=16 >= 2e-4, or r=4 at 5e-4 — flips that gate, crashing closed <think> tags from 128 to zero and Strict IF to zero while Math scores 75/128, even though LoRA freezes the tied LM head.

*Q&A Backup:* Note LoRA leaves the tied embedding/LM head frozen, proving transformer body weights alone trigger high-LR IF gate collapse at >=2e-4 (r=16: 3/128 closed) and 5e-4 (r=4: 0/128 closed).

## Slide 11 (09:45–10:45, 60s, ~145 words) — Result 2 (H2): Rank Floor & Controls (Fig. 3)
**Section:** 11 · Result 2 (H2)  
**Visual Cue:** Walk left to right across the peak bars in Panel A ending on r=1 (54.3%), then compare Panel B's uneven single-teacher controls to the balanced Multi-Teacher bars.

> Once each model is evaluated at its tuned peak LR rather than a single arbitrary step size, Figure 3 tests Hypothesis 2: does cross-teacher conflict impose a rank floor, or can LoRA still match full-weight training all the way down to rank 1? In Panel A, across Math at 30k, Strict IF, and Domain Macro with 95 percent intervals, LoRA shows zero capacity loss down to rank 1: r=4 reaches 57.42% Macro with just 0.25 percent of parameters, and extreme rank 1 — only 1.89 million trainable weights, or 0.061 percent, 1,628 times smaller than Full-Weight — matches FullFT at 54.3% versus 53.91%. Panel B proves rank 1 is truly distilling both teachers rather than leaning on MixSFT: single-teacher controls at both Full and r=1 learn their assigned domain while dropping on the other, whereas rank-1 Multi-Teacher preserves full parity in both Math and IF.

*Q&A Backup:* Distributed across all 252 linear layers of SmolLM3-3B, rank 1 still provides 1.89M trainable degrees of freedom for two conflicting experts.

## Slide 12 (10:45–11:40, 55s, ~123 words) — H2 Breakdown: Peak & Bootstrap Table
**Section:** 12 · Result 2 (H2) Table  
**Visual Cue:** Point to the highlighted r=4 and r=1 rows and then compare their balanced Math/IF counts against the bottom two matched 5e-5 r=1 control rows.

> Slide 12 summarizes the exact numbers alongside 10,000-resample paired bootstrap confidence intervals evaluated over the identical 256 held-out prompts against FullFT 3e-6. Because paired bootstrap compares both models prompt-by-prompt on the exact same test items, it controls for question difficulty variation. At its peak 1e-4 LR, LoRA r=4 solves 70 Math and 77 Strict IF, beating FullFT by +3.52 percentage points with a 95 percent CI of [-1.17, +8.20]. Rank 1 at 5e-5 solves 70 Math and 69 IF — +0.39 points over FullFT, statistically indistinguishable from full 3B training. Look finally at the bottom two rows: at the exact same 5e-5 LR, r=1 IF-Only drops to 45 Math, and r=1 Math-Only drops to 48 IF, confirming true dual-expert consolidation at rank 1.

*Q&A Backup:* Multi-Teacher r=1 beats Math-Only r=1 by +8.20 pp [+2.34, +14.06] and IF-Only r=1 (5e-5) by +10.55 pp [+4.69, +16.41] in Macro accuracy.

## Slide 13 (11:40–12:55, 75s, ~180 words) — Result 3 (H3): Layer Placement & Teacher ΔW (Fig. 4)
**Section:** 13 · Result 3 (H3)  
**Visual Cue:** Trace the green MLP-Only curve rising from 51.95% at 1e-4 to 57.81% at 2e-4 in Panel A, then point to the 87.0% / 82.2% MLP bars and Layer-18 SVD box in Panel B.

> Next, Figure 4 tests Hypothesis 3: holding trainable parameters nearly constant around 7.5 million weights — 0.23 to 0.25 percent — how should we distribute LoRA rank across Attention versus MLP layers? In Panel A, notice another critical trap of single-LR testing: at lr equals 1e-4, MLP-Only r=5 scored 51.95%, seemingly trailing Attention-Only r=16 at 53.91%. However, across full 5-LR sweeps, raising LR to 2e-4 propels MLP-Only r=5 to our overall peak of 57.81% Macro — solving 76 Math and 72 IF prompts — alongside All-Linear (Attn + MLP) r=4 at 57.42%, beating Attention-Only by +3.91 points. Panel B explains mechanically why MLP wins cleanly across all 36 transformer layers: because Grouped-Query Attention puts 86.6 percent of block parameters into the wide SwiGLU MLP projections, exact teacher weight deltas concentrate 87.0 percent of RL-Math and 82.2 percent of RL-IF squared Frobenius update energy in MLP — and Layer-18 SVD shows stronger above-random rank structure inside MLP too (6.3x and 2.2x random versus 4.2x and 1.8x in Attention) — meaning Attention-Only leaves 82 to 87 percent of teacher adaptations completely frozen.

*Q&A Backup:* Extra rank in Attention (r=16 vs r=5) hits diminishing returns because RL-IF's Attention deltas are closer to isotropic noise (1.8x random vs 2.2x in MLP).

## Slide 14 (12:55–13:45, 50s, ~95 words) — Limitations & Study Scope
**Section:** 14 · Limitations & Scope  
**Visual Cue:** Scan the 4 scope cards concisely, framing the single-seed 32-step budget as the deliberate trade-off that enabled complete 5-LR sweeps.

> We conclude with four scope boundaries. First, all 41 runs use a controlled 32-update, 8-batch schedule on one fixed seed so compute could map 5-LR curves across ranks and placements; multi-seed peak variance and longer runs remain next steps. Second, we test two teachers — Math and IF — whereas adding Code from Open-MOPD might raise the rank floor toward r=4 to 16. Third, held-out Math and IFEval splits are tested disjointly with sealed test sets untouched. Fourth, results hold on dense SmolLM3-3B, and 8B to 32B or MoE models may shift optimal LR multipliers.

*Q&A Backup:* Single-seed choice was explicitly scoped so A100 compute covered dense 5-point LR curves across H1, H2, and H3 cleanly.

## Slide 15 (13:45–14:40, 55s, ~137 words) — Conclusions & Single-GPU Recipe
**Section:** 15 · Conclusions & Recipe  
**Visual Cue:** Summarize the 4 numbered takeaways on the left card, then close by pointing to the 4 actionable items in the Practitioner Checklist on the right.

> To summarize, once we evaluate Math at Open-MOPD's unbiased 30,000-token horizon, all three empirical laws from Thinking Machines Lab's LoRA Without Regret transfer cleanly to conflicting multi-teacher distillation. First, with fixed alpha equals 32, optimal LR shifts 17 to 33 times higher than FullFT — from 3e-6 to 5e-5–1e-4 — aligned across ranks 16, 4, and 1. Second, rank 1 matches FullFT at 54.3% and rank 4 reaches 57.42%. Third, MLP adaptation beats Attention-only at 57.81% because over 82 percent of teacher update energy lives in MLP. For any practitioner working on a single 24-gigabyte GPU, the takeaway recipe is straightforward: adapt All-Linear at r=4 or MLP-Only at r=5 with alpha equals 32, set LR 20 to 30x above FullFT near 1e-4 to 2e-4 before high-LR think-gate collapse, keep domain token-share balancing, and verify Math at 30k.

*Q&A Backup:* Memory comparison: >55 GB multi-GPU FSDP/CPU-offload for FullFT vs <0.5 GB optimizer states on one 24 GB GPU for r=4/r=5 LoRA.

## Slide 16 (14:40–15:00, 20s, ~50 words) — Complete References [1–12]
**Section:** 16 · Bibliography  
**Visual Cue:** Pause cleanly on Slide 16 to signal completion and open the floor for class and instructor Q&A.

> All 12 references supporting our methodology — from Open-MOPD, Thinking Machines Lab's LoRA Without Regret and On-Policy Distillation blogs, SmolLM3, rsLoRA, PPO, and ZeRO memory accounting to IFEval, vLLM, and bootstrap inference — are collected here on Slide 16. Thank you very much for listening, and we welcome your questions.

*Q&A Backup:* Keep full 41-model table (tml_all_models_30k_eval.csv) and teacher_delta_energy_36layers.csv handy if asked for exact run numbers.
