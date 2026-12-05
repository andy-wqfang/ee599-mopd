# Prospective development selection for the matched teacher controls

Recorded December 5, 2026, before the first production 256-item development evaluation completed. The six-candidate scores have not been examined. This operationalizes “best stabilized Arm C recipe” in the execution plan. It does not alter the frozen historical screen or claim that an empirical format threshold proves optimization stability.

The eligible pool consists of these complete seed-29, eight-batch Stage-2 runs, each with 32 updates and 256 training trajectories:

1. `full-C100-lr1e6-seed29`
2. `full-C101-lr1e6-seed29`
3. `full-C000-lr1e6-seed29`
4. `full-C100-lr3e6-seed29`
5. `full-freezeemb-C100-lr3e6-seed29`
6. `lora-C100-lr1e5-seed29`

Evaluate all six, and MixSFT, RL-Math and RL-IF, on the same complete development set: 128 math and 128 IF prompts, one sampled response per prompt, using the prospective local Graph R2 Stage-3 protocol. A timing pilot, partial evaluation, historical checkpoint or incomplete training run cannot enter this ranking. The original training configs are pinned by [the existing roster](configs/stage2-cuda/roster.json). The 32 fixed training probes overlap development and must be disclosed. No sealed-test result enters selection.

A candidate is eligible when its training/archive validation and complete evaluation pass and its IF `think_format_ok` count is at least 120/128 under the frozen verifier and reporter. Rank eligible candidates by `math_correct + strict_if_correct`, equivalent to equal-domain macro accuracy because both domains have 128 questions. Break an exact tie by larger `min(math_correct, strict_if_correct)`, then by the fixed order above. Report all candidates, including those failing the format threshold. Invalid or incomplete runs are unresolved work, not silently omitted candidates. If none qualify, record “no stabilized candidate under the prespecified rule”; do not lower the threshold after seeing scores or present a nonqualifying winner as stabilized.

Generate Arm A and Arm B from the exact winning resolved configuration, using `scripts/make_roster.py --winner-config ... --output ...` in a fresh directory. Preserve parameterization, LR, embedding scope, optimizer, mechanisms, seed, prompt schedule and training budget. Only teacher routing and run/output identifiers, plus explicit matched-control metadata, may differ. Pin the winning configuration and complete development report before dispatch. Arm A uses RL-Math for both domains; Arm B uses RL-IF for both domains. Arm C routes the domain-specific teacher.

The empirical selection pool includes the matched `3e-6` pair and nominal-rate LoRA. This is broader than the hypothesis's narrow examples of low-rate full training or step-matched LoRA. Do not call the LoRA rate step-matched without an independently measured old-to-new policy KL comparison. Optional `1e-5` full or exploratory LoRA-rate runs are mechanistic diagnostics outside this primary selection pool.

Retain the nine planned sealed-test comparators: three source models; full C000, C100 and C101 at `1e-6`; same-A100 LoRA C100 at `1e-5`; and the matched A/B controls. If the winning C recipe is a `3e-6` checkpoint absent from those nine, add that winner as a tenth finalist. This preserves both the matched low-rate C100/C101 contrast and the selected C/A/B comparison. Reprice the complete nine- or ten-model local evaluation before final freeze. A nominal comparator that fails the format threshold remains labeled as such, not relabeled “stabilized.” Freeze all checkpoint identities, decoder, backend, analysis and the whole roster before any sealed access.

H3's primary comparison is the selected C minus each matched single-teacher control on equal-domain macro accuracy, with per-domain results and paired question-clustered uncertainty. Selection on dev is not independent confirmation; the sealed comparison supplies the held-out assessment. One training seed limits conclusions about variation across training runs. Preserving a prefix, improving verifier content accuracy and improving math correctness are separate outcomes.
