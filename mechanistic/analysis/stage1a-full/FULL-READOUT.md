# Completed full Stage 1A — forced position 2 and saved-prefix replay

**Six verified A100 jobs, 288 position-2 rows and 1,024 replay rows.** Each of six models scored the same 48 screen prompts (16 math, 32 IF). MixSFT and RL-IF also scored the same 32 archived Full C100 IF continuations at the same 16 positions per trajectory, for 512 rows per model. Coverage was verified against accepted queues, exact job attempts, terminal receipts, manifest and summary counts, pinned screen hash, common prompt-token hashes and archived replay identities. The full cohort does not pool pilots or local Stage 1B generations.

[Analyzer tables](report.md) · [Machine report](report.json) · [Complete top-token count and replay supplement](supplement.json) · [Evidence hashes](evidence-sha256.json)

## Forced position 2

The two teacher labels do not encode unconditional, opposing protocol preferences. Both teachers were tested on the same IF and math prompts; interpret the distinction as domain-dependent behavior in the tested contexts. The displayed probability is the arithmetic mean across prompts, distinct from exponentiating the mean log-probability.

The forward pass supplies the same open-think prefix before position 2. Control tokens in the table are `</think>` (128003) for IF and `Okay` (33413) for math. Top-five columns count prompts containing the exact token, not semantic variants. Entropy is full-vocabulary entropy, averaged by prompt. The raw position rows linked by the JSON report retain every ranked token, its ID and log-probability.

| Model | Domain | Prompts | Tracked ID | Tracked argmax | Tracked top 5 | Mean p(tracked) | Modal argmax ID (N) | Mean entropy (nats) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MixSFT | if | 32 | 128003 | 32 | 32 | 0.999 | 128003 (32) | 0.015 |
| MixSFT | math | 16 | 33413 | 13 | 16 | 0.777 | 33413 (13) | 0.470 |
| RL-Math | if | 32 | 128003 | 32 | 32 | 0.999 | 128003 (32) | 0.015 |
| RL-Math | math | 16 | 33413 | 16 | 16 | 0.994 | 33413 (16) | 0.035 |
| RL-IF | if | 32 | 128003 | 32 | 32 | 0.995 | 128003 (32) | 0.055 |
| RL-IF | math | 16 | 33413 | 14 | 16 | 0.816 | 33413 (14) | 0.472 |
| Full C000 (seed 29) | if | 32 | 128003 | 0 | 0 | 1.84e-07 | 104694 (29) | 0.322 |
| Full C000 (seed 29) | math | 16 | 33413 | 0 | 0 | 1.06e-09 | 104694 (16) | 0.000 |
| LoRA C000 (seed 29) | if | 32 | 128003 | 32 | 32 | 0.999 | 128003 (32) | 0.017 |
| LoRA C000 (seed 29) | math | 16 | 33413 | 16 | 16 | 0.939 | 33413 (16) | 0.245 |
| LoRA C100 (seed 29) | if | 32 | 128003 | 32 | 32 | 0.998 | 128003 (32) | 0.022 |
| LoRA C100 (seed 29) | math | 16 | 33413 | 16 | 16 | 0.922 | 33413 (16) | 0.321 |

RL-Math and RL-IF both rank close first on 32/32 and 32/32 IF prompts, respectively. On math they rank the exact ‘Okay’ token first on 16/16 and 14/16, respectively. The observed contrast is domain-dependent behavior, not opposing teacher demands on the same IF inputs.

Restored Full C000 puts token 104694 first on 29/32 IF and 16/16 math prompts. The token is a byte-level token, not evidence that a full natural completion would contain a literal replacement glyph.

See the [KL table](report.md#teacher-to-target-kl) for both teacher references. Full-vocabulary teacher-to-target KL and KL after renormalizing both distributions on the teacher's top-16 support are different quantities. The support-mass columns show when the latter hides probability placed outside that set. Neither is old-to-new policy KL. This forced-prefix assay does not tell us whether a checkpoint naturally begins in the same context.

## Saved-prefix replay

Margin is **log p(EOS) minus log p(close)**, the negative of the analyzer table's convention. Positive means EOS is preferred to close, not necessarily preferred to every token. Each trajectory first contributes one mean over its positions; positions are not independent questions. The sensitivity column omits the final sampled position only when its observed next token is terminal EOS.

| Model | Trajectories | Positions | Mean margin (nats) | Median margin (nats) | Trajectory means favor EOS | Mean excluding observed terminal EOS (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MixSFT | 32 | 512 | +1.721 | +1.675 | 32/32 | +1.423 |
| RL-IF | 32 | 512 | +1.657 | +1.624 | 32/32 | +1.349 |

The paired change in EOS-minus-close for **RL-IF minus MixSFT** is **-0.063 nats** on average (median -0.055; 14 positive, 18 negative, 0 tied). After omitting observed terminal-EOS positions, the paired mean is -0.074 nats. These are differences on the same archived model-generated prefixes. They neither establish a causal source of collapse nor identify what was in either teacher's training distribution. In particular, EOS preference on replay is not evidence of RL-IF-specific lack of support for these contexts.

Stage 1B uses separate free-generation paired prompts and is not included here. No final-test inputs were used.
