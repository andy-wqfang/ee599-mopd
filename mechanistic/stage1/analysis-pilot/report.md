# Stage 1 Pilot analysis

Coverage: 9/9 queued jobs with complete checked exports.

Pilot only. These results are excluded from full-screen summaries.

## Position 2

Prompt means in nats after the exact open-think prefix.

| Model | Domain | Prompts | log p(close) | log p(Okay) | log p(EOS) | Entropy |
|---|---|---:|---:|---:|---:|---:|
| MixSFT | if | 4 | -0.001 | -11.938 | -8.970 | 0.011 |
| MixSFT | math | 4 | -16.118 | -0.087 | -19.274 | 0.283 |
| RL-Math | if | 4 | -0.002 | -11.158 | -9.314 | 0.015 |
| RL-Math | math | 4 | -20.756 | -0.006 | -28.053 | 0.039 |
| RL-IF | if | 4 | -0.006 | -11.241 | -9.335 | 0.072 |
| RL-IF | math | 4 | -16.868 | -0.087 | -20.462 | 0.283 |
| Full C000 (seed 29) | if | 4 | -19.705 | -18.947 | -24.791 | 0.344 |
| Full C000 (seed 29) | math | 4 | -34.484 | -23.828 | -37.371 | 0.000 |
| LoRA C000 (seed 29) | if | 4 | -0.002 | -11.955 | -9.220 | 0.019 |
| LoRA C000 (seed 29) | math | 4 | -17.591 | -0.060 | -21.466 | 0.220 |
| LoRA C100 (seed 29) | if | 4 | -0.002 | -11.377 | -9.221 | 0.026 |
| LoRA C100 (seed 29) | math | 4 | -17.599 | -0.068 | -21.318 | 0.240 |

### Teacher-to-target KL

Full-vocabulary KL and teacher-top-16 renormalized KL are distinct. The masses show how much of each original distribution lies on the teacher's selected support.

| Target | Domain | Teacher | Prompts | Full KL (nats) | Renormalized top-16 KL (nats) | Teacher mass | Target mass |
|---|---|---|---:|---:|---:|---:|---:|
| MixSFT | if | RL-IF | 4 | 0.0129 | 0.0064 | 0.9967 | 0.9996 |
| MixSFT | if | RL-Math | 4 | 0.0009 | 0.0008 | 0.9996 | 0.9996 |
| MixSFT | math | RL-IF | 4 | 0.0000 | 0.0000 | 1.0000 | 1.0000 |
| MixSFT | math | RL-Math | 4 | 0.0637 | 0.0637 | 1.0000 | 1.0000 |
| RL-Math | if | RL-IF | 4 | 0.0144 | 0.0076 | 0.9967 | 0.9996 |
| RL-Math | if | RL-Math | 4 | 0.0000 | 0.0000 | 0.9996 | 0.9996 |
| RL-Math | math | RL-IF | 4 | 0.1426 | 0.1426 | 1.0000 | 1.0000 |
| RL-Math | math | RL-Math | 4 | 0.0000 | 0.0000 | 1.0000 | 1.0000 |
| RL-IF | if | RL-IF | 4 | 0.0000 | 0.0000 | 0.9967 | 0.9967 |
| RL-IF | if | RL-Math | 4 | 0.0046 | 0.0018 | 0.9996 | 0.9962 |
| RL-IF | math | RL-IF | 4 | 0.0000 | 0.0000 | 1.0000 | 1.0000 |
| RL-IF | math | RL-Math | 4 | 0.0637 | 0.0637 | 1.0000 | 1.0000 |
| Full C000 (seed 29) | if | RL-IF | 4 | 19.6668 | 2.0668 | 0.9967 | 0.0000 |
| Full C000 (seed 29) | if | RL-Math | 4 | 19.6934 | 2.9942 | 0.9996 | 0.0000 |
| Full C000 (seed 29) | math | RL-IF | 4 | 23.6537 | 6.0872 | 1.0000 | 0.0000 |
| Full C000 (seed 29) | math | RL-Math | 4 | 23.7979 | 6.2387 | 1.0000 | 0.0000 |
| LoRA C000 (seed 29) | if | RL-IF | 4 | 0.0073 | 0.0037 | 0.9967 | 0.9993 |
| LoRA C000 (seed 29) | if | RL-Math | 4 | 0.0007 | 0.0004 | 0.9996 | 0.9993 |
| LoRA C000 (seed 29) | math | RL-IF | 4 | 0.0057 | 0.0057 | 1.0000 | 1.0000 |
| LoRA C000 (seed 29) | math | RL-Math | 4 | 0.0391 | 0.0391 | 1.0000 | 1.0000 |
| LoRA C100 (seed 29) | if | RL-IF | 4 | 0.0050 | 0.0026 | 0.9967 | 0.9990 |
| LoRA C100 (seed 29) | if | RL-Math | 4 | 0.0009 | 0.0004 | 0.9996 | 0.9990 |
| LoRA C100 (seed 29) | math | RL-IF | 4 | 0.0022 | 0.0022 | 1.0000 | 1.0000 |
| LoRA C100 (seed 29) | math | RL-Math | 4 | 0.0468 | 0.0468 | 1.0000 | 1.0000 |

## Archived unclosed-think replay

Margin is log p(close) minus log p(EOS). Negative values favor EOS over close, not necessarily over every token. Each prompt contributes one mean over its sampled positions. Positions are repeated observations within trajectories, not independent examples. This replay does not establish the teacher's training distribution.

| Model | Prompts | Positions | Mean prompt margin (nats) | Median prompt margin (nats) | Mean favors EOS (prompts) |
|---|---:|---:|---:|---:|---:|
| MixSFT | 4 | 64 | -2.227 | -2.310 | 4/4 |
| RL-IF | 4 | 64 | -2.008 | -2.085 | 4/4 |

Matched RL-IF minus MixSFT margin across 4 prompts: +0.219 nats on average.

Per-prompt margin and endpoint summaries are in the JSON report.

## Paired IF prefix-prefill

Delta is prefilled minus unprefilled in percentage points. Protocol compliance includes the injected prefix. Repetition and unparseable flags are diagnostic, not official grading.

| Model | Metric | Scored / expected pairs | Unprefilled | Prefilled | Control only | Treatment only | Delta (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| MixSFT | content_ok | 4/4 | 2/4 | 2/4 | 0 | 0 | +0.0 |
| MixSFT | exact_prefix_compliance | 4/4 | 4/4 | 4/4 | 0 | 0 | +0.0 |
| MixSFT | strict_if_pass | 4/4 | 2/4 | 2/4 | 0 | 0 | +0.0 |
| MixSFT | token_cap | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| MixSFT | repetition_loop | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| MixSFT | unparseable_proxy | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| MixSFT | repetition_or_unparseable_proxy | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| MixSFT | empty_extracted_answer | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| MixSFT | unclosed_think | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| MixSFT | orphan_think_close | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | content_ok | 4/4 | 2/4 | 1/4 | 1 | 0 | -25.0 |
| LoRA C000 (seed 29) | exact_prefix_compliance | 4/4 | 4/4 | 4/4 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | strict_if_pass | 4/4 | 2/4 | 1/4 | 1 | 0 | -25.0 |
| LoRA C000 (seed 29) | token_cap | 4/4 | 0/4 | 1/4 | 0 | 1 | +25.0 |
| LoRA C000 (seed 29) | repetition_loop | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | unparseable_proxy | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | repetition_or_unparseable_proxy | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | empty_extracted_answer | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | unclosed_think | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | orphan_think_close | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| Full C000 (seed 29) | content_ok | 4/4 | 2/4 | 2/4 | 1 | 1 | +0.0 |
| Full C000 (seed 29) | exact_prefix_compliance | 4/4 | 0/4 | 4/4 | 0 | 4 | +100.0 |
| Full C000 (seed 29) | strict_if_pass | 4/4 | 0/4 | 2/4 | 0 | 2 | +50.0 |
| Full C000 (seed 29) | token_cap | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| Full C000 (seed 29) | repetition_loop | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| Full C000 (seed 29) | unparseable_proxy | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| Full C000 (seed 29) | repetition_or_unparseable_proxy | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| Full C000 (seed 29) | empty_extracted_answer | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| Full C000 (seed 29) | unclosed_think | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |
| Full C000 (seed 29) | orphan_think_close | 4/4 | 0/4 | 0/4 | 0 | 0 | +0.0 |

The original exported raw responses, IDs, and trajectories are left unchanged. The JSON report records their paths and hashes.
