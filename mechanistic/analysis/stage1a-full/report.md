# Stage 1 Full analysis

Coverage: 6/6 queued jobs with complete checked exports.

## Position 2

Prompt means in nats after the exact open-think prefix.

| Model | Domain | Prompts | log p(close) | log p(Okay) | log p(EOS) | Entropy |
|---|---|---:|---:|---:|---:|---:|
| MixSFT | if | 32 | -0.001 | -9.748 | -8.689 | 0.015 |
| MixSFT | math | 16 | -14.128 | -0.386 | -17.167 | 0.470 |
| RL-Math | if | 32 | -0.002 | -9.224 | -9.365 | 0.015 |
| RL-Math | math | 16 | -19.576 | -0.006 | -26.850 | 0.035 |
| RL-IF | if | 32 | -0.005 | -9.626 | -9.403 | 0.055 |
| RL-IF | math | 16 | -14.757 | -0.264 | -18.194 | 0.472 |
| Full C000 (seed 29) | if | 32 | -21.209 | -20.301 | -26.266 | 0.322 |
| Full C000 (seed 29) | math | 16 | -33.567 | -23.881 | -36.626 | 0.000 |
| LoRA C000 (seed 29) | if | 32 | -0.001 | -9.870 | -8.947 | 0.017 |
| LoRA C000 (seed 29) | math | 16 | -15.414 | -0.063 | -19.051 | 0.245 |
| LoRA C100 (seed 29) | if | 32 | -0.002 | -9.531 | -8.988 | 0.022 |
| LoRA C100 (seed 29) | math | 16 | -15.379 | -0.082 | -18.926 | 0.321 |

### Teacher-to-target KL

Full-vocabulary KL and teacher-top-16 renormalized KL are distinct. The masses show how much of each original distribution lies on the teacher's selected support.

| Target | Domain | Teacher | Prompts | Full KL (nats) | Renormalized top-16 KL (nats) | Teacher mass | Target mass |
|---|---|---|---:|---:|---:|---:|---:|
| MixSFT | if | RL-IF | 32 | 0.0102 | 0.0066 | 0.9976 | 0.9995 |
| MixSFT | if | RL-Math | 32 | 0.0006 | 0.0004 | 0.9997 | 0.9996 |
| MixSFT | math | RL-IF | 16 | 0.0165 | 0.0166 | 0.9972 | 0.9975 |
| MixSFT | math | RL-Math | 16 | 0.3646 | 0.0700 | 1.0000 | 0.8528 |
| RL-Math | if | RL-IF | 32 | 0.0120 | 0.0076 | 0.9976 | 0.9996 |
| RL-Math | if | RL-Math | 32 | 0.0000 | 0.0000 | 0.9997 | 0.9997 |
| RL-Math | math | RL-IF | 16 | 3.1474 | 3.1464 | 0.9972 | 1.0000 |
| RL-Math | math | RL-Math | 16 | 0.0000 | 0.0000 | 1.0000 | 1.0000 |
| RL-IF | if | RL-IF | 32 | 0.0000 | 0.0000 | 0.9976 | 0.9976 |
| RL-IF | if | RL-Math | 32 | 0.0047 | 0.0026 | 0.9997 | 0.9971 |
| RL-IF | math | RL-IF | 16 | 0.0000 | 0.0000 | 0.9972 | 0.9972 |
| RL-IF | math | RL-Math | 16 | 0.2436 | 0.0596 | 1.0000 | 0.8842 |
| Full C000 (seed 29) | if | RL-IF | 32 | 21.1770 | 3.2669 | 0.9976 | 0.0001 |
| Full C000 (seed 29) | if | RL-Math | 32 | 21.1967 | 3.5013 | 0.9997 | 0.0000 |
| Full C000 (seed 29) | math | RL-IF | 16 | 26.0436 | 7.3478 | 0.9972 | 0.0000 |
| Full C000 (seed 29) | math | RL-Math | 16 | 23.8542 | 6.2314 | 1.0000 | 0.0000 |
| LoRA C000 (seed 29) | if | RL-IF | 32 | 0.0061 | 0.0038 | 0.9976 | 0.9994 |
| LoRA C000 (seed 29) | if | RL-Math | 32 | 0.0014 | 0.0012 | 0.9997 | 0.9994 |
| LoRA C000 (seed 29) | math | RL-IF | 16 | 0.4147 | 0.4183 | 0.9972 | 0.9994 |
| LoRA C000 (seed 29) | math | RL-Math | 16 | 0.0434 | 0.0406 | 1.0000 | 0.9971 |
| LoRA C100 (seed 29) | if | RL-IF | 32 | 0.0041 | 0.0026 | 0.9976 | 0.9991 |
| LoRA C100 (seed 29) | if | RL-Math | 32 | 0.0017 | 0.0012 | 0.9997 | 0.9991 |
| LoRA C100 (seed 29) | math | RL-IF | 16 | 0.1952 | 0.1976 | 0.9972 | 0.9983 |
| LoRA C100 (seed 29) | math | RL-Math | 16 | 0.0627 | 0.0457 | 1.0000 | 0.9837 |

## Archived unclosed-think replay

Margin is log p(close) minus log p(EOS). Negative values favor EOS over close, not necessarily over every token. Each prompt contributes one mean over its sampled positions. Positions are repeated observations within trajectories, not independent examples. This replay does not establish the teacher's training distribution.

| Model | Prompts | Positions | Mean prompt margin (nats) | Median prompt margin (nats) | Mean favors EOS (prompts) |
|---|---:|---:|---:|---:|---:|
| MixSFT | 32 | 512 | -1.721 | -1.675 | 32/32 |
| RL-IF | 32 | 512 | -1.657 | -1.624 | 32/32 |

Matched RL-IF minus MixSFT margin across 32 prompts: +0.063 nats on average.

Per-prompt margin and endpoint summaries are in the JSON report.

The original exported raw responses, IDs, and trajectories are left unchanged. The JSON report records their paths and hashes.
