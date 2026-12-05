# Stage 1 Full analysis

Coverage: 1/6 queued jobs with complete checked exports.

## Missing or invalid exports

- `stage1a-full-rl-math` — [Errno 2] No such file or directory: 'host-logs/controller/stage1a-full-rl-math/ledger.json'
- `stage1a-full-rl-if` — [Errno 2] No such file or directory: 'host-logs/controller/stage1a-full-rl-if/ledger.json'
- `stage1a-full-full-c000-seed29` — [Errno 2] No such file or directory: 'host-logs/controller/stage1a-full-full-c000-seed29/ledger.json'
- `stage1a-full-lora-c000-seed29` — [Errno 2] No such file or directory: 'host-logs/controller/stage1a-full-lora-c000-seed29/ledger.json'
- `stage1a-full-lora-c100-seed29` — [Errno 2] No such file or directory: 'host-logs/controller/stage1a-full-lora-c100-seed29/ledger.json'

## Position 2

Prompt means in nats after the exact open-think prefix.

| Model | Domain | Prompts | log p(close) | log p(Okay) | log p(EOS) | Entropy |
|---|---|---:|---:|---:|---:|---:|
| MixSFT | if | 32 | -0.001 | -9.748 | -8.689 | 0.015 |
| MixSFT | math | 16 | -14.128 | -0.386 | -17.167 | 0.470 |

### Teacher-to-target KL

Full-vocabulary KL and teacher-top-16 renormalized KL are distinct. The masses show how much of each original distribution lies on the teacher's selected support.

| Target | Domain | Teacher | Prompts | Full KL (nats) | Renormalized top-16 KL (nats) | Teacher mass | Target mass |
|---|---|---|---:|---:|---:|---:|---:|
| MixSFT | if | RL-IF | 32 | 0.0102 | 0.0066 | 0.9976 | 0.9995 |
| MixSFT | if | RL-Math | 32 | 0.0006 | 0.0004 | 0.9997 | 0.9996 |
| MixSFT | math | RL-IF | 16 | 0.0165 | 0.0166 | 0.9972 | 0.9975 |
| MixSFT | math | RL-Math | 16 | 0.3646 | 0.0700 | 1.0000 | 0.8528 |

## Archived unclosed-think replay

Margin is log p(close) minus log p(EOS). Negative values favor EOS over close, not necessarily over every token. Each prompt contributes one mean over its sampled positions. Positions are repeated observations within trajectories, not independent examples. This replay does not establish the teacher's training distribution.

| Model | Prompts | Positions | Mean prompt margin (nats) | Median prompt margin (nats) | Mean favors EOS (prompts) |
|---|---:|---:|---:|---:|---:|
| MixSFT | 32 | 512 | -1.721 | -1.675 | 32/32 |

Per-prompt margin and endpoint summaries are in the JSON report.

The original exported raw responses, IDs, and trajectories are left unchanged. The JSON report records their paths and hashes.
