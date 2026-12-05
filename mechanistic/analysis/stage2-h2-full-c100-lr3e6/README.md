# full-C100-lr3e6-seed29

H2 head-freeze contrast. Verified eight-batch, 32-update, 256-rollout completion and local weights-only backup on NVIDIA A100-SXM4-40GB. No development accuracy or sealed evaluation was run by this cell.

## Training rollouts and fixed diagnostics

| Batch | IF empty-think / 16 | IF cap / 16 | Math cap / 16 | Tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| 0 | 16 | 0 | 15 | 37,132 | 218.74 |
| 1 | 16 | 2 | 16 | 37,036 | 218.37 |
| 2 | 14 | 0 | 16 | 36,150 | 214.42 |
| 3 | 16 | 0 | 16 | 36,746 | 201.63 |
| 4 | 16 | 1 | 15 | 36,614 | 221.46 |
| 5 | 16 | 0 | 16 | 37,245 | 212.36 |
| 6 | 16 | 1 | 16 | 38,450 | 217.36 |
| 7 | 16 | 2 | 16 | 37,531 | 218.16 |

Fixed IF position-2 closing-probability geometric mean: 0.998730 → 0.999644. This is conditional on a supplied prefix and not free-generation dev accuracy.
Gradient clipping occurred on 32/32 steps. Candidate signed log-ratio proxy is not KL.

Trainer elapsed 1803.17 seconds; pack wrapper 216 seconds. Packed weights 847,010,972 bytes; 3,075,098,624 trainable parameters.

Training trajectory is one seed. Interpret H2 only after the matched unfrozen/frozen same-backend pair both complete. Retain raw rollout and probe evidence, and use separate held-out evaluation for downstream quality.

See [complete diagnostics](summary.json) and [hashed source/receipt inventory](evidence-sha256.json).
