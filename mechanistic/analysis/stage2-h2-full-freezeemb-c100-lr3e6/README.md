# full-freezeemb-C100-lr3e6-seed29

H2 head-freeze contrast. Verified eight-batch, 32-update, 256-rollout completion and local weights-only backup on NVIDIA A100-SXM4-40GB. No development accuracy or sealed evaluation was run by this cell.

## Training rollouts and fixed diagnostics

| Batch | IF empty-think / 16 | IF cap / 16 | Math cap / 16 | Tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| 0 | 16 | 0 | 15 | 37,132 | 212.70 |
| 1 | 16 | 3 | 15 | 37,422 | 211.50 |
| 2 | 9 | 1 | 16 | 37,038 | 213.49 |
| 3 | 16 | 1 | 16 | 37,306 | 214.53 |
| 4 | 16 | 1 | 16 | 37,657 | 216.74 |
| 5 | 16 | 1 | 16 | 36,806 | 214.97 |
| 6 | 16 | 0 | 15 | 37,007 | 205.81 |
| 7 | 16 | 1 | 16 | 36,661 | 215.60 |

Fixed IF position-2 closing-probability geometric mean: 0.998730 → 0.999678. This is conditional on a supplied prefix and not free-generation dev accuracy.
Gradient clipping occurred on 32/32 steps. Candidate signed log-ratio proxy is not KL.

Trainer elapsed 1823.87 seconds; pack wrapper 220 seconds. Packed weights 841,524,882 bytes; 2,812,430,336 trainable parameters.

Training trajectory is one seed. Interpret H2 only after the matched unfrozen/frozen same-backend pair both complete. Retain raw rollout and probe evidence, and use separate held-out evaluation for downstream quality.

See [complete diagnostics](summary.json) and [hashed source/receipt inventory](evidence-sha256.json).

Both H2 backups are now verified. The [paired trajectory comparison](../stage2-h1-h2-comparison/README.md) reports the transient decline and recovery in the frozen and unfrozen runs.
