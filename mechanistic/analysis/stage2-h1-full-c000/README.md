# full-C000-lr1e6-seed29

H1 unbalanced low-LR control. Verified eight-batch, 32-update, 256-rollout completion and local weights-only backup on NVIDIA A100-SXM4-40GB. No development accuracy or sealed evaluation was run by this cell.

## Training rollouts and fixed diagnostics

| Batch | IF empty-think / 16 | IF cap / 16 | Math cap / 16 | Tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| 0 | 16 | 0 | 15 | 37,132 | 225.83 |
| 1 | 16 | 2 | 15 | 37,410 | 227.51 |
| 2 | 16 | 1 | 16 | 37,621 | 228.01 |
| 3 | 16 | 1 | 16 | 38,706 | 229.64 |
| 4 | 15 | 0 | 16 | 38,041 | 224.74 |
| 5 | 16 | 0 | 16 | 35,806 | 215.13 |
| 6 | 16 | 1 | 16 | 38,454 | 228.88 |
| 7 | 16 | 3 | 16 | 38,012 | 230.54 |

Fixed IF position-2 closing-probability geometric mean: 0.998730 → 0.951040. This is conditional on a supplied prefix and not free-generation dev accuracy.
Gradient clipping occurred on 26/32 steps. Candidate signed log-ratio proxy is not KL.

Trainer elapsed 1888.85 seconds; pack wrapper 186 seconds. Packed weights 519,663,318 bytes; 3,075,098,624 trainable parameters.

Training trajectory is one seed. Interpret H2 only after the matched unfrozen/frozen same-backend pair both complete. Retain raw rollout and probe evidence, and use separate held-out evaluation for downstream quality.

See [complete diagnostics](summary.json) and [hashed source/receipt inventory](evidence-sha256.json).
