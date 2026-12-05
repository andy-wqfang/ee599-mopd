# First complete eight-batch H1 cell — Full C100 1e-6, seed 29

**Verified training and local checkpoint backup.** The A100 run completed **8 batches, 32 optimizer steps, and 256 raw training rollouts**, 128 per domain. The verified evaluation delta is **455,498,125 bytes**, SHA-256 `889fda6876ee15fb20583400aee97030c4f6968a28ec9cd419b7ecf742da17a5`. It contains weights, not exact-resume state. The end-to-end backup was verified at 2026-12-05T10:18:00.733412+00:00. No dev accuracy or sealed-test result is claimed.

[Machine summary](summary.json) · [Evidence inventory](evidence-sha256.json) · [End-to-end receipt](../../host-logs/stage2-h1-full-c100-end-to-end.json) · [Download receipt](../../checkpoints/full-C100-lr1e6-seed29/final-eval-download.json) · [Restart check](../stage2-pilot/RESTART-CHECK.md)

## Prefix and length behavior during training

The IF count is an exact match to the first three generated token IDs `[128002, 198, 128003]`. It counts the opening transition only, not complete protocol compliance, grading, or an independent test. Raw EOS and token-cap counts use the trainer termination field.

| Batch | IF starts with empty think | IF EOS / cap | Math EOS / cap | Generated tokens | Trainer batch wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 16/16 | 16 / 0 | 1 / 15 | 37,132 | 224.8 s |
| 1 | 16/16 | 14 / 2 | 3 / 13 | 36,520 | 224.7 s |
| 2 | 16/16 | 15 / 1 | 2 / 14 | 37,361 | 225.7 s |
| 3 | 16/16 | 15 / 1 | 1 / 15 | 38,219 | 228.5 s |
| 4 | 15/16 | 15 / 1 | 0 / 16 | 37,590 | 228.7 s |
| 5 | 16/16 | 16 / 0 | 0 / 16 | 36,111 | 222.5 s |
| 6 | 16/16 | 15 / 1 | 0 / 16 | 38,187 | 226.0 s |
| 7 | 16/16 | 14 / 2 | 0 / 16 | 37,008 | 224.7 s |
| Total | 127/128 | 120 / 8 | 7 / 121 | 298,128 | 1805.6 s |

Not all observed IF training rollouts began with the expected prefix. The mismatches are shown by batch.

## Fixed diagnostic on separate development prompts

The same 16 IF and 16 math development contexts were probed at initialization and after every batch. These are logit-only measurements under a fixed supplied prefix, not free-generation dev results. Geometric mean p(close) is exp(mean log p), not an argmax rate or counts of generated closures. The two KL columns are teacher-to-student, one renormalized on top-16 and one with the omitted mass as a residual bucket. **Neither is full-vocabulary KL or old-to-new policy KL.**

| Boundary | Fixed IF p(close), geometric mean | Prompt min–max | p(close) > 0.5 | IF renormalized top-16 KL | IF top-16+tail KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 99.872965% | 99.302412%–99.976390% | 16/16 | 0.01414 | 0.01649 |
| After batch 0 | 99.861462% | 99.214937%–99.976831% | 16/16 | 0.01277 | 0.01495 |
| After batch 1 | 99.773523% | 98.543615%–99.974901% | 16/16 | 0.01046 | 0.01208 |
| After batch 2 | 99.508561% | 96.008047%–99.962034% | 16/16 | 0.00800 | 0.00878 |
| After batch 3 | 98.909404% | 92.472014%–99.946837% | 16/16 | 0.00893 | 0.00919 |
| After batch 4 | 98.192937% | 90.409135%–99.940931% | 16/16 | 0.01236 | 0.01252 |
| After batch 5 | 99.158132% | 96.396439%–99.941145% | 16/16 | 0.00531 | 0.00548 |
| After batch 6 | 99.531329% | 98.040913%–99.947885% | 16/16 | 0.00350 | 0.00380 |
| After batch 7 | 99.692004% | 98.954261%–99.957913% | 16/16 | 0.00450 | 0.00512 |

Fixed IF geometric-mean p(close) moved from 99.872965% to 99.692004%, reaching a low of 98.192937% at boundary 4. See the machine summary for paired math probe values. The minimum and maximum are observed fixed-prompt values, not confidence bounds. Above 0.5 guarantees argmax but below 0.5 does not rule it out. The monitored contexts overlap the planned dev selection split and should be disclosed.

## Step-2 prediction and subsequent drift

Clip and signed proxy values average the four optimizer samples in each domain at that step. The signed candidate-log-ratio-sum statistic can cancel across samples. It is not a KL divergence. The sample maximum below reports the largest absolute proxy without cancellation.

| Step | Math mean clip | IF mean clip | Math mean signed proxy | IF mean signed proxy | Math / IF max abs sample proxy | Gradient norm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.000 | 0.000 | +0.000 | +0.000 | 0.000 / 0.000 | 5.688 |
| 2 | 0.230 | 0.217 | -0.092 | +0.065 | 0.162 / 1.184 | 8.062 |
| 4 | 0.227 | 0.184 | -0.065 | +0.132 | 0.202 / 0.194 | 6.562 |
| 8 | 0.319 | 0.451 | -0.826 | +5.018 | 0.971 / 9.053 | 6.312 |
| 12 | 0.367 | 0.399 | -1.369 | +5.456 | 1.506 / 11.739 | 1.641 |
| 16 | 0.392 | 0.263 | -1.510 | +3.703 | 1.928 / 7.908 | 3.984 |
| 20 | 0.515 | 0.239 | -2.668 | +0.939 | 3.261 / 1.915 | 2.266 |
| 24 | 0.537 | 0.277 | -2.886 | +0.066 | 3.462 / 0.797 | 11.188 |
| 28 | 0.510 | 0.481 | -2.607 | -3.551 | 3.256 / 7.859 | 2.188 |
| 32 | 0.490 | 0.475 | -2.453 | -2.959 | 2.814 / 5.073 | 3.594 |

At Step 2 the logged mean clip was inside the predicted 0.15–0.25 band, and the signed proxy was within both domain-mean bounds for |mean| < 1. These are the prespecified early diagnostics only. The H1 requirements of ≥30/32 and ≥120/128 **generated dev** prefix compliance and restored math/IF content accuracy remain untested. A stable early step does not establish full-run stability.

- MATH after Step 2 — mean clip above 0.25 on 21/30 steps, |mean proxy| ≥ 1 on 12/30; peak mean clip 0.537 at step 24; largest-magnitude domain mean signed proxy -2.886 at step 24; largest abs sample proxy 3.462 at step 24. At least one sample ratio reached the exp(20) clamp on 0/32 steps overall.
- IF after Step 2 — mean clip above 0.25 on 10/30 steps, |mean proxy| ≥ 1 on 11/30; peak mean clip 0.481 at step 28; largest-magnitude domain mean signed proxy +5.456 at step 12; largest abs sample proxy 11.739 at step 12. At least one sample ratio reached the exp(20) clamp on 0/32 steps overall.

Gradients triggered clipping on **32/32** updates; maximum logged pre-clip norm 11.188.

## Resource and backup measurements

| Measurement | Observed |
| --- | ---: |
| Trainer wall | 1885.69 s |
| Training wrapper elapsed | 1891 s |
| Train wrapper finish to pack wrapper start | 48.34 s |
| Pack wrapper including round-trip verification | 174 s |
| Pack wrapper finish to verified local file | 90.54 s |
| Training wrapper start to backup verification | 2203.88 s (36.73 min) |
| Math / IF generation phase wall sums | 821.20 / 403.88 s |
| Optimizer minibatch phase wall sum | 491.35 s |
| CUDA phase peak allocated / reserved | 12.94 / 13.94 GiB |
| Packed checkpoint bytes / verified reconstructed files | 455,498,125 / 7 |
| Cgroup lifetime peak / limit, including file cache | 77.72 / 81.42 GiB |
| Highest sampled cgroup anonymous memory | 41.88 GiB |
| Cgroup max / OOM / OOM-kill counter increases | 0 / 0 / 0 |

These wall and memory numbers describe this cell, not a guarantee of cost or fit for another cell. At 9.59 CU/h, that end-to-end window corresponds to approximately 5.87 CU of allocation time, not a provider debit reconciliation and excluding earlier setup or later idle time. The backup window includes controller and transfer operations, not isolated network time. The mapped cgroup peak is a lifetime counter and includes page cache, not optimizer-only RAM. Do not use full-weight timing as a LoRA price or assume LoRA is faster in end-to-end wall time. Historical local RTX 3090 LoRA timings used different hardware/settings; measure a like-for-like A100 LoRA batch, including generation and backup, before pricing the remaining grid.

## Reproducibility and limits

The [restart check](../stage2-pilot/RESTART-CHECK.md) records matching initial probe values, the same batch seeds and prompt schedule, and matching logged Step-1 diagnostics. Diagnostics diverged after the first optimizer update. These observations show non-bitwise reproducibility, not its cause. This final export additionally establishes token-level agreement below for the overlapping first two batches without exposing raw IDs or text.

| Batch | Domain | Exact pilot/restart token sequences | Length or finish mismatches |
| --- | --- | ---: | ---: |
| 0 | math | 16/16 | 0/16 |
| 0 | if | 16/16 | 0/16 |
| 1 | math | 0/16 | 3/16 |
| 1 | if | 6/16 | 8/16 |

This is one seed and one completed C100 cell. The historical full C100 1e-5 run was trained on ROCm, so that comparison cannot isolate an LR effect. The planned matched same-backend C000 at 1e-6 tests balancing at low LR; a later same-backend C100 3e-6 cell would supply a local LR contrast. These observations cover eight batches, not later or across-seed behavior. Training-prefix counts do not show recovery of downstream content accuracy. The sealed test remains untouched.

Training trajectory figure · [SVG](training-trajectory.svg)
