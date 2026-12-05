# Stage 2 resource pilot on A100 40 GiB

The CPU-offloaded full-weight pilot completed **2 batches, 8 optimizer steps and 64 rollouts** at LR 1e-6. The final weights-only export was round-trip verified remotely and its compressed copy verified locally. **No new eight-batch scientific cell has completed.** This is not a development score, a sealed evaluation, or an exact-resume checkpoint.

The run used the A100-SXM4-40GB with 39.49 GiB CUDA-visible VRAM and 83.5 GiB host RAM, BF16 resident student and gradients, FP32 MasterAdamW state on CPU, and one frozen teacher at a time. The first launch failed in a padded diagnostic before any rollout or update. The retry preserved training attention policy, scoped padding-compatible SDPA to fixed probes, and passed the separate [kernel smoke](../../host-logs/stage2-fixed-probe-smoke.json).

## Measured timing and memory

| Stage | Seconds | Notes |
|---|---:|---|
| Trainer startup through batch 0 start | 38.58 | Includes model setup and initial fixed probe |
| Batch 0 | 221.20 | 37,132 generated tokens, 4 updates |
| Batch 1 | 220.76 | 37,418 generated tokens, 4 updates |
| Export, digest, and commit | 41.23 | HF shard write was 19.97 s within this interval |
| Total trainer | 521.77 | Remote wrapper reported 530 s |
| Train-to-pack handoff | About 66 | Receipt reconciliation, metadata and invocation overhead |
| Delta pack and verified round trip | 143 | Separate pack wrapper elapsed, 7 files verified |
| Pack exit to verified local backup | 30.26 | Observed window for 265,874,269 bytes, not isolated network latency |

Generation was the bottleneck. Math generation took 100.43 and 101.64 s, IF generation 47.64 and 51.43 s. Optimizer minibatches took 61.93 and 56.52 s total per batch. The first step, which initializes CPU master state, took 20.10 s. Later steps took 13.83–14.31 s each. Student and teacher scoring totaled 5.89 and 5.64 s, excluding transfers. Fixed teacher caches took 0.91 s IF and 0.18 s math. Student fixed probes at initialization and after each batch took 0.583, 0.623 and 0.608 s.

Peak CUDA usage was **12.89 GiB allocated / 13.56 GiB reserved**. The job cgroup lifetime peak rose from 54.25 GiB at the first sample to **77.19 GiB of an 81.42 GiB limit**. That peak includes file cache, so it is not optimizer RAM. Highest sampled anonymous memory was 36.88 GiB. Cgroup max, OOM and OOM-kill counters stayed at zero, including after export. Remaining cgroup headroom was much tighter than CUDA headroom.

The historical 48 GiB Radeon gfx1100 CPU-optimizer Full C100 cell used 2,647 s for 8 batches with 312,907 generated tokens, peaking at 12.94 GiB allocated during optimization and 15.22 GiB reserved over all phases. Its backend, higher learning rate and response trajectories differ. This is resource feasibility context, not a matched speedup comparison. The current 40 GiB A100 cannot hold the full model and all GPU FP32 states together even before gradients, for which the modeled floor is 40.10 GiB.

## Early diagnostic evidence

- All 32 observed IF rollouts began with token IDs [128002, 198, 128003], matching the empty-think prefix. Math hit the cap on 29/32 rollouts and IF hit it on 2/32. Raw text and token IDs are retained for every rollout.
- Geometric-mean fixed IF position-2 probability of closing think was **99.872965%, 99.835716%, and 99.796915%** at initialization, after batch 0, and after batch 1. These are exponentiated means of log-probabilities, not sampled closure frequencies. Fixed IF top-16-plus-tail teacher-to-student coarsened KL fell from 0.0165 to 0.0131 nats, while math fell from 0.4064 to 0.2245 nats. These are not old-to-new policy KL.
- Step-2 sample-mean clip fractions were 0.2253 math and 0.2289 IF. Signed candidate-log-ratio-sum proxies were −0.0213 math and +0.6575 IF. At step 8, clip fractions reached 0.3101 and 0.4007, mean IF signed proxy +3.7198 and an individual IF sample +7.4802. All eight gradient norms were clipped. Two batches without IF position-2 collapse do not establish that lower LR solves long-run instability.

## Pricing a complete cell

At 9.59 CU/h, 38.58 s startup + 8 × 221.20 s slower observed batch + 41.23 s export gives **1,849.42 s, or 30.82 min and 4.93 raw CU** before orchestration, pack and backup.

| Additional term | Seconds | Evidence |
|---|---:|---|
| Wrapper outside trainer | 8.23 | Pilot wrapper versus trainer elapsed |
| Between-job metadata and handoff | 66.22 | Observed trainer wrapper exit to pack start |
| Pack/verify | 143 | Measured CPU pack wrapper. Recheck larger deltas. |
| Larger local backup allowance | 165 | Unmeasured planning allowance. Pilot's 265.9 MB took a 30.26 s pack-exit-to-backup window. Conservatively scale toward the historical ~1.4 GB delta and reprice from actual bytes. |

Total planning case is **about 37.2 min, 5.95 raw CU, or 7.44 CU with 25% margin**. Rounding separate queue and overhead items gives about 7.45 CU. This is not a hard wall bound. The observed two-batch pilot allocation window through verified local backup was about 12.8 minutes and 2.05 CU at the quoted rate, not a provider debit reconciliation.

The grid has seven full-weight cells and three LoRA cells. Seven reference-price full-weight cells alone would exceed the 40 CU training/dev envelope, before LoRA or dev. From the roughly 91.6 CU account estimate observed during pack, protecting 50 CU and reserving the 1.96 CU remaining Stage 1A estimate and 6 CU decoder-timing ceiling leaves about 33.6 CU before dev evaluation if Stage 1B runs locally. Four reference-price full cells fit arithmetically, leaving only about 3.8 CU for further work. Five do not fit under that scenario. LoRA and reward-refresh costs were not measured here.

Price the two H1 full cells first and measure decoder throughput before committing the H2 pair or LoRA comparator. Recheck actual balance, archive bytes, memory and dev cost between cells. Local Stage 1B saves cloud spend only if the complete matched cohort actually runs locally. Keep the sealed set untouched until completed dev ranking, finalist freeze, and a separate budget check.

## Evidence

- [Retry controller log](../../host-logs/stage2-pilot-retry-controller.log), [training events](../../host-logs/controller/train-pilot-full-c100-lr1e6/metadata/training.jsonl), [64 raw rollout texts and token sequences](../../host-logs/controller/train-pilot-full-c100-lr1e6/metadata/rollouts.jsonl), [fixed probe manifest](../../host-logs/controller/train-pilot-full-c100-lr1e6/metadata/fixed_probe_manifest.json), and [supervisor samples](../../host-logs/controller/train-pilot-full-c100-lr1e6/metadata/supervisor.jsonl).
- [Pack receipt](../../host-logs/controller/pack-pilot-full-c100-lr1e6/metadata/final-eval-archive.json), [verified local backup receipt](../../checkpoints/pilot-full-C100-lr1e6-seed29-b2/final-eval-download.json), and [independently computed hashes](evidence-sha256.json). Archive SHA-256 is 5ca4ed267709d0bc57314d161c26e4fb6e4455cd3372921418ed555e380d274c. Pack receipt SHA-256 is ba644064834e5a4df3f0b881326d1988ed1fd1eec574bcec71f8f9ed4c7e0919.
- Retain training, raw rollouts, fixed probe manifest, and receipts separately from the weights archive. The controller's aggregate metadata allowance is 9.9 MB. Retrieve any omitted file directly before accepting a full cell's evidence.
