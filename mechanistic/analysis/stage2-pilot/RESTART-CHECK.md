# C100 pilot versus eight-batch restart

**The overlapping prefix follows the same logged schedule, but is not bitwise reproducible.** Divergence becomes visible after the first optimizer update. This is consistent with numerical nondeterminism, not proof of its cause. No implementation change was made to the active eight-batch run, and this one training seed does not quantify across-seed variability.

The [local pilot config](../../configs/stage2-a10040-cpu/pilot-full-C100-lr1e6-seed29-b2.json) SHA-256 is e857e03215bb37a5f3958f3a8cb0f3305f04f787d66a36a816a0b127e6f5e042. The [pinned eight-batch config](../../configs/stage2-a10040-cpu/full-C100-lr1e6-seed29.json) SHA-256 is 8325070c31f539e8b3618ea6cd8adc820fe3fc6c406be7643dc20fd9a09a809c. They differ only in run ID, output directory, 2→8 batches, and 5,400→7,200 seconds of wall allowance. The trainer keeps LR at 1e-6, with no LR scheduler. Local input hashes are 59159fa3a14fd5b78ef55ccab1691bf55189ac640d0f28d0cde4ac79f4778612 for training and 1e50259d4c789cf5f3ae3bb57e6e1a9ef08f62e136808aa929457a366db2eb25 for dev. These are pinned local inputs, not a fresh runtime source re-hash.

Comparing [the exported pilot training events](../../host-logs/controller/train-pilot-full-c100-lr1e6/metadata/training.jsonl) and [the live H1 controller log](../../host-logs/stage2-h1-full-c100-controller.log):

- Initial fixed-probe per-row values matched exactly. Batch-0 rollout seed was 1000032 in both. All 32 prompt IDs, order, individual completion lengths and termination reasons matched. Math produced 32,201 tokens with 15 caps and one EOS, and IF produced 4,931 tokens with 16 EOS.
- Batch-0 allocation and reward-gap diagnostics matched exactly after excluding elapsed time and run ID. Optimizer minibatch prompt order and valid-token counts matched. All serialized per-sample step-1 diagnostics matched. Aggregate step-1 loss and gradient norm were 0.08686349 and 5.6875 in both.
- Step-2 loss and gradient norm were 0.08465878 and 8.875 in the pilot versus 0.08355963 and 8.0625 in the restart. After batch 0, mean fixed IF log p(close) was −0.00164419 in the pilot versus −0.00138635 in the restart. Mean math log p(close) was −13.94996 versus −14.02257. Equal initial forward statistics and scalar step-1 diagnostics cannot rule out differences in unlogged gradients, intermediate values or subsequent weights.
- The live log does not contain raw response token IDs. Matching rollouts above means matching logged signatures, not exact token equality. Compare the first 64 raw token sequences once H1 completes, exports its rollout JSONL, and is verified. The setup supports same-backend controlled comparisons, not bitwise reproduction.

The current local trainer (2558db35950a33c113269b10116de83e6cc71cce28fb97739983cbf3b4ae794a) and CPU optimizer (0b4becfd83bc60b7ccaa6ce37818c734df0c9a41cd96b7483952fe7925c8b941) match the [earlier runtime preflight](../../host-logs/stage2-preflight.json). The original preflight predates the known padded-probe fix. The [subsequent runtime smoke](../../host-logs/stage2-fixed-probe-smoke.json) records the corrected probe hash 16938b05e9e135a4fb57fc325dbe325e87203221dbf400fddcccb31e5d2bb1ab, which matches the current local probe module. These receipts do not independently re-hash the active H1 process. No accidental config or source drift was identified in the available evidence.

## Batch 1 follow-up

Second-batch seed 2000035 and all 32 prompt IDs/order still match. Now 11 response-length or termination signatures differ (8 IF and 3 math), after the already observed first-batch divergence. The pilot produced 32,289 math + 5,129 IF tokens, versus 31,813 math + 4,707 IF in H1. Batch elapsed was 220.76 versus 224.68 s. Step 5 loss/norm were 0.13940969/13.3125 versus 0.11787692/10.9375. Mean fixed IF log p(close) after the second batch was −0.00203292 versus −0.00226734. This confirms trajectory variation despite deterministic seed and prompt scheduling. It still does not identify the source of first-batch numerical divergence.

## Raw rollout post-export verification

Both train controller receipts succeeded and the full rollout exports contain 64 pilot and 256 H1 records. The first 64 records match exactly in batch, prompt IDs/text and order, domain, teacher, and prompt-token counts. Exact generated token comparisons follow.

| Batch | Domain | Exact token sequences | Matching length and termination |
|---|---|---:|---:|
| 0 | if | 16/16 | 16/16 |
| 0 | math | 16/16 | 16/16 |
| 1 | if | 6/16 | 8/16 |
| 1 | math | 0/16 | 13/16 |

See [raw comparison inventory and source hashes](restart-raw-comparison.json). Raw token equality where observed does not imply bitwise-equal gradients or optimization.
