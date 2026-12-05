# Full Stage 1A first checkpoint and updated pricing

The controller's successful MixSFT receipt matches all four exported files. The checked [Markdown](report.md) and [JSON](report.json) summarize **one of six** queued Stage 1A jobs. The MixSFT screen is complete (16 math and 32 IF prompts). No outcome for any other full model is inferred from these results, and pilot rows were not added.

- After forced `<think>\n`, MixSFT ranked `</think>` first on 32/32 IF prompts (geometric mean probability 99.86%). On math it ranked `Okay` first on 13/16 and `嗯` on 3/16 (geometric mean `p(Okay)` 67.97%, arithmetic mean 77.73%). The 4/4 math pilot was not representative of every full-screen item.
- On math, RL-Math-to-MixSFT full-vocabulary KL averaged 0.3646 nats versus 0.0700 after renormalization on the teacher top 16. The teacher placed essentially all its mass on that support, while MixSFT averaged 0.8528 there. This is not visible in the renormalized divergence alone.
- MixSFT replay scored 32 archived IF trajectories at 16 positions each. All 32 prompt-mean close-minus-EOS margins were negative, with mean −1.721 nats and median −1.675. Their range was −4.246 to −0.279. These are averaged within trajectories, not 512 independent examples or evidence that EOS was the most likely token overall. RL-IF replay on the same full data is pending, so there is no full-screen comparative conclusion.

## Remaining Stage 1A queue

MixSFT's pilot took 84 s and its full job took 90 s. The full wall was 27.5% of the pilot-based padded estimate (327.5 s) and equivalent to 0.240 CU at 9.59 CU/hour before host overhead. The serialized pilot setup and model hashing did not scale like the number of prompts. The full calibration is only one job, so retain margin.

For each remaining model, use the larger of the observed full MixSFT wall (90 s) and its own pilot wall plus the observed MixSFT increment (6 s), then add 25% and 30 seconds for setup/handoff variability. This model is a planning proxy, not a cap, and the controller's account gate still applies. The [remaining-only queue](../../host-logs/stage1a-remaining-full-priced-queue.json) changes the admission number only. It excludes the completed MixSFT job and any job with existing controller state.

| Remaining job | Pilot wall | Padded full wall | Admission CU, rounded up |
|---|---:|---:|---:|
| RL-Math | 77 s | 142.50 s | 0.38 |
| RL-IF | 78 s | 142.50 s | 0.38 |
| Full C000 | 100 s | 162.50 s | 0.44 |
| LoRA C000 | 84 s | 142.50 s | 0.38 |
| LoRA C100 | 84 s | 142.50 s | 0.38 |
| Total | 423 s | 732.50 s | 1.96 |

No Stage 1B job was included or repriced, and no job was launched from this queue.
