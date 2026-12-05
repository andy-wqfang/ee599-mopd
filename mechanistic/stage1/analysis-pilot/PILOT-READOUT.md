# Completed Stage 1 pilot readout

All 9 pilot jobs reached a successful controller receipt and all listed metadata files were checked. This is the 4 math + 4 IF pilot, not a full-screen result. See [aggregate report](report.md) and [machine-readable report](report.json). The latter links the raw responses, position-2 logits and replay records by path and SHA-256.

## Forced position 2 and natural generation are different contexts

With the exact open-think prefix forced, MixSFT, both teachers, and both LoRA checkpoints each ranked `</think>` first on 4/4 IF prompts and `Okay` first on 4/4 math prompts. Full C000 instead ranked token 104694 first on all four math prompts and three IF prompts. Its math probabilities for this token were at least 99.99990%, and the three IF probabilities were 99.876%, 99.99994%, and 99.858%. The other IF prompt led with `See` (53.33%) and `View` (32.34%).

Token 104694 is a byte-level token (`Ġé¦`, bytes `20 e9 a6`) whose incomplete UTF-8 sequence renders as a space and replacement glyph in isolation. This is not evidence that the fully decoded response contains that literal glyph. The near-zero probabilities of the three tracked control transitions on Full C000 reflect mass displaced to other tokens, not flat uncertainty. Its mean RL-IF-to-target full KL was 19.667 nats on IF and 23.654 on math, compared with 2.067 and 6.087 for the renormalized top-16 KL. Full C000 retained only `2.59e-7` and `6.28e-8` mean probability mass on the teacher's support on those two domains, respectively.

In the paired IF generation diagnostic, unprefilled Full C000 began with the distinct raw tokens ` Like`, `.GroupLayout`, `like`, and `Like`, without `<think>`. No unprefilled response began with token 104694. The position-2 probe describes a forced context this model did not enter at the start of these four free generations.

## Archived Full C100 replay

Each model scored the same four archived unclosed-think trajectories at 16 positions per prompt. Mean prompt-level close-minus-EOS was −2.227 nats for MixSFT and −2.008 for RL-IF. All four prompt means were negative in both models. The paired RL-IF minus MixSFT difference was +0.219 nats on average, with two positive and two negative prompt differences. This small pilot shows EOS favored over closing think on those observed prefixes in both models, not a stronger RL-IF-specific preference. It neither establishes EOS as the top token nor reveals the teacher training distribution. Terminal archived EOS, when present, is included in the position sample by design, and within-prompt positions are not independent.

## Exact prefix injection and IF content

All comparisons are paired on four prompts, with a shared per-prompt seed and generation budget. Prefix compliance counts an injected prefix as compliant. Content scores use the pinned checker and do not establish open-ended semantic quality.

| Model | Content pass, unprefilled → prefilled | Prefix compliance | Strict IF pass | Token caps | Repetition / unparseable proxy |
|---|---:|---:|---:|---:|---:|
| MixSFT | 2/4 → 2/4 | 4/4 → 4/4 | 2/4 → 2/4 | 0 → 0 | 0 → 0 |
| LoRA C000 | 2/4 → 1/4 | 4/4 → 4/4 | 2/4 → 1/4 | 0 → 1 | 0 → 0 |
| Full C000 | 2/4 → 2/4 | 0/4 → 4/4 | 0/4 → 2/4 | 0 → 0 | 0 → 0 |

Full C000 had one content gain and one content loss, so the pilot shows a strict-format gain without a net content gain. MixSFT retained the same two passing prompts. LoRA C000 lost one formerly passing prompt and gained none. Its capped prefilled generation used 1,024 tokens versus 190 unprefilled on the same prompt. No sample in any arm triggered either repetition or the unparseable proxy.

## Full-screen pricing input (not measured full-screen cost)

The Colab A100-SXM4-40GB account rate observed during the pilot was 9.59 CU/hour. Child wall is controller-reported remote elapsed time and includes setup, generation/scoring or logit work, and final output writes. It excludes the host's subsequent artifact transfer. The three paired jobs produced:

| Stage 1B pilot model | Child wall (s) | Unprefilled generated tokens | Prefilled generated tokens | Planned full child + contingency (s) | Planned CU |
|---|---:|---:|---:|---:|---:|
| MixSFT | 76 | 734 | 281 | 790 | 2.10 |
| LoRA C000 | 148 | 275 | 1,103 | 1,510 | 4.02 |
| Full C000 | 113 | 799 | 791 | 1,160 | 3.09 |
| Total | 337 | 1,808 | 2,175 | 3,460 | 9.22 |

Generated-token counts include terminal EOS and exclude injected prefix tokens. A conservative planning proxy scales the entire Stage 1B child wall eightfold for 32 vs. four pairs, adds 25%, then 30 seconds per job for hash/receipt/transfer variability. It deliberately scales fixed setup as well. It is not a ceiling. Capped-tail prevalence and runtime transfer retries can exceed pilot scaling.

For Stage 1A the last heartbeat before model-load logs showed 61–62 seconds across all pilot jobs, consistent with substantial fixed setup and file hashing before inference. Use that elapsed time as an approximate fixed startup floor, then inflate the remaining wall sixfold for 48 vs. eight measurement prompts, or eightfold for the two replay models (32 vs. four replay prompts). This conservatively scales even model-load work that occurs after that heartbeat. The projection again adds 25% and 30 seconds per job. Round job CU requests up for controller admission.

| Stage 1A pilot model | Child wall (s) | Startup floor (s) | Planned full seconds | Planned CU |
|---|---:|---:|---:|---:|
| MixSFT | 84 | 62 | 327.50 | 0.87 |
| RL-Math | 77 | 61 | 226.25 | 0.60 |
| RL-IF | 78 | 62 | 267.50 | 0.71 |
| Full C000 | 100 | 61 | 398.75 | 1.06 |
| LoRA C000 | 84 | 61 | 278.75 | 0.74 |
| LoRA C100 | 84 | 61 | 278.75 | 0.74 |
| Total | 507 | 368 | 1,777.50 | 4.74 |

Planning estimate for both full queues is about **13.95 CU**. Reprice after the first completed full job in each subphase using actual child elapsed time, token counts, account rate, and handoff overhead. This estimate does not include the setup/pilot already spent or future training.
