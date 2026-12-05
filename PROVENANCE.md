# Colab experiment provenance

This is a single-GPU, two-domain adaptation of Open-MOPD. The seed-29
comparisons measure routed math/IF distillation with and without token-share
balancing. They are not a reproduction of the published three-domain benchmark.

## Configuration and model identities

The four scientific templates preserve the corresponding seed-29 Study 1b
run settings. The full templates are based on the prior full C000/C100 run
configurations. The LoRA templates are based on the matching seed-29 CUDA
follow-up. All use the same training data, seed, models, prompt and response
caps, batch schedule, learning rate, and sampling settings. Each arm has eight
rollout batches of 32 prompts, with four optimizer minibatch updates per
rollout for 32 total optimizer updates. Each rollout and optimizer minibatch
has equal prompt counts across math and IF.

The earlier full C100 weights were not transferred before the remote Radeon
volume was decommissioned. Its historical screen was decoded on Radeon,
whereas LoRA C100 was decoded on CUDA. A new Colab run is a rerun, not a
recovery of those historical weights.

| Conditions | Updated parameters | Optimizer placement |
| --- | --- | --- |
| full-C000 / full-C100 | Full model | CPU FP32 master weights and moments |
| lora-C000 / lora-C100 | Rank-16 LoRA adapters | GPU |

C000 leaves token-share balancing off. C100 turns it on. Gap following, reward
refresh, and peer conditioning are off in all four conditions. Portability
changes are limited to runtime paths, wall-clock budgets, and rollover
checkpoint settings. The smoke template deliberately uses one rollout, one
optimizer update, two prompts, and a 32-token per-response cap. Its scores
are not comparable to the scientific arms.

The student is SmolLM3-3B-MixSFT and the frozen teachers are
SmolLM3-3B-RL-Math and SmolLM3-3B-RL-IF. The exact Hugging Face repositories,
immutable revisions, and file sizes and SHA-256 digests for weight, tokenizer, and configuration
files are in [the model lock](configs/model-lock.json). Models are fetched into an
external runtime directory and no weights are committed here.

## Data and scoring

The packaged data is unchanged from the original deterministic selection of
the math/IF rows of Open-MOPD Data's `rl_prompt_mix/train.parquet` at revision
`9e897efe3257599d4300e2d5ee865a1cc714af87`. The exact source and output byte
counts, row counts, and digests are in [the data manifest](data/manifest.json).
The source dataset card identifies OpenR1-Math, OpenCodeReasoning,
Instruction-Nemotron, and public benchmarks as upstream sources. Follow
their applicable terms before redistributing the data. [Pinned source dataset card](https://huggingface.co/datasets/BytedTsinghua-SIA/Open-MOPD-Data/blob/9e897efe3257599d4300e2d5ee865a1cc714af87/README.md)

| Packaged file | Math | IF | Role |
| --- | ---: | ---: | --- |
| train.jsonl | 512 | 512 | Training only |
| screen.jsonl | 16 | 32 | Matched seed-29 development comparison |
| dev.jsonl | 128 | 128 | Optional broader development evaluation |

The screen is a subset of the broader development set, so these evaluations
are not independent. Neither contains training IDs. Original decontamination
was exact normalized-text matching, not semantic paraphrase detection.
The final held-out benchmark sets are neither packaged nor needed to run the
Colab workflow.

For the historical development screen, evaluation used one draw per prompt,
seed 1701, math/IF batch caps 16/64, output caps 8192/1024, temperature
0.6/1.0, top-p 0.95, top-k 20, a 4096-token prompt cap, stop token 128012,
and the student tokenizer/chat template with thinking and
`restore-template-think-prefix`. Batch changes or different GPU/kernel
combinations can alter sampled outputs even when the seed is fixed.
Unscorable checker results are reported separately, not counted as wrong.

Verifier setup fetches just the required files from Open-MOPD at
`4809a96cf85a869106ff0ff3f37d0a51e12010ae` and IFBench at
`488918665d53f867fa908a293769ec6e71e74aec`. The latter sparse working
checkout excludes benchmark data. The setup runs synthetic pass/fail
fixtures for Math-Verify, AIME, Nemotron IF, IFEval and IFBench and reports the
installed package versions and NLTK archive digests. The Open-MOPD
checkers and IFBench code retain their upstream attribution.
[Open-MOPD source](https://github.com/BytedTsinghua-SIA/Open-MOPD/tree/4809a96cf85a869106ff0ff3f37d0a51e12010ae), [IFBench source](https://github.com/allenai/IFBench/tree/488918665d53f867fa908a293769ec6e71e74aec)

The Python pins follow the historical runtime except for the Hugging Face
download client. Hub 1.33.0 is compatible with the Colab image's preinstalled
`datasets` 4.8.5, which requires Hub below 2.0. The model revisions and
file digests are unchanged. Torch is intentionally left to the CUDA-enabled
Colab image, and the CUDA/torch version used in Colab should be recorded with
each run. Model SHA checks detect corrupted or misidentified artifacts, not
numerical equivalence across GPUs.
