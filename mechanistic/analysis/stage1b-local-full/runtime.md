# RTX 3090 local Stage 1B execution

All three full models used one local NVIDIA GeForce RTX 3090 on host cs50707-3. Each model has 32 matched pairs and 64 responses. No Colab pilot or Stage 1A records were pooled.

| Model | Wrapper seconds | New tokens by arm |
|---|---:|---|
| MixSFT | 765 | prefilled 10,810, unprefilled 11,607 |
| LoRA C000 (seed 29) | 1321 | prefilled 9,484, unprefilled 9,824 |
| Full C000 (seed 29) | 1365 | prefilled 18,149, unprefilled 19,986 |

Wrapper elapsed includes model load, generation, verification, and report export. Per-arm decode timing was not recorded. The generated-token totals exclude supplied prompt/prefix tokens.

See [paired scientific readout](report.md) and [metadata and runtime inventory](runtime-and-evidence.json).

## Interpreting the paired intervention

MixSFT and LoRA C000 already emitted the exact four-ID empty-think prefix on all 32 unprefilled examples. Both arms were 32/32 format compliant, so their content changes are not repairs of the measured format.
The implementation resets each prompt-specific CPU and CUDA seed before both arms, then uses sampling and a dynamic KV cache. The unprefilled arm traverses four sampled positions before the answer. The treated arm supplies those IDs in its initial prefill. Consequently, answer RNG stream position, the numerical prefill versus incremental path, and remaining answer-token budget can differ. This can contribute to the content deltas, but the experiment does not prove any one of these causes. The paired intervention is descriptive at one draw over 32 prompts.
A future control could compare greedy continuations from the same exact token context, or align RNG and remaining answer-token budget at the first continuation after the prefix. That was not part of this run.
The LoRA prefilled Nemotron response made of four lines of * * triggered a language-detection warning. Its scorer returned a valid constraint failure ([false,true], score 0), not an unscored item or job failure. The original warning stays in the local run log.
