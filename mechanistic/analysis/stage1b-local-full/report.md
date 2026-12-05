# Stage 1 Full analysis

Coverage: 3/3 queued jobs with complete checked exports.

## Paired IF prefix-prefill

Delta is prefilled minus unprefilled in percentage points. Protocol compliance includes the injected prefix. Repetition and unparseable flags are diagnostic, not official grading.

| Model | Metric | Scored / expected pairs | Unprefilled | Prefilled | Control only | Treatment only | Delta (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| MixSFT | content_ok | 32/32 | 9/32 | 10/32 | 1 | 2 | +3.1 |
| MixSFT | exact_prefix_compliance | 32/32 | 32/32 | 32/32 | 0 | 0 | +0.0 |
| MixSFT | strict_if_pass | 32/32 | 9/32 | 10/32 | 1 | 2 | +3.1 |
| MixSFT | token_cap | 32/32 | 4/32 | 4/32 | 1 | 1 | +0.0 |
| MixSFT | repetition_loop | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |
| MixSFT | unparseable_proxy | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |
| MixSFT | repetition_or_unparseable_proxy | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |
| MixSFT | empty_extracted_answer | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |
| MixSFT | unclosed_think | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |
| MixSFT | orphan_think_close | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | content_ok | 32/32 | 7/32 | 11/32 | 3 | 7 | +12.5 |
| LoRA C000 (seed 29) | exact_prefix_compliance | 32/32 | 32/32 | 32/32 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | strict_if_pass | 32/32 | 7/32 | 11/32 | 3 | 7 | +12.5 |
| LoRA C000 (seed 29) | token_cap | 32/32 | 3/32 | 3/32 | 1 | 1 | +0.0 |
| LoRA C000 (seed 29) | repetition_loop | 32/32 | 1/32 | 0/32 | 1 | 0 | -3.1 |
| LoRA C000 (seed 29) | unparseable_proxy | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | repetition_or_unparseable_proxy | 32/32 | 1/32 | 0/32 | 1 | 0 | -3.1 |
| LoRA C000 (seed 29) | empty_extracted_answer | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | unclosed_think | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |
| LoRA C000 (seed 29) | orphan_think_close | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |
| Full C000 (seed 29) | content_ok | 32/32 | 6/32 | 6/32 | 2 | 2 | +0.0 |
| Full C000 (seed 29) | exact_prefix_compliance | 32/32 | 0/32 | 32/32 | 0 | 32 | +100.0 |
| Full C000 (seed 29) | strict_if_pass | 32/32 | 0/32 | 6/32 | 0 | 6 | +18.8 |
| Full C000 (seed 29) | token_cap | 32/32 | 13/32 | 11/32 | 6 | 4 | -6.2 |
| Full C000 (seed 29) | repetition_loop | 32/32 | 3/32 | 5/32 | 3 | 5 | +6.2 |
| Full C000 (seed 29) | unparseable_proxy | 32/32 | 1/32 | 0/32 | 1 | 0 | -3.1 |
| Full C000 (seed 29) | repetition_or_unparseable_proxy | 32/32 | 4/32 | 5/32 | 4 | 5 | +3.1 |
| Full C000 (seed 29) | empty_extracted_answer | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |
| Full C000 (seed 29) | unclosed_think | 32/32 | 1/32 | 0/32 | 1 | 0 | -3.1 |
| Full C000 (seed 29) | orphan_think_close | 32/32 | 0/32 | 0/32 | 0 | 0 | +0.0 |

The original exported raw responses, IDs, and trajectories are left unchanged. The JSON report records their paths and hashes.
