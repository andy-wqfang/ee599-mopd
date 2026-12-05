# Low-rate full-weight development: format preservation and allocation trade-offs

At the same `1e-6` learning rate, balanced C100 passed **7 more IF questions and 6 fewer math questions** than unweighted C000. Their equal-domain means differ by only 0.39 percentage points. The paired intervals include zero for both domain differences and their mean; this small study does not establish a balancing benefit. [Verified paired report](paired-report.json)

| Model | Math | Strict IF | Equal-domain mean | IF format passed | Math token cap |
|---|---:|---:|---:|---:|---:|
| MixSFT | 46/128 | 56/128 | 39.84% | 128/128 | 77/128 |
| Full C000, 1e-6 | 47/128 | 62/128 | 42.58% | 122/128 | 95/128 |
| Full C100, 1e-6 | 41/128 | 69/128 | 42.97% | 128/128 | 97/128 |

| C100 minus C000 | Difference (pp) | Paired 95% interval (pp) |
|---|---:|---:|
| Math | -4.69 | [-13.30, +3.91] |
| Strict IF | +5.47 | [-1.56, +12.50] |
| Equal-domain mean | +0.39 | [-5.47, +5.86] |

The exact three-token empty-think opening appeared on 122/128 IF prompts for C000 and 128/128 for C100 and MixSFT. On the 32 IF screen prompts, the counts were 31, 32, and 32, respectively. Both trained students meet the prospective opening thresholds of 120/128 and 30/32. C000 passed the verifier format check on 122/128 prompts, passed content on 63/128, and passed both on 62/128. It left the think block unclosed on five. C100 passed format on all 128 and content and strict IF on the same 69. Only one of C000's content passes failed format, so neither a pure formatting account nor a pure content account describes the seven-pass strict IF difference. The lower fixed-probe confidence in C000 is consistent with its less reliable opening, but does not establish a mechanism.

Compared with MixSFT, C000 gained 1 math pass and 6 strict IF passes. C100 gained 13 strict IF passes and lost 5 math passes. The C100-versus-MixSFT IF contrast has a positive paired interval, while its overall interval includes zero. [C100 versus MixSFT readout](../stage3-initial-c100-dev/README.md)

Both students reached the 8,192-token math cap more often than MixSFT, despite training at a 2,048-token cap. That length mismatch limits what these accuracy and termination results can say about learned reasoning. Historical full-weight failures at `1e-5` trained on ROCm, so the historical high-versus-current-low learning-rate contrast also changes backend. The current C100-versus-C000 comparison shares A100 training hardware, schedule, seed, parameterization and learning rate. [Four-cell training and probe comparison](../stage2-h1-h2-comparison/README.md)

These results use the unchanged RTX 3090 Graph R2 evaluation protocol: 128 math and 128 IF questions, one draw per question. Intervals use 2,000 paired bootstrap draws within benchmark strata, seed 1701. They do not include training-seed or repeated-decoding variation. The fixed monitored contexts overlap development data. This separate three-model readout does not change the previously frozen six-candidate selection rule, and it contains no held-out test outcomes. [Comparison spec](interim-dev-spec.json)
