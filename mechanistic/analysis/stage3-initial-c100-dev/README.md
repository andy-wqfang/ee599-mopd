# Full C100 at 1e-6 versus its MixSFT starting model on development

Full C100 passed **13 more instruction-following prompts and 5 fewer math prompts** than MixSFT on the same 256 dev questions. Both generated the expected IF opening on every prompt. Equal-domain accuracy rose from **39.84% to 42.97%**. The paired interval includes both a small decrease and an increase in that overall score. This is an interim two-model comparison. Candidate selection uses the separately planned full cohort. [Paired report](paired-report.json)

| Endpoint | MixSFT | Full C100 | C100 minus MixSFT (pp) | Paired 95% interval (pp) | Only C100 passed | Only MixSFT passed |
|---|---:|---:|---:|---:|---:|---:|
| Math | 46/128 (35.94%) | 41/128 (32.03%) | −3.91 | [−11.74, +3.91] | 12 | 17 |
| Strict IF | 56/128 (43.75%) | 69/128 (53.91%) | +10.16 | [+2.34, +17.97] | 21 | 8 |
| Equal-domain mean | 39.84% | 42.97% | +3.13 | [−2.73, +8.98] | — | — |

The existing reporter paired outcomes by question and resampled question clusters within each benchmark 2,000 times (bootstrap seed 1701). Each domain had 128 distinct clusters and one decoding draw per question. The intervals describe variation across questions conditional on those draws and this seed-29 trained model. They exclude training-seed and repeated-decoding variability. The same stochastic request plan and runtime were used for both models. [Paired report](paired-report.json) · [Counts and provenance](supplement.json)

**The IF gain came from satisfying more content constraints.** Both models spontaneously generated the three-token empty-think opening on 128/128 IF prompts, including all 32 screen prompts. Both met the verifier's format check on 128/128. C100 met H1's generated-prefix thresholds of 120/128 and 30/32. Content passed on 69 prompts for C100 and 56 for MixSFT, exactly matching their strict IF totals. The 32 screen prompts form a subset of the 128. Another 32 monitored fixed-probe contexts (16 math and 16 IF) come from the same dev split. [Format and content scores](paired-report.json) · [Generated-prefix counts](supplement.json) · [Training probe design](../stage2-h1-full-c100/README.md)

**Math completions grew longer while IF completions shortened.** Mean generated math length rose from 6,531 to 7,395 tokens, with 77→97 of 128 hitting the 8,192-token cap. Both math medians were 8,192. Mean IF length fell from 309 to 230 tokens (median 197→143), and 13→6 of 128 hit the 1,024-token cap. These are decoding outcomes. Their association with grades does not show what caused an answer to pass or fail. [Length and termination counts](supplement.json)

The math point estimate is below MixSFT, so this comparison does not establish a gain in both domains. Historical full C100 at `1e-5` trained on ROCm, leaving the learning-rate explanation confounded with backend. These two models also leave open the comparisons with same-A100 LoRA and matched single-teacher controls required to address the other hypotheses. No sealed outcomes enter this analysis. [H1 training readout](../stage2-h1-full-c100/README.md) · [Execution decisions](../../EXECUTION_DECISIONS.md)

The interim report uses the existing reporter against a separate dev spec containing the two original candidate identities. Both completion receipts, original dev-spec hashes, response hashes, common request-plan identity, and evaluation archive hashes were verified. Machine-readable artifacts contain aggregate statistics and provenance. [Interim comparison spec](interim-dev-spec.json) · [Verification hashes](supplement.json) · [Reporter](../../scripts/report_results.py)
