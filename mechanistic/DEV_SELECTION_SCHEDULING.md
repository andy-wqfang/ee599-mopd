# Scheduling clarification for the prospective selection rule

Recorded December 5, 2026, before the first production development evaluation completed or any of the six primary candidates' production scores were examined. This clarifies the phrase “complete development report before dispatch” in [the selection rule](DEV_SELECTION_RULE.md), without changing its pool, eligibility, ranking, ties, controls or finalist policy.

For selecting and dispatching A/B, completeness means validated 256-item development coverage for **all six eligible-pool candidates**. A selection report may also include the completed MixSFT reference. It must explicitly list RL-Math and RL-IF development evaluations as pending if they have not finished; it must not present the selection report as the complete nine-model development report. Teacher baseline scores do not enter the fixed ranking or eligibility rule. Their remaining evaluation can overlap A/B training, reducing paid cloud idle time without affecting selection.

Pin that complete six-candidate selection report and winning config before A/B dispatch. Finish the teacher baselines and all required candidate evaluations, then publish the complete development comparison. The whole finalist roster and all checkpoint and evaluator identities must still be frozen before any sealed-test access.
