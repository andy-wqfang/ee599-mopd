# How often does EOS rank first on archived Full C100 prefixes?

**Post hoc diagnostic.** This analysis was chosen after reading the complete Stage 1A replay. It uses the archived student's next token to distinguish the opening protocol decision, subsequent continuations, and observed endings. Each model scored the same prefixes of the same 32 historical dev IF trajectories. The measured quantity is the scoring model's conditional distribution at an observed position. A high probability for the archived student's next token says nothing about whether its answer was correct.

| Prefix subset | Scoring model | Positions | EOS more likely than close | EOS ranks first | Observed next token more likely than EOS |
| --- | --- | ---: | ---: | ---: | ---: |
| At position 2 | MixSFT | 32 | 0 | 0 | 9 |
| At position 2 | RL-IF | 32 | 0 | 0 | 10 |
| All sampled later positions | MixSFT | 480 | 404 | 21 | 457 |
| All sampled later positions | RL-IF | 480 | 415 | 19 | 457 |
| Later, observed next token other than EOS | MixSFT | 461 | 385 | 2 | 457 |
| Later, observed next token other than EOS | RL-IF | 461 | 396 | 1 | 457 |

![Counts of EOS versus close and top-ranked EOS at 461 nonterminal replay positions in 32 archived trajectories](replay-eos-rank.svg)

[Vector figure](replay-eos-rank.svg)

Both scoring models ranked close first on all 32 opening decisions. The archived student chose a different token on every one, most often `Okay` (21/32). Later in those same trajectories, closing usually scored below EOS. However, the recorded continuation scored above EOS on 457 of the 461 sampled nonterminal positions under each scoring model. On those positions, the arithmetic mean EOS probability, first averaged within trajectory and then across the 32 trajectories, was 0.00320 for MixSFT and 0.00328 for RL-IF. All 19 observed EOS tokens occurred at the final token of their trajectory. The all-later rows retain those endings to show how selection affects the counts.

On these archived prefixes, both models gave little relative support to closing once the student had continued thinking. A binary comparison of EOS and close therefore supplies weak evidence for the proposed RL-IF-specific tendency to stop early. The result leaves open whether teacher feedback affected the student's behavior during training. Estimating the training signal would require the student's rollout candidate set, temperature-scaled probabilities and candidate weights, and the actual masked, weighted, clipped training objective. [Loss implementation](../../src/topk_loss.py)

Run `python3 replay_eos_rank.py` from this analysis directory to reproduce the table. Add `--figure replay-eos-rank.png` with Matplotlib available to reproduce the figure. The script checks the raw export hashes and matches trajectory IDs, positions and observed next-token IDs across scoring models. The 461 nonterminal observations are repeated positions within 32 trajectories. They supply descriptive counts and cannot estimate a free-generation stopping rate. [Reproduction script](replay_eos_rank.py) · [MixSFT export](../../host-logs/controller/stage1a-full-mixsft/metadata/ood.jsonl) · [RL-IF export](../../host-logs/controller/stage1a-full-rl-if/metadata/ood.jsonl) · [Full Stage 1A readout](FULL-READOUT.md)
