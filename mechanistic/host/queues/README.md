# Stage 1 queue inputs

Run each JSON queue with the [host controller](../README.md), using the same state
directory for all queues and for recovery. The queues expect the GPU checkout at
`/content/mopd-mechanistic` with these paths relative to it:

| Path | Input |
| --- | --- |
| `models/student`, `models/math_teacher`, `models/if_teacher` | Pinned MixSFT and teachers |
| `models/full-C000` | Full C000 seed 29 reconstructed from its archived delta and pinned BF16 MixSFT |
| `artifacts/lora-C000-seed29`, `artifacts/lora-C100-seed29` | Historical LoRA adapter directories |
| `artifacts/full-C100-dev-responses.jsonl` | Original Full C100 evaluation response archive |
| `artifacts/full-C100-pilot-dev-responses.jsonl` | The pilot slice supplied in this directory, copied to the runtime unchanged |
| `vendor/open-mopd`, `.cache/nltk_data` | Pinned verifier checkout and resources from bootstrap |
| `data/stage1-pilot.jsonl`, `data/screen.jsonl` | Frozen pilot and screen inputs |

| Queue | Position-2 or paired-prefill scope | Archived replay |
| --- | --- | --- |
| `stage1a-pilot.json` | 8 prompts (4 math + 4 IF) × 6 models, both reference KLs | 4 IF trajectories × up to 16 positions, MixSFT and RL-IF only |
| `stage1b-pilot.json` | 4 IF pairs × 3 models | None |
| `stage1a-full.json` | All 48 prompts (16 math + 32 IF) × 6 models, both reference KLs | All 32 eligible IF trajectories × up to 16 positions, MixSFT and RL-IF only |
| `stage1b-full.json` | All 32 IF pairs × 3 models | None |

The pilot replay file is a byte-preserving slice of the original archive selected by
the four IF IDs in `data/stage1-pilot.jsonl`. The replay script validates every
archived resolved IF prompt against the supplied screen, so the original full archive
cannot be used with the smaller pilot screen. The slice's SHA-256 is
`385e1324c88f4d3a1dd4e622903fa0ca6139d81e0370d6615169f15c99854d27`.

The scripts exclusively create their scientific outputs. The full queues use separate
job IDs and new output directories with the full comparisons, including prompts
repeated from the pilot. Report only the full-run denominator as final N and do not add
pilot observations. The queues are deliberately unpriced. Before running either full
queue, check pilot durations and account-level burn rate, estimate per-job costs, and
populate `expected_cost_cu` in a reviewed copy. The missing-cost default only enforces
the live reserve gate and does not price admission.

The explicit metadata allowlists export the manifests and summaries first, then Stage 1A
position-2/OOD tables or Stage 1B scored/raw paired response records. The controller's
9.9 MB aggregate cap skips files that do not fit. Confirm every expected file is in
the host `metadata/` directory before treating it as durable there. Retrieve omitted
scientific files separately before releasing the runtime. The allowlist does not
transfer checkpoints, model weights, or the runtime log.
