# Colab operations source

These scripts are the reviewed source for specific Colab bootstrap, CPU fixture
validation, Stage 1 preparation/repair, and Stage 2 pilot checks. They expect the
original named runtime paths under `/content`, the pinned inputs in the mechanistic
source bundle, and the already-authorized account setup. The two failed-attempt
repair scripts are historical and check exact run identities. Review their guards
and the live handoff before doing anything to a running assignment.

The local RTX 3090 Stage 1B launcher and verifier are historical workstation
sources, not portable entry points. They depend on the original
`/home/ubuntu/ee599` layout, including models, the execution virtual environment,
and the historical Full C000 delta outside Git. The local run was launched at
09:19 UTC in tmux `ee599-stage1b-local`; this snapshot does not assert completion.

The published Stage 1 readouts are derived summaries. Raw scientific outputs,
temporary job ledgers, account logs, and other live-only handoff targets are
intentionally absent from this source snapshot. Check the operator's retained
host and Drive evidence separately when verifying the comparisons.

The controller's terminal metadata receipt has a 9.9 MB aggregate download cap.
Large evaluation response streams (including a possible 1,321-completion final
evaluation) may exceed that cap. Before the final evaluation, arrange a generic
streaming response backup with remote-computed byte counts and SHA-256, independent
local verification, and an output receipt. The checkpoint archive downloader
verifies weights-only packs and cannot verify arbitrary response JSONL files.
