# Separately released RTX 3090 development candidates

The extension uses the original R3 MixSFT restart proof, Graph R2 evaluator, compiler, GPU lock, CUDA runtime, seed, decoder and 256-request plan. It writes only under `evals/vllm-stage3-graph-r2-dev-r3-extension`, apart from a private `/dev/shm/ee599-stage3-*` reconstruction. All launch commands below are templates for the operator after independent release. Nothing starts a worker in `check`, `prepare`, `selection-report` or `report`.

## Choose the follow-up route once

**Separate follow-ups after the MixSFT proof** are the scheduling route when the old queue has not started. Evaluate the six scientific candidates first and defer RL-Math and RL-IF if that saves paid cloud idle time. The next free slot goes to `full-C101-lr1e6-seed29` once its archive, preparation and independent release are ready. Do not leave the 3090 idle waiting for an unreleased C101 if another scientific candidate can run. An already-running candidate finishes normally. Do not start the old immutable queue after choosing separate follow-ups.

**After the immutable R3 queue** is the other supported route. Only four new cells remain. Supply both the independently reviewed `proof-completion.json` SHA and `queue/complete.json` SHA to each `run`, `selection-report` and `report`. Do not duplicate C100 at `1e-6`, C000 at `1e-6`, RL-Math or RL-IF from this queue. If the old queue claimed the device but did not complete, proof-only dispatch stops for operator review.

| Candidate | Separate follow-ups | After immutable R3 queue | Backup handoff filename in `host-logs` |
| --- | --- | --- | --- |
| `full-C101-lr1e6-seed29` | Yes, prioritize when ready | Yes, prioritize when ready | Stage 2 C101 `*-end-to-end.json` |
| `full-C100-lr1e6-seed29` | Yes | Already owned by R3 | `stage2-h1-full-c100-end-to-end.json` |
| `full-C000-lr1e6-seed29` | Yes | Already owned by R3 | `stage2-h1-full-c000-end-to-end.json` |
| `full-C100-lr3e6-seed29` | Yes | Yes | `stage2-h2-full-c100-lr3e6-end-to-end.json` |
| `full-freezeemb-C100-lr3e6-seed29` | Yes | Yes | `stage2-h2-full-freezeemb-c100-lr3e6-end-to-end.json` |
| `lora-C100-lr1e5-seed29` | Yes | Yes | Stage 2 same-A100 LoRA `*-end-to-end.json` |
| `RL-Math`, `RL-IF` | Yes, may follow the six scientific cells | Already owned by R3 | No training handoff for source models |

Each scientific cell needs the stable `complete_verified_backup` end-to-end receipt, its independently reviewed SHA, the matching verified download and pack receipts, the matching local compressed archive and the pack controller metadata. A partial training or archive transfer does not qualify. The expected `stage2-*-end-to-end.json` path must be directly under `host-logs`; the archive, pack and metadata paths are derived from the exact allowlisted run ID. The C101 and LoRA receipt filenames are not inferred from unverified output.

## Prepare and explicitly release one candidate

```bash
project=/home/ubuntu/ee599/mopd-mechanistic
runner="$project/host/local_stage3_dev_extension.py"
CUDA_VISIBLE_DEVICES='' python3 "$runner" check

CUDA_VISIBLE_DEVICES='' python3 "$runner" prepare --candidate "$run_id" \
  --training-receipt "$reviewed_stage2_end_to_end_receipt" \
  --training-receipt-sha256 "$reviewed_training_receipt_sha"
CUDA_VISIBLE_DEVICES='' python3 "$runner" check --candidate "$run_id" \
  --release-sha256 "$reviewed_release_sha"
```

For either teacher baseline, prepare with `--candidate RL-Math` or `--candidate RL-IF` and omit both training-receipt options. The immutable R3 model files are the pins for these two.

In the approved host tmux session, after root separately releases the named candidate and the completed MixSFT proof:

```bash
python3 -u "$runner" run --candidate "$run_id" --release-sha256 "$reviewed_release_sha" \
  --proof-sha256 "$reviewed_proof_completion_sha"
```

Add `--queue-sha256 "$reviewed_immutable_queue_completion_sha"` only on the second route. `run` does not wait for other receipts, retry a busy GPU, or relaunch a claimed candidate. It checks the production proof first, acquires the same nonblocking GPU flock as R3, and forwards its FD to the unchanged evaluator and worker. A restore starts only inside that single-flight lease. It uses the 4 GiB durable floor, 2 GiB extra tmpfs and 12 GiB extra host/cgroup RAM rules, then restores to private read-only tmpfs. LoRA uses its verified adapter tar with the original MixSFT base and the pinned native rank-16 BF16 execution policy. The frozen full cell also runs the independent CPU tied-embedding audit while its validated checkpoint is present and requires whole-matrix bitwise equality to the pinned base before GPU loading.

The host checks a successful `validate_run.py` receipt for the exact eight-batch, 32-update, 256-trajectory scientific budget and matching training runtime before scoring. The CPU evaluator preflight verifies the original request plan, decoder and expected runtime. `--resume` is used once to start the freshly prepared evaluator output, not to retry failure. After 256 unique successful-to-grade requests and a verified compressed evaluation backup, it checks the original training archive, removes only its own verified scratch and writes `complete.json`. On run failure inspect `run-failure.json`, logs and the `scratch-custody.json` path if present. Do not remove someone else's scratch or resume a failed launch automatically.

## Selection and complete report

Pass one `--candidate-receipt "$run_id=$reviewed_candidate_completion_sha"` per independently completed follow-up. The proof-only route takes all six scientific receipt pins for `selection-report` and all eight follow-up receipt pins for `report`. Include independently completed teacher receipts in the selection report if available. On the old queue route, both commands take four extension receipts plus the immutable queue SHA, since that receipt owns the other four. Both routes also take the independently reviewed proof SHA.

```bash
CUDA_VISIBLE_DEVICES='' python3 "$runner" selection-report --proof-sha256 "$reviewed_proof_completion_sha" \
  "${scientific_candidate_receipt_args[@]}"
CUDA_VISIBLE_DEVICES='' python3 "$runner" report --proof-sha256 "$reviewed_proof_completion_sha" \
  "${all_followup_receipt_args[@]}"
```

Each array contains alternating `--candidate-receipt` and `run-id=SHA256` arguments. `selection-report` applies both prospective documents and explicitly lists pending teacher baselines. The winning resolved training configuration and exact report SHA are in `selection-report/selection.json`; if the 120/128 format floor has no qualifier the result says so. `report` refuses to silently omit a missing or invalid candidate and writes the complete nine-model dev comparison only. Add `--select` to that command to reproduce the selection against the complete report. Neither command generates or launches matched training, nor does it open, preview or build a spec for sealed data.
