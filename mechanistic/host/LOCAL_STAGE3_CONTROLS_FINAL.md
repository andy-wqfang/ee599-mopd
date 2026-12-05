# Matched A/B development and prospective whole-roster final release

This is separate from the running R3 development scheduler. It imports the frozen host helpers and uses the same Graph R2 evaluator, RTX 3090 runtime, compiler, trainer validator and paired reporter. It makes no cloud or training calls. The follow-up output root is private at `/home/ubuntu/ee599/mopd-mechanistic/evals/vllm-stage3-graph-r2-controls-final-v1`.

Only `check-core` and synthetic fixture tests were exercised during preparation. No matched launch, real final metadata handoff, protocol preview, freeze or final execution has been performed.

## A/B development, one released arm at a time

Begin after that arm's Stage-2 terminal A100 backup is published. The companion matched training plan is under `host-logs/stage2-matched-ab/<selection-sha256>`. Use the independently reviewed selection, generated matched-plan and arm-specific end-to-end receipt digests. Do not substitute a digest computed from an unreviewed receipt.

```bash
runner=/home/ubuntu/ee599/mopd-mechanistic/host/local_stage3_controls_final.py
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python3 "$runner" prepare-ab-dev --arm A \
  --selection-sha256 "$selection_sha" --matched-plan-sha256 "$matched_plan_sha" \
  --arm-end-sha256 "$arm_a_backup_sha"
```

Once the arm's new release file has independently been checked, the root operator may launch the corresponding `run-ab-dev` inside the approved tmux session.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -u "$runner" run-ab-dev --arm A \
  --reviewed-release-sha256 "$arm_a_dev_release_sha"
```

Replace `A` with `B` and the corresponding digests for Arm B. At admission, the exact winning resolved config, independent development ranking and Stage-2 plan are pinned. A routes both domains to RL-Math and B routes both to RL-IF. Each must use the original run schedule, mechanisms, seed, optimizer, embedding scope and learning rate. The independent training validator must show 8 batches, 32 steps, 256 trajectories and a matching A100 runtime. The restored full or native rank-16 BF16 LoRA checkpoint is read-only in a one-at-a-time private tmpfs. The 256-item development evaluation must match the R3 outcome hash lineage and preserve the exact runtime, protocol and tokenizer request plan. Its bytes are backed up and verified before scratch cleanup. Arm-level results and custody receipts live under `controls-dev/Arm-A` and `controls-dev/Arm-B`.

## Metadata-only final preparation

Proceed only after the complete nine-model R3 development report, exact A/B archive receipts, and both independently reviewed A/B development completions exist. The sealed dataset custodian supplies a digest and canonical absolute file pathname in the separate metadata record `host-logs/stage3-final-dataset-identity.json`. The wrapper does not discover, hash or sample the dataset to produce this record. The approved metadata schema is:

```json
{
  "schema": "stage3-final-dataset-metadata-v1",
  "stage": "final",
  "path": "/absolute/custodian-approved-path.jsonl",
  "sha256": "<independently recorded dataset SHA-256>",
  "questions": 901,
  "responses": 1321,
  "benchmark_questions": {
    "math/aime24": 30,
    "math/aime25": 30,
    "if/eval_ifeval_aligned": 541,
    "if/eval_ifbench_test_aligned": 300
  }
}
```

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python3 "$runner" plan-final \
  --selection-sha256 "$selection_sha" --matched-plan-sha256 "$matched_plan_sha" \
  --full-dev-sha256 "$complete_nine_model_dev_sha" \
  --arm-a-dev-sha256 "$arm_a_dev_complete_sha" --arm-b-dev-sha256 "$arm_b_dev_complete_sha" \
  --dataset-metadata-sha256 "$independent_custodian_metadata_sha"
```

This writes only `final/freeze-intent.json`. It retains all nine stipulated models, including both controls, and adds the selected H2 checkpoint as the tenth only if it is absent from those nine. It projects the whole cohort's disk and wall time from each finalist's complete production dev timings, its slower observed per-domain chunk rate, and the final decoder caps. The MixSFT proof preserves both actual development invocations in the estimate. Each finalist has at least a three-hour **evaluator** limit, expanded when measured throughput at the final caps and the safety factor require it. If that evaluator limit exceeds twelve hours, stop and review the projection before any final access. The separate end-to-end planning and operational bounds include model verification or restore, prepare-only, artifact hashing, the watchdog and clean-stop allowance, backup and cleanup, both whole-roster integrity checks, and the report. A separately authorized clean continuation has its own additional evaluator and end-to-end bounds. Actual receipts record phase times and the sum of initial and resumed active wall, excluding operator wait between invocations. The freeze requires aggregate final raw, grade and backup capacity while keeping 4 GiB free.

After the root operator reviews the whole proposal, its CPU protocol-only preview has no `--data` option in the actual evaluator invocation. It passes the independent dataset digest only. It checks that the prospective final protocol differs from production dev solely through the final frozen contract and dataset identity.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python3 "$runner" preview-final \
  --reviewed-intent-sha256 "$reviewed_intent_sha"
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python3 "$runner" freeze-final \
  --reviewed-intent-sha256 "$reviewed_intent_sha" --reviewed-preview-sha256 "$reviewed_preview_sha"
```

`freeze-final` verifies whole-roster archive and validation metadata and checks durable storage. It then writes immutable `frozen-spec.json` and its `freeze-receipt.json` without opening the dataset. Freeze is not launch authorization. Archive the exact whole roster SHA in the external release record before the first sealed evaluation, and separately approve the launch using that external pin. The runtime, all analysis and evaluator source pins, decoder, input digest, model identities and order are fixed for the entire run.

## Future frozen final execution

Only after root receives authorization of the whole frozen plan and records the external spec SHA, start a persistent tmux command with the three independently reviewed pins.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -u "$runner" run-final \
  --reviewed-intent-sha256 "$reviewed_intent_sha" --reviewed-freeze-sha256 "$reviewed_freeze_receipt_sha" \
  --externally-reviewed-spec-sha256 "$externally_recorded_whole_frozen_spec_sha"
```

The first final dataset open is in the frozen evaluator, after whole-cohort authorization and the active model's restore or inventory verification. One nonblocking GPU lease and one restored pretrained checkpoint are in use at a time. The runner requires 901 distinct questions, 1,321 unique and scored responses, the same canonical plan across models, 42 exact raw chunks, confirmed sampling stops, observed FULL replay and zero preemptions. It verifies each local compressed evaluation archive and removes only its own unchanged scratch. It does not rank, reselect or act on intermediate final grades. It rechecks every finalist's completion digest, source checkpoint or baseline inventory, raw artifacts and backup bytes before invoking the original paired reporter, and again before publishing its result. A disappeared or changed earlier backup leaves no published final report or success receipt. The report uses the same four benchmark strata and question-clustered intervals, with the selected C minus each matched single-teacher control retained. Math reports mean across eight draws per question, not an any-success pass@8 substitution.

An evaluator-recognized bounded interruption leaves a `pause-1.json` with committed chunk pins, measured wall, the attempt log and validation digest, and the exact scratch-custody receipt and read-only directory identity. This one boundary may be resumed by root with `continue-final`, the same three authorization pins, and `--reviewed-interruption-sha256` for the exact pause receipt. Before proceeding it checks those exact pins and requires the same filesystem paths, model or adapter and load snapshot recorded in the frozen evaluator manifest. It cannot resume an evaluator error, unaccounted worker death, model movement, secondary interruption or altered archive. Do not erase a started claim to bypass it. `final/progress.json` becomes terminal only after successful publication or records the specific stop. Per-candidate `final/custody/` receipts retain the observed attempts. No report is produced from a partial roster.
