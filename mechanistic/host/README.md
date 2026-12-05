# Colab experiment queue

Run from an existing host tmux shell with the working `colab --auth adc` configuration
and a bootstrapped GPU runtime. Prepare an explicit JSON array. For example:

```json
[
  {
    "job_id": "train-arm-a",
    "argv": ["python", "-u", "scripts/train.py", "--config", "configs/run-a.json"],
    "cwd": "/content/mopd-mechanistic",
    "run_dir": "/content/mopd-mechanistic/runs/run-a",
    "expected_cost_cu": 5,
    "metadata": ["resolved_config.json", "status.json", "training.jsonl", "fixed_probe_manifest.json"]
  }
]
```

```sh
python3 -u /home/ubuntu/ee599/mopd-mechanistic/host/controller.py \
  --queue /home/ubuntu/ee599/mopd-mechanistic/host-logs/queue.json \
  --state-dir /home/ubuntu/ee599/mopd-mechanistic/host-logs/controller \
  --session ee599-gpu
```

Set `run_dir` to the script's actual output directory. The controller launches exact argv
without a shell and processes jobs in order. It stops the queue on a budget gate or on
the first stopped, failed, or uncertain job. Give jobs distinct IDs and reuse the same
state directory when reconciling an interrupted controller. Do not delete a ledger or
change a job's identity to retry an ambiguous launch. Inspect the matching runtime
heartbeat, receipt, and checkpoints first.

The write-ahead state is `STATE_DIR/JOB_ID/ledger.json`. On the runtime,
`RUN_DIR/control/JOB_ID/` stores `status.json`, `receipt.json`, and `remotejob.log`.
A job is successful only after downloading a finished matching receipt with exit code
zero and no stop reason. A recent heartbeat allows recovery using only file downloads,
with no second execution request. Explicitly allowlisted metadata is downloaded after
a terminal receipt and capped below 10 MB total per job. Checkpoint transfer is separate.

Account-level CU monitoring includes all active allocations. The default account reserve
is 20 CU. The controller budgets at least 1 CU of extra shutdown headroom and more if
the measured burn rate warrants it. `STATE_DIR/account-budget.json` carries a
conservative balance across controller invocations. Each observation keeps the lower
of the currently reported balance and the prior estimate minus elapsed usage at the
previous rate, since a provider balance can stay unchanged while units are consumed.
If tracking starts after allocating a GPU, seed that ledger with a known earlier
`estimated_balance`, `observed_rate` in CU/hr, and `observed_at` as a UTC Unix timestamp.
When it hits the stop threshold, the controller uploads only that
job's `STOP` file. The wrapper sends the trainer SIGTERM so it can finish a safe
boundary, then allows up to 180 seconds before escalation. This is a telemetry-based
guardrail, not a provider spending cap. The controller never releases the runtime,
so verify and sync your outputs and stop the allocation explicitly when authorized.

## Back up a final evaluation archive

Wait for the remote pack job to publish `final-eval-archive.json`. Then run the
binary-only transfer in a separate host tmux session. Use a dedicated destination
directory for each run.

```sh
~/.local/share/uv/tools/google-colab-cli/bin/python -u \
  /home/ubuntu/ee599/mopd-mechanistic/host/download_final_eval.py \
  --session ee599-gpu \
  --run-dir /content/mopd-mechanistic/runs/RUN_ID \
  --destination /home/ubuntu/ee599/mopd-mechanistic/host-logs/backups/RUN_ID
```

This uses the runtime's binary file route, so it can run while the kernel is busy
without loading a base64 copy in memory. Interrupted streams retry with HTTP Range
within the same invocation. The downloader preserves the 4 GiB host disk reserve,
checks compressed bytes and SHA-256, and saves the original pack receipt with its
pinned base and reconstruction evidence. Check the local `final-eval-download.json`
for status `verified` before advancing to the next comparison cell. This is a
weights-only evaluation backup, not a resumable optimizer checkpoint.

## Back up large evaluator responses

After an authorized evaluation finishes, run the receipt writer from the runtime
checkout. It takes the same output lock as the evaluator and seals the complete,
scored outputs. It does not run inference or open the evaluation input.

```sh
python scripts/emit_evaluation_backup_receipt.py --output /content/mopd-mechanistic/evals/RUN_ID
```

Then transfer the whole result in a host tmux shell, including raw responses that
exceed the controller's metadata cap.

```sh
~/.local/share/uv/tools/google-colab-cli/bin/python -u \
  /home/ubuntu/ee599/mopd-mechanistic/host/download_evaluation.py \
  --session ee599-gpu --run-dir /content/mopd-mechanistic/evals/RUN_ID \
  --destination /home/ubuntu/ee599/mopd-mechanistic/host-logs/eval-backups/RUN_ID
```

The host transfer uses resumable binary streams and verifies the exact sizes
and SHA-256 hashes of all four files. The new destination appears only once
the response stream, manifest, summary, runtime metadata, and both receipts are
present. Use this bundle as input to the separate science reporter. A transport
receipt does not certify the experimental protocol or selection.
