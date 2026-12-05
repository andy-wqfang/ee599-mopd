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
the measured burn rate warrants it. When it hits that threshold, it uploads only that
job's `STOP` file. The wrapper sends the trainer SIGTERM so it can finish a safe
boundary, then allows up to 180 seconds before escalation. This is a telemetry-based
guardrail, not a provider spending cap. The controller never releases the runtime,
so verify and sync your outputs and stop the allocation explicitly when authorized.
