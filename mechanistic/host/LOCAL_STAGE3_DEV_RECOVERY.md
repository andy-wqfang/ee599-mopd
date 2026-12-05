# Exact primary Stage-3 development continuation

The original local development scheduler and both failed cloud publications remain unchanged. This continuation is separately reviewed and single use. It covers only the same six scientific cells and two teacher baselines under the existing R3 development protocol. It cannot launch training, perform network calls, use sealed data, or retry a candidate.

It waits for the original scheduler's exact failure following successful C000 evaluation, confirms that process has exited and the local GPU lease is free, and revalidates both finished low-rate C100 and C000 runs against their original consoles, release pins, and frozen completion receipts. It will not rerun those candidates or accept a failed or partial result. Existing claims on any remaining candidate or report stop the continuation.

H2 unfrozen and frozen-embedding C100 retain their pinned handoffs and can run independently of cloud recovery. The LoRA handoff requires the new R2 cloud receipt to witness the exact completed canonical LoRA backup with the approved recovery process still holding its producer lock, or to be terminal. C101 needs the terminal R2 pair receipt, which must independently agree with the canonical handoffs for all four H2/post-proof cells. The original pre-dispatch and R1 preflight failure receipts are preserved and hash-bound to that lineage. The remaining release priority is C101, unfrozen H2, frozen H2, then LoRA when simultaneously ready. Existing scientific ranking and tie order are unchanged.

The continuation writes a fresh claim and logs under `/home/ubuntu/ee599/mopd-mechanistic/host-logs/stage3-dev-recovery`. Both reports retain their canonical extension-tree paths for consumers, using the unchanged runner and no rewritten report evidence. Scientific selection is published only after six verified results and the terminal cloud pair. The teachers follow, then the complete nine-model report.

## Review and launch

Prepare the CPU-only template with the canonical, independently reviewed R2 cloud policy already present. This does not claim or start an evaluation.

```bash
local_runner=/home/ubuntu/ee599/.tools/stage3_dev_recovery.py
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python3 "$local_runner" prepare-policy \
  --cloud-recovery-policy-sha256 "$reviewed_cloud_r2_sha"
```

Review the complete template, scope and source. The root operator publishes the reviewed object at `/home/ubuntu/ee599/mopd-mechanistic/host-logs/stage3-dev-recovery-policy.json`, filling only the three review fields `authorized_by`, `decision_reference`, and `rationale`. Use its exact SHA-256 for the read-only check and launch.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python3 "$local_runner" check \
  --reviewed-policy-sha256 "$reviewed_local_sha"
```

Run only inside a separate root-approved host tmux session, with no other evaluation scheduled. The continuation may be armed during the exact predecessor's current C000 evaluation, but will wait for its terminal event and GPU lease before releasing a successor.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -u "$local_runner" run \
  --reviewed-policy-sha256 "$reviewed_local_sha"
```

The local runner still acquires and holds the lease for each evaluation. If a publisher fails, a file changes, or a new claim races a launch, use the stopped status and logs for inspection. Do not remove any claim, overwrite evidence, or retry automatically. Downstream watchers must independently pin this continuation's source/policy and the new terminal lineage before proceeding.
