# Matched dev and metadata-only readiness after recovery

This new coordinator follows the independently reviewed **primary dev recovery** and **cloud matched A/B recovery** producers. It leaves the stopped original readiness watcher, the original matched training watcher, and the frozen local controls/final wrapper unchanged. It starts no training and touches no network or sealed dataset. It can invoke only `prepare-ab-dev`, `run-ab-dev`, and `plan-final`.

The original verified sequence is unchanged. First verify the full nine-model primary development report and its exact selection, primary predecessor stop and cloud R2 terminal receipt. Then run A and B once, singly, using the canonical selection-addressed matched plan, pair and arm end-to-end receipts. A may overlap B's training once the live approved A/B producer holds its own lifetime lock and has independently witnessed A's exact completed backup. The lease and publication are rechecked before each GPU launch. The matched pair must be terminal and both local evaluations independently verified before metadata readiness. If only provider assignment cleanup requires manual review, a verified and exact A/B training pair is still usable and the cleanup outcome is recorded separately.

All candidate, result, report and intent paths are those of the unchanged runner. The coordinator's fresh claim and evidence are under `/home/ubuntu/ee599/mopd-mechanistic/host-logs/stage3-matched-dev-readiness-recovery`. Existing future arm or final claims, a failed or orphaned upstream producer, a mismatched receipt, or a child failure stops the operation without retries.

## Root review and one-time launch

Once the exact A/B cloud recovery policy has been root reviewed and published, prepare the separate local review template. This only reads pinned local evidence and custodian metadata.

```bash
coordinator=/home/ubuntu/ee599/.tools/stage3_matched_dev_readiness_recovery.py
policy=/home/ubuntu/ee599/mopd-mechanistic/host-logs/stage3-matched-dev-readiness-recovery-policy.json
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python3 "$coordinator" write-policy-template \
  --ab-recovery-policy-sha256 "$reviewed_ab_recovery_policy_sha"
```

Root reviews the source, upstream pins and full template, then publishes the reviewed policy, filling only `authorized_by`, `decision_reference`, and `rationale`. Perform the offline check and start the operation once, from a separate managed host tmux session, after both recovery producer status files exist.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python3 "$coordinator" check \
  --reviewed-policy "$policy" --reviewed-policy-sha256 "$reviewed_local_readiness_sha"
```

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -u "$coordinator" run \
  --reviewed-policy "$policy" --reviewed-policy-sha256 "$reviewed_local_readiness_sha"
```

The coordinator stops after independently verifying the metadata-only `freeze-intent.json` and writing its readiness receipt with exact artifact pins and wall/disk projections. It does not preview or freeze final, open or stat the final dataset, write a frozen spec, or authorize final inference. Any later preview, freeze or run remains a separate root decision.
