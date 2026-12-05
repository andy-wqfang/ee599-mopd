# Matched A/B recovery after the predispatch budget refusal

The earlier A/B watcher is an immutable failed dependency record. It did not publish an A/B plan or dispatch either arm. Use the new watcher only after root independently approves the reviewed source and prospective policy. Do not remove either old claim, substitute a success receipt for an old failure, or run the old watcher alongside this one.

- New watcher `/home/ubuntu/ee599/.tools/stage2_matched_ab_recovery.py`
- Root-approved policy `host-logs/stage2-matched-ab-recovery-policy.json`, based on the matching `.template.json` with only reviewer, decision reference and rationale filled
- New single-use status `host-logs/stage2-matched-ab-recovery/status.json`, with a private lifetime flock in the same directory
- Canonical untouched worktree paths for the future exact matched plan, pair and both per-arm training receipts `host-logs/stage2-matched-ab/<selection SHA>/`
- New exact assignment release receipt `host-logs/stage2-matched-ab-recovery/exact-assignment-release.json`. The earlier no-unassign attempt remains unchanged.

Using the exact installed Colab CLI Python `/home/ubuntu/.local/share/uv/tools/google-colab-cli/bin/python`, invoke `check --reviewed-policy <absolute path> --reviewed-policy-sha256 <approved SHA>` for offline integrity verification. Only root separately releases `run` with the same arguments in approved host tmux. Neither mode is an authorization to score any sealed input.

The watcher follows the exact R2 cloud recovery and local dev continuation process or their verified terminal receipts. It requires all six verified scientific archives and the exact independently replayed selection. It generates only the unchanged matched controls, stages only the new three pinned config files, then uses the unchanged runtime admission, route verification, training and pack/backup functions. Full Arm B cost is protected before Arm A starts. The pre-upload and Arm A guard is `15 CU + 2 × actual padded arm cost + max(2 CU, normal controller stop cushion)`. Arm B requires the same protected floor and its entire price plus stop cushion. Post-proof idle uses a 7 CU ceiling and adjusts its next poll to the smaller remaining idle or balance cushion. All live admissions retain the lower persistent/provider CU reading.

A successful pair may release only the exact retained named A100 after all eight backups and source models verify locally, remote journals match, the kernel is idle, no GPU or project workers remain, and the provider identity is stable across the original read-only probe. A dependency, idle or funding refusal before remote upload may release the same idle assignment only after exactly six primary backups and equivalent safe-idle proof. The namespace-safe helper performs at most one unassign request and independently reconciles absence. Ambiguous state is preserved for review, with no retry and no general kernel shutdown.
