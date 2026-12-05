# Local Graph R2 production restart proof

The current review artifact is [the r3 launch plan](../evals/vllm-stage3-graph-r2-dev-r3/launch-plan.json). Its SHA-256 is `1c8bc87c4e96ad78f0e514047f2571da5493fc49e9984d8f88b0ff8e95c37b6b`. Do not run r1 or r2. R3 adds the inherited GPU lease and exact reviewed baseline proof inventory at the queue handoff.

The launcher requires independent review and root release before dispatch. It acquires the same local GPU lock as the timing controller, then passes the same locked file descriptor through the evaluator to the actual GPU worker. An abrupt exit of the launcher or evaluator does not release a worker's lease. The launcher checks that the controller's completed receipt covers the full MixSFT, native-LoRA, and restored full-checkpoint graph pilots with measured zero preemptions. It also checks the shared-prefix numerical LoRA evidence.

From `/home/ubuntu/ee599/mopd-mechanistic`, for the reviewed plan only:

```bash
dir=/home/ubuntu/ee599/mopd-mechanistic/evals/vllm-stage3-graph-r2-dev-r3
review=1c8bc87c4e96ad78f0e514047f2571da5493fc49e9984d8f88b0ff8e95c37b6b
CUDA_VISIBLE_DEVICES='' python3 host/local_stage3_3090.py check --directory "$dir" --reviewed-plan-sha256 "$review"
```

After release, start `python3 -u host/local_stage3_3090.py run-proof --directory "$dir" --reviewed-plan-sha256 "$review"` from the existing host tmux server. The launcher prepares the baseline with CUDA hidden, sends one SIGTERM to the evaluator parent after the first committed chunk, requires the recorded interruption and exactly one raw chunk, then resumes unchanged once. An in-progress second chunk is uncommitted and excluded from the result. The first chunk's exact SHA must survive, all 256 request IDs must resolve exactly once, and the final archive must pass byte verification. Review `proof-interruption.json`, `proof-completion.json`, both invocation logs and the evaluator receipts. The completion receipt reports both measured attempt walls plus all committed chunk timings. It does not present continuation wall time as the total cost of the experiment.

Do not run the follow-up until the proof receipt is independently reviewed. Then a separate tmux command may use `run-queue` with both the launch-plan SHA and `--proof-sha256 <reviewed-proof-completion-sha>`. Before the queue starts it checks the reviewed baseline manifest, complete grades, runtime, request plan, every raw chunk and referenced evidence, the outer and inner interruption records, and the verified archive bytes. It runs RL-Math, RL-IF, full C100, then full C000 on the same profile, keeping C100/C000 compressed archives local. Each full cell is restored and independently validated in its own read-only private tmpfs directory with the original run/checkpoint metadata layout. There is only one restored full model at a time. Failure preserves the scratch path and logs for review, with no automatic retry. The launcher requires 4 GiB durable free space, 2 GiB unused tmpfs beyond the full restore and 12 GiB additional available host/cgroup RAM.

The queue creates appendable dev spec snapshots that keep the completed MixSFT candidate identity. This is development only. It does not queue training, access sealed data, or start any final job.
