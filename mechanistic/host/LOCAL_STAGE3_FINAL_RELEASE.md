# Conditional local Stage 3 final release

This host coordinator is a one-use prospective policy gate around the existing
`host/local_stage3_controls_final.py` runner. It acquires no GPU lease during a
wait, trains nothing, and makes no network or publication requests. Source edits,
an unrecognized failure, an uncertain producer, an incomplete roster or a
second interruption stop it without redelivery.

## Static check and launch

The independently reviewed policy is assembled from
`host-logs/stage3-final-release-policy.template.json`. An operator supplies the
three explicit decision fields `authorized_by`, `decision_reference` and
`rationale`; the template is not itself a release. The source SHA and every
non-approval field must match the exact independently reviewed projection.
The source and template must stay frozen after the policy is signed.

From the project directory, the host operator can use the following static
check before starting the reviewed persistent tmux command. The template and
check do not access final dataset contents or run a worker.

```bash
python3 -B ../.tools/stage3_final_release.py print-policy-template
python3 -B ../.tools/stage3_final_release.py check \
  --reviewed-policy /home/ubuntu/ee599/mopd-mechanistic/host-logs/stage3-final-release-policy.json \
  --reviewed-policy-sha256 "$STAGE3_FINAL_REVIEWED_SHA"
```

The actual launch uses the same arguments with `run` instead of `check`, in
one dedicated host tmux session, with a new console log. The coordinator's
create-only claim is `host-logs/stage3-final-release/started.json`. Don't
launch the unchanged wrapper or another final coordinator in parallel. A
stopped claim, missing evidence or established earlier claim is never
overwritten.

## What the policy releases

The coordinator waits for the exact recovered A/B development and readiness
producer and verifies all nine primary development results, both A/B dev
results, their routing and verified training archives, the terminal recovered
LoRA/C101 cloud pair and the immutable development-only winner. The roster
is three baselines, the four specified original C candidates and both matched
controls. The only tenth finalist is the selected higher-rate H2 variant if
the frozen rule selects it. Each finalist uses the unchanged R3 runtime and
decoder with 901 questions, 1,321 responses and 42 chunks across all four
strata. Paired intervals use 2,000 question-cluster bootstrap draws stratified
by benchmark.

The coordinator checks free durable space above the aggregate projection and
may wait with no lease held. The projection retains at least 1 GiB per
finalist plus 1 GiB for shared reporting and a **separate 4 GiB free floor**.
Existing tmpfs and host/cgroup headroom checks are not replaced. Producer and
capacity wait is bounded to 24 hours from the coordinator claim.

The release journals are durable, fsynced, exclusive and external to the
frozen wrapper.

1. `01-intent-release.json` binds actual completed-dev readiness, all exact
   checkpoints, cost and the independently predicted whole spec. Only then
   does the frozen child compute its CPU protocol-only preview without the
   dataset pathname.
2. `02-preview-release.json` binds preview source log and preview document.
   Only then can the unchanged roster validator resolve/stat the exact sealed
   pathname for metadata/alias validation during the freeze. Neither the
   preview nor the freeze opens the final dataset contents.
3. `03-whole-spec-release.json` binds the exact never-before-written whole
   spec, frozen receipt, freeze log, preview ancestry and independently
   reviewed prospective policy. Only after this receipt is durable can the
   frozen runner open the dataset contents and generate or compute grades.
4. `04-clean-continuation-release.json` exists only for one exact frozen
   evaluator-recognized boundary. Independent verification checks the exact
   pause, phase, log, unchanged read-only model/scratch and committed chunk
   hashes plus the earlier verified finalist results and archives. No outer
   timeout, signal, unrecognized error or second pause authorizes a retry.

Only a verified code-zero full result can produce a completion handoff. The
coordinator re-verifies all canonical model and evaluation backups, raw chunks
and request/response coverage after the frozen wrapper's own independent
checks. No metrics are used to prune, reorder or change final models.

## Operating bounds and monitoring

Per-evaluator bound is 6 h, the development-derived active planning
projection must be at most 36 h, the initial operational bound at most 72 h,
and the one recognized clean continuation at most 10 additional h for
revalidation and completion/backup of its paused finalist. The later planned
finalists remain under the total active bound, at most 82 h. The monitored
clocks are stop limits, not ETA. Readiness wait, free-space wait and
metadata-only preview/freeze are independently bounded. The final active
limit also covers independent continuation and post-run custody checks.

The frozen runner owns and forwards its GPU lease. On outer error, the
coordinator allows the runner's normal clean-stop handler to finish, tracks
exact descendants via process identities and pidfds, then records any
unresolved GPU lease or worker. It never uses names to kill unrelated
processes. Timeout/cancellation is still a stopped attempt even if an
interruption receipt was written.

Watch `AGY_CAMPAIGN_STATUS.md` or
`host-logs/stage3-final-release/status.json` for phase, capacity, completed
finalists and visible raw chunks. These report no intermediate final grades.
On failure use the exclusive `stopped.json`, child console and any
`*.stop.json` lease/worker custody receipts. On success use the exclusive
`complete.json` and `AGY_FINAL_RESULTS.md` with aggregate results, paired
intervals, denominators, raw trajectory and backup links, timing, observed
generation diagnostic counts, limitations and retained earlier failure
lineage. This is a local machine-generated, reviewable handoff.

## CPU-only checks

```bash
python3 -B -m unittest discover -s ../.tools/tests -p test_stage3_final_release.py -v
python3 -B -m unittest discover -s tests -p test_local_stage3_controls_final.py -v
```

Fixtures use synthetic 901-question/1,321-response result shapes and fake
children. The watchdog fixture creates only local CPU sleep processes to
prove ownership across nested sessions. None uses the sealed final dataset
or a GPU.
