# EE599: Multi-teacher on-policy distillation

Single-GPU experiments studying how token-share balancing and parameterization
(LoRA versus full-weight updates) affect transfer from math and
instruction-following teachers into one SmolLM3-3B student. This is a two-domain,
resource-constrained adaptation of Open-MOPD, not a claim to reproduce its
published three-domain benchmark results.

Team: Wenqu Fang (20220827), Jieon Ahn (20220389), Inhyeok Choi (20255422).

## Where code and checkpoints live

| Location | Contents | Persistence |
| --- | --- | --- |
| This private GitHub repository | Source, pinned configurations, development data, notebook | Survives a Colab runtime ending |
| `/content/ee599-mopd` | Working copy of this repository | Temporary runtime disk |
| `/content/ee599/models` | Pinned student and two teacher snapshots | Temporary; download again on a new VM |
| `/content/ee599/runs/<run>` | Active logs and checkpoints | Temporary; back up while training |
| `MyDrive/ee599-mopd/runs/<run>` | Verified checkpoint backups and logs | Persistent Google Drive storage |

The Colab Files sidebar exposes runtime files. Open Drive in your browser to
access persistent backups after a runtime ends. Keep the source archive in
`MyDrive/ee599-mopd/ee599-mopd-source.tar.gz` too. GitHub holds source; model and
optimizer weights are excluded from Git.

## Mechanistic follow-up

The separate `mechanistic/` source studies interference at the shared think-token
transition. On A100, the nine small Stage 1 pilots and the full-screen MixSFT
position-2 probe completed. See the [Stage 1 pilot readout](mechanistic/stage1/analysis-pilot/PILOT-READOUT.md)
and [full-screen MixSFT readout](mechanistic/stage1/analysis-full-a-initial/READOUT.md).
These are diagnostic measurements, not final held-out results or a complete full-screen roster.

The [A100 40 GiB resource pilot](mechanistic/analysis/stage2-pilot/README.md)
completed two batches, eight optimizer steps, and 64 trajectories. The verified
weights-only delta and raw trajectories are retained in the operator's local
workspace and excluded from Git. The full training grid has not run, and the
final test remains sealed. The source in this snapshot passed 46 local CPU tests.

See the [AGY handoff](mechanistic/AGY_HANDOFF.md), the [controller instructions](mechanistic/host/README.md),
and the [operations notes](mechanistic/host/ops/README.md) for scope, budgets, and recovery.
Historical and new model weights, live logs, and the sealed test are not published here.

## Start in Colab

Open or upload [notebooks/colab.ipynb](notebooks/colab.ipynb). Start with a CPU
runtime for setup. A private GitHub checkout needs your own GitHub authorization;
alternatively upload the source archive to `/content/ee599-mopd-source.tar.gz`.
The notebook validates and unpacks the archive without needing GitHub credentials.
Use the Google account holding the Colab Pro subscription for Drive consent too.

The notebook prepares dependencies and verifier resources, downloads pinned model
revisions when enabled, materializes a configuration, and runs resource checks.
Training, resume, and evaluation each require an explicit notebook switch.
Switching runtime hardware can replace the VM; rerun setup on its replacement.

For CLI control from the workstation, use the installed `google-colab-cli` with
the documented ADC authentication strategy:

```bash
colab --auth adc sessions
colab --auth adc usage
colab --auth adc new -s ee599 --gpu A100 --high-mem
colab --auth adc drivemount -s ee599
colab --auth adc url -s ee599
```

The `new` command allocates compute. Inspect actual hardware, system RAM, free
disk, and unit consumption before launching a study. `--high-mem` refers to host
RAM. Do not assume an A100 allocation has 80 GB VRAM. No GPU experiment launches
just by opening the notebook.

On a headless host without an OS keyring, use Google's ADC login:

```bash
gcloud auth application-default login --no-launch-browser --disable-quota-project \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
colab --auth adc usage
```

Enter the authorization code in the terminal. Credentials belong in the user's
credential store, never in this repository or notebook outputs. Drive mounting
has a separate interactive consent step.

## Source archive and file transfers

From a checked-out copy, package only Git-tracked regular files:

```bash
python scripts/bundle_source.py --output ../ee599-mopd-source.tar.gz
colab --auth adc upload -s ee599 ../ee599-mopd-source.tar.gz content/ee599-mopd-source.tar.gz
colab --auth adc ls -s ee599 content/ee599-mopd
```

Run the notebook's bootstrap cell after uploading. `SOURCE_MANIFEST.json` records
the exact source bytes and SHA-256 hashes. The CLI file paths omit the leading
slash, while notebook/Python filesystem paths include it.

To retrieve an individual result:

```bash
colab --auth adc download -s ee599 \
  content/ee599/runs/lora-C000-seed29/status.json ./status.json
```

For checkpoint directories, use Drive's browser/desktop sync, or archive the
chosen directory on the runtime and use `colab download` for that file. Verify
available local space before downloading a full optimizer checkpoint. Save and
verify outputs before `colab --auth adc stop -s ee599`, which releases the VM.

## Prepare and launch from the runtime terminal

Commands below run inside Colab, after the source is in `/content/ee599-mopd`:

```bash
cd /content/ee599-mopd
python -m pip install -r requirements.txt
python scripts/prepare_vendor.py
python scripts/prepare_models.py --models-root /content/ee599/models
python scripts/configure_run.py smoke
python scripts/train.py --config /content/ee599/runs/configs/smoke.json --validate-only
export NLTK_DATA=/content/ee599-mopd/.cache/nltk_data
python -u scripts/run_supervised.py \
  --config /content/ee599/runs/configs/smoke.json \
  --backup /content/drive/MyDrive/ee599-mopd/runs/smoke
```

The existing CUDA-enabled PyTorch installation is retained. The four study
templates are `lora-C000-seed29`, `lora-C100-seed29`, `full-C000-seed29`, and
`full-C100-seed29`. Each has eight rollout batches and 32 optimizer updates.
`C100` enables token-share balancing; `C000` disables it. Full-weight templates
use FP32 master weights/Adam states on CPU. The small smoke configuration tests
plumbing and cannot be compared as a scientific result.

See [PROVENANCE.md](PROVENANCE.md) for input provenance and methodological
differences. `screen.jsonl` is a 48-item subset of `dev.jsonl`; neither is a new
held-out test. Held-out benchmark data is intentionally outside this package.

## Monitoring and budget

The foreground supervisor emits a heartbeat every 30 seconds, writes
`supervisor.jsonl`, prevents simultaneous training jobs in the same runs root,
and backs up committed checkpoints. Use `scripts/monitor.py --run <directory>`
for a progress snapshot and `colab --auth adc usage` on the workstation for
account-level compute-unit balance and aggregate usage rate.

The supervisor observes a `STOP` file in the run directory and handles interrupt
signals. Graceful shutdown is best effort; abrupt VM deletion loses work after
the last verified backup. This workflow does not evade Colab time limits.

Before a study, measure a representative two-batch pilot, evaluation, and backup
time. Budget against the actual units/hour, including setup and transfer time;
reserve about 20 of the initial 100 units for recovery and final evaluation. The
CPU setup check is not a GPU fit or throughput measurement.

## Checkpoints, backup, and resume

Completed boundaries are `checkpoints/batch-00001`, etc. Training resume restores
weights, optimizer states, prompt sampling state, RNG state, and counters. It
verifies scientific settings, code, runtime dependencies, and input hashes, then
removes log tails beyond the committed boundary. It refuses weights-only or
incompatible checkpoints. A successful final boundary reuses the checkpoint
instead of saving a second giant copy.

Backup copies to a staging directory, verifies every file hash, then publishes
`BACKUP_COMPLETE.json`. It retains at least two verified Drive checkpoints and
coordinates with local pruning. Dot-prefixed `.partial` directories are not
recoverable checkpoints. The supervisor reports an error if its requested final
backup is not verified, even if training itself succeeded.

For a fresh VM, prepare the same code, model revisions, and dependencies; generate
the same configuration; restore and resume:

```bash
python scripts/configure_run.py lora-C000-seed29
python scripts/backup.py restore \
  --run /content/ee599/runs/lora-C000-seed29 \
  --backup /content/drive/MyDrive/ee599-mopd/runs/lora-C000-seed29
python -u scripts/run_supervised.py --resume \
  --config /content/ee599/runs/configs/lora-C000-seed29.json \
  --backup /content/drive/MyDrive/ee599-mopd/runs/lora-C000-seed29
```

On the same VM, use `--resume` without restoring. Remove a deliberate `STOP` file
before continuing. Portable state restoration does not guarantee bitwise GPU
identity across different hardware or nondeterministic kernels.

A full resumable checkpoint is about 40 GiB; the BF16 model alone is about 5.7
GiB. Local atomic replacement needs two payloads, and Drive retention can briefly
need three. Check both local disk and real Drive quota, not just mount-point disk
statistics. LoRA checkpoints are substantially smaller. These storage costs can
dominate a short full-weight pilot and must be included in timing.

## Validation and references

Run the CPU checkpoint/backup tests with `python -m unittest discover -s tests`.
They exercise state restoration, integrity failures, interrupted publication,
retention and log recovery. Hardware fit requires a separate GPU pilot.

- [Colab CLI](https://github.com/googlecolab/google-colab-cli)
- [CLI execution and timeouts](https://github.com/googlecolab/google-colab-cli/blob/main/docs/02_execution_and_interactive.md)
- [Colab resource and persistence limits](https://research.google.com/colaboratory/faq.html)
- [Open-MOPD](https://github.com/BytedTsinghua-SIA/Open-MOPD)

Training keeps generated responses in `rollouts.jsonl`; evaluation preserves
generated responses separately from scores. Report incomplete evaluations,
failed attempts, formatting failures, and backend differences alongside accuracy.
