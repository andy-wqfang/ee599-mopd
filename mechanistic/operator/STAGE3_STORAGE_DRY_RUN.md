# Stage 3 storage audit and dry-run choices

This is an audit, not an execution record. No candidates, caches, package trees, models or source files were deleted, linked, or rewritten. All size figures use GiB unless indicated otherwise. The actual sealed input was not opened, read, statted, or hashed. The current experiment, RTX 3090 runtime/cache, Colab CLI install, retained model files, all current checkpoints, all source and historical reconstruction bundles, and unrelated project working trees are outside the cleanup scope.

## Required free space

The frozen wrapper charges at least **1 GiB per model**, plus a **1 GiB cohort/report overhead**, plus **4 GiB of retained durable free space**. This is **14 GiB for 9 models or 15 GiB for 10**, after the outstanding checkpoint downloads and remaining dev artifacts are on disk. Completed MixSFT, C100 at (1e-6), and C000 at (1e-6) each price at the exact 1 GiB per-model floor with the wrapper's observed-development byte and token formula. This does not replace the final per-model projection for all finalists.

Use **18 GiB now** as a minimum planning target for the ten-model possibility and 3 GiB of remaining C101/matched archive transfers. Keep additional margin for remaining Stage 3 dev logs and artifacts. An archive allowance of 2–3 GiB is a projection, not an observed bound. Recheck the filesystem after each approved stage and again before any future final release. Do not lower the 4 GiB floor or change the frozen formula.

## Measured reclaim forecast

The audit measured **10.363 GiB free**. Keeping the nine required historical adapters and their separate tokenizers, the reviewed scope can reclaim **7.991 GiB**, reaching **18.354 GiB now** and **15.354 GiB after 3 GiB of pending archives**, before additional dev logs. The exact [candidate scope for root review](stage3-storage-cleanup-candidates-for-review.json) is separate from the full read-only inventory.

| Stage | Physical GiB | What would be removed |
| --- | ---: | --- |
| Regenerable caches and duplicate installer media | 3.116 | 49 self-contained Conda cache packages (1.134), 12 uv extracted wheel cache groups (0.938), npm content cache (0.687), pip HTTP download cache (0.055), and three installer archives (0.302) |
| Closed engineering pilots | 1.240 | Nine terminal one-batch pilot adapter tensors and one pilot optimizer |
| Nonfinal historical seed-17 weights | 2.704 | 18 nonfinal tensors plus the six 000/100 comparison tensors, if needed |
| Duplicate tokenizers beside pruned weights only | 0.529 | 33 old tokenizer copies. Nine independent tokenizers remain with the nine retained checkpoints |
| Known stale temporary cache and build media | 0.401 | The Team8 wheel extraction cache and three exact PCH/install files, if needed |

Without the last temporary-cache stage, the projection is **17.952 GiB now** or **14.952 GiB after 3 GiB**. Do not assume that narrower scope clears the ten-model floor. If actual archive sizes are smaller, omit unnecessary fallback steps. The package cache forecast counts only blocks without links outside the candidate root, not apparent cache size or available package installer totals.

## Scope and order

1. **Regenerable caches and duplicate installers first.** Independent cache trees can be reclaimed without uninstalling their packages. Use the inventory's exact trees and retained-hardlink check, not the aggregate `du` of uv or conda. Do not clear all `uv` or `conda` caches wholesale. The compiler/runtime cache under `/home/ubuntu/ee599/.tools/vllm032-venv/pilot-cache` is specifically excluded. The home Hugging Face cache is 164 KiB with no model weights. Home torch/vLLM/Triton/torchinductor cache directories are absent, and legacy `~/.triton/cache` is 8 KiB.

2. **Completed engineering pilots and genuinely nonfinal legacy weights next, if still short.** Preserve all run status, manifests, validation and checkpoint receipts, config, tokenizer assets, raw training logs, trajectories, and dev results. The engineering option removes only the nine explicitly listed pilot adapter tensors and the single remaining pilot optimizer state. Eight other engineering optimizer files had already been independently archived off-host and removed in November. The remaining `pilot-C111-r2` optimizer is not claimed to have another copy. Removing it ends exact resume. Removing any adapter ends immediate weight reload unless independently backed up elsewhere.

3. **Old final anchors and selected extension stay.** The historical seed-17 final protocol needs the A/B/C `sgr111` anchors and the selected extension triplet. The nine complete extension summaries reproduce `proximal-alpha0p3` mean 0.359375, `group4-contrastive` mean 0.338542, and `group4-control` mean 0.317708 under the old cross-arm rule. Keep the proximal triplet and the nominated A/B/C core `sgr101` triplet regardless of budget. The six core `sgr000`/`sgr100` seed-17 comparison adapters are optional fallback candidates only if more space is essential. Current mechanistic Stage 1 uses separate seed-29 assets, which remain untouched. All 33 historical screen runs and 48/48-response dev summaries were verified. We never drop any old screen measurement.

4. **Remove a byte-identical tokenizer copy only beside an already pruned weight.** No hardlink consolidation is needed. The nine retained checkpoints keep their own tokenizer files and inode identities. The 33 other tokenizer paths have identical bytes to each retained tokenizer, and none of the 33 paths is named by a checked freeze. Their original hashes and metadata are recorded. If a removed legacy tokenizer is ever independently needed, the retained copies supply verified identical bytes. No current model, active evaluation or frozen-file path is involved.

5. **The stale non-EE temporary cache and compiler files are optional margin, not core scope.** `/tmp/team8-uv-cache` is an October package extraction cache. The two November `wp_pch_*` precompiled headers and November Omni package ZIP are regenerable temporary files, not working-tree or result files. They must receive an explicit scope check and a live host open-file check before use. The legacy `/tmp/mopd-review-uv-cache` shows 255 MiB with `du` but is mostly hardlinked and yields only a few MiB.

## Approval and operational checks

The [machine manifest](stage3-storage-dry-run.json) supplies absolute filenames, SHA-256, sizes and inode/link information for every candidate checkpoint, duplicate tokenizer and standalone installer/temp file. Cache-directory rows bind the entire file-tree and symlink inventory by SHA-256 and report only blocks with no links outside the tree. The legacy and current freeze/launch/approval files checked are listed in that same manifest. The separate scope explicitly includes no active pipeline or final-spec files.

Before executing any root-approved stage, recheck exact SHA, identity, link counts, canonical paths, and the **real host** open files and process mappings. The sandbox only sees its own PID namespace. Do not touch candidates referenced by any current runtime, recent temporary claim, or newly published freeze receipt. The audit tracks installed-runtime symlinks and `.pth` checks, but the host should also confirm no package manager is active. Execute only the approved list, not broad globs. Record post-action free bytes and actual removals or tokenizer consolidations separately. Do not execute speculative fallback items because they appear in this dry-run inventory.

## Exact restricted execution scope

The [guarded allowlist](stage3-storage-cleanup-allowlist.json) supersedes the broader candidates for execution. It excludes all three Omni ZIP and IsaacLab precompiled-header files. It includes the exact Team8 temporary wheel extraction tree only if the host preflight confirms that there are no package-manager, installed-runtime or open-file references. It measures **7.826 GiB** across the permitted scope, projecting **18.189 GiB free** before pending downloads from the audit baseline.

From the actual host terminal, verify the reviewed executable and allowlist SHA-256, then run the checker. It validates protected approval and freeze material and fingerprints the retained historical files without removing anything.

```bash
executor=/home/ubuntu/ee599/.tools/apply_stage3_storage.py
PYTHONDONTWRITEBYTECODE=1 python3 "$executor" --check \
  --reviewed-plan-sha256 "$reviewed_allowlist_sha"
```

The checker prints the digest of its new pinned `stage3-storage-cleanup-check.json`. Independently review it before executing the same plan. There is no offline sandbox bypass and no automatic retry.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 "$executor" --execute \
  --reviewed-plan-sha256 "$reviewed_allowlist_sha" \
  --reviewed-check-sha256 "$reviewed_host_check_sha"
```

The executor checks again before removal, journals each removal, records a tombstone only in affected old checkpoint directories, and revalidates the retained historical evidence and protected approval files afterwards. Use `stage3-storage-cleanup-execution/complete.json` and its separately hashed journal for actual counts and free bytes. A failed or interrupted execution retains its claim and partial journal. Inspect it without relaunching.
