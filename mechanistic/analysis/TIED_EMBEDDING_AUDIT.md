# Tied embedding audit

This is a structural check of a packed full-training export against the immutable MixSFT student. It authenticates the base with the pinned model lock and the checkpoint with the independently recorded pack-receipt digest. The pack receipt also authenticates `resolved_config.json`, which supplies the `freeze_embeddings` setting. It does not load a model, run inference, restore a delta, or access any dataset.

Start only after the checkpoint controller has verified a private, read-only reconstruction. Use one checkpoint at a time and leave cleanup to the controller. The command reads the verified input files end to end for hashing, then walks the tied matrices in CPU row chunks. The report path must be new and outside both model directories.

```bash
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' nice -n 10 \
  /home/ubuntu/ee599/mopd-experiments/.venv/bin/python \
  /home/ubuntu/ee599/mopd-mechanistic/analysis/audit_tied_embeddings.py \
  --base /home/ubuntu/ee599/mopd-pilot/models/student \
  --checkpoint "$verified_checkpoint_dir" \
  --pack-receipt "$source_pack_receipt" \
  --pack-receipt-sha256 "$independently_recorded_pack_sha256" \
  --resolved-config "$verified_resolved_config" \
  --output-json "$new_local_report"
```

Use a digest from an independent trusted verification record. Computing the expected digest from the receipt being checked does not authenticate it.

The audit requires both HF configs to declare tied word embeddings and verifies bitwise agreement wherever both tied names are serialized. It checks the complete matrix and reports rows `128002`, `128003`, `128012`, `33413`, and `198`. Changed-element counts compare stored bits, including signed zero. Numeric update statistics use float64 arithmetic, with relative L2 normalized by the corresponding base norm. A frozen export passes only on whole-matrix bitwise equality. A verified frozen mismatch writes a diagnostic JSON and exits `2`. Invalid evidence or other errors exit `1` without a completed report. Unfrozen results are descriptive, even if no elements changed.

The endpoint comparison does not isolate a causal output-row effect. The parameters also serve as input embeddings, and the rest of the model can change hidden states.
