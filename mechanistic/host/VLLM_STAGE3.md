# Prospective local vLLM Stage 3 cohort

The evaluator offers two distinct profiles on the same RTX 3090 and isolated vLLM 0.32/Torch 2.13.0+cu130 environment. Both admit 32 requests per ordered domain chunk, schedule at most 16, and use FlashAttention with BF16 weights, verified BF16 KV, and no prefix caching.

- `vllm-0.32.0-cu130-rtx3090-stage3-v1` is eager.
- `vllm-0.32.0-cu130-rtx3090-full-decode-graph-r2-stage3-v1` implements the exact R2 graph settings, including FULL_DECODE_ONLY, widths 1/2/4/8/16, graph memory profiling and one warmup. It requires observed captures, at least 163,840 post-capture KV tokens, actual v2 FULL replays and measured zero preemptions for every committed chunk. Startup evidence and per-chunk replay widths are archived and revalidated during grading and reporting.

Neither profile promotes old HF or timing-pilot rows to production. Do not adopt Graph R2 until its complete 64-request MixSFT gate passes with no preemptions, then complete the matching-profile numerical native-LoRA test, restored full-checkpoint test and a controlled GPU restart. Freeze one profile for the entire scored cohort.

Use the original HF environment for the tokenizer and grader. Keep its working NLTK data location and canonical vendor checkout. Confirm the GPU is free before any worker invocation. The worker independently rejects compute contention. Record the scoped compiler-wrapper SHA-256 and keep its installed wheel receipt. The exact package versions, compiler, GPU/driver, tokenizer, verifier, evaluator and report sources are hashed.

Restore each full candidate into a fresh, private scratch directory and verify its archive and `validate_run` receipt there before launch. Keep that directory, the base and any adapter immutable until the worker exits (including after interruption if planning to resume). Do not overwrite, merge, relink, relocate or clean these paths mid-run. The evaluator checks file/directory fingerprints around hashing, model load, and the first native-adapter request. These checks detect ordinary races. They do not substitute for having no concurrent writers.

## Development

Use only the canonical 256-row development file, verified before any data read. Create and externally pin a dev spec with the same `stage`, `engine_profile`, `data`, `data_sha256` and `candidates` keys as the report spec. A baseline entry includes `kind`, `evaluation` and the independently pinned `model_files`. A trained entry includes `kind`, `evaluation`, `run_id`, `validation`, `validation_sha256` and `frozen_config_sha256`. A LoRA also includes its pinned base `model_files`. Before generation, the active candidate must match the frozen bytes and compatible validation receipt. The original dev spec SHA is retained for audit. Later dev reports can add candidates without rerunning a baseline if its scientific identity, name, protocol, data, runtime and request plan still match.

```bash
export NLTK_DATA=/home/ubuntu/.mopd-nltk-data
"$HF_PYTHON" -u scripts/evaluate_vllm_stage3.py \
  --stage dev --data /home/ubuntu/ee599/mopd-mechanistic/data/dev.jsonl \
  --data-sha256 1e50259d4c789cf5f3ae3bb57e6e1a9ef08f62e136808aa929457a366db2eb25 \
  --compiler-sha256 "$PINNED_COMPILER_SHA" --tokenizer "$STUDENT" --model "$CANDIDATE_MODEL" \
  --upstream-root "$UPSTREAM" --vllm-python "$VLLM_PYTHON" \
  --dev-spec "$DEV_SPEC" --dev-spec-sha256 "$DEV_SPEC_SHA" --candidate "$NAME" \
  --output "$EVALUATION" --max-wall-seconds 3600
```

To test the graph profile, explicitly pass `--engine-profile vllm-0.32.0-cu130-rtx3090-full-decode-graph-r2-stage3-v1` and use a new matching spec and output path. Preview and final use that same flag if the graph profile is frozen.

For native LoRA add `--adapter`, `--adapter-expected-base` (the original PEFT training-base string) and `--adapter-base-sha256` (the independent full file-inventory digest of the exact restored base). Native execution casts FP32 adapter tensors to BF16. The next-token sanity script compares HF baseline, HF adapter FP32, HF adapter BF16, native baseline and native adapter BF16 on fixed dev contexts. This distinguishes casting from engine effects. For graph sanity pass the same graph profile flag to `scripts/check_vllm_lora_sanity.py`. It verifies a width-one FULL replay for the second position of every probe, then compares effect deltas only where the native base and adapter emitted the exact same first token. Divergent prefixes are counted and excluded. Nonzero effects do not prove numerical equivalence.

## Final freeze and custody

Final access requires the externally recorded exact whole finalist spec SHA and the selected candidate name. The spec must additionally freeze `protocol_sha256` and `runtime_sha256`, and each trained candidate needs `archive_receipt` and `archive_receipt_sha256` linked to its independent `validate_run.py` receipt. All frozen candidates' validation and pack receipts are checked before opening final data. Only the active candidate's model needs to be restored. Final report rechecks the frozen roster, report source and validators before reading data and requires the complete same-profile request plan across models.

Use `--protocol-preview --stage final --data-sha256 <independently-pinned-digest>` with tokenizer, upstream and compiler pins to obtain the prospective protocol hash without opening scored inputs. The expected runtime SHA is the canonical object hash of a completed **production-profile dev** `runtime.json`, not its file hash or a timing-pilot runtime. Runtime mismatch aborts before model generation. Once separately authorized and frozen, replace the development flags with `--stage final --frozen-final-spec` and `--frozen-final-spec-sha256`, together with the frozen data path/digest and candidate. Preview does not authorize final access.

## Interruption, report and backup

`--prepare-only` commits the tokenizer plan without launching the GPU. Resume it, or a recorded bounded interruption, with `--resume` and identical inputs. An error or unaccounted process death is terminal for that directory. Committed chunks are never regenerated. `--grade-only` checks complete raw coverage and uses the original tokenizer/verifier without GPU use. It still requires the same model artifacts and source pins for identity. Each engine startup checks actual BF16 KV, effective EOS 128012, an EOS before cap, EOS exactly at cap and an added non-EOS special token. Its synthetic prompt is separate from scored data.

The four standard output files are accompanied by the tokenizer `request-plan.json`, atomically committed raw chunks, per-startup evidence, state and interruption receipts. `summary.json` separates the current invocation wall time, grading time, and cumulative exact committed chunk metrics. Interrupted uncommitted work is not claimed as generated tokens.

Run `scripts/report_results.py --spec ... --output ...` for development and add the independent `--frozen-final-spec-sha256` for final. Do not pool HF batch seeds with vLLM request seeds. The raw request seed is derived from seed 1701 and canonical request ID, not from a shared batch stream.

After completion, `scripts/backup_vllm_stage3.py --evaluation ... --output /separate-storage/new-evaluation.tar.gz` writes a no-clobber archive. It verifies the decompressed bytes of every entry, including raw token chunks and their evidence, and prints the archive SHA-256. Preserve the frozen spec and external receipts separately. Final raw output embeds scored prompt and trajectory content and belongs only in authorized storage.
