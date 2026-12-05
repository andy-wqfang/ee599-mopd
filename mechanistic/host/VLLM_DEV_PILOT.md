# Isolated vLLM decoder timing pilot

This is a **development-only timing path**. It pins the exact bytes of the 4-math × 8-draw plus 32-IF roster and has no dataset argument. It cannot produce a Stage 3 receipt or a result suitable for mixing with the HF evaluator. No sealed data is needed for any command here.

Use the A100 40 GiB only after its training or HF evaluator is idle. Before installing, check the driver, available disk and Python on the runtime. The official vLLM 0.34.0 CUDA wheel targets CUDA 13.0 with Torch 2.14.0 and supports Python 3.11–3.14. The installer creates a venv with `--without-pip` to avoid Colab's disabled `ensurepip`. It uses the original interpreter's existing pip 22.3 or newer with `--python` to target only the new venv. It records the installer pip version, full wheel URLs and SHA-256s plus package lock, and verifies imports with CUDA masked. It does not change training packages, start a GPU worker, or download checkpoints. The NVIDIA driver must independently support CUDA 13. [vLLM release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) · [Wheel metadata](https://pypi.org/project/vllm/0.34.0/) · [CUDA requirements](https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/cuda.txt)

On the Colab runtime, from the experiment worktree, set `HF_PYTHON` to the **original** evaluation interpreter, `STUDENT` to the local pinned MixSFT snapshot, `UPSTREAM` to the same local OpenMOPD checkout, and `NLTK_DATA` to the original evaluator's working data path. Reuse the HF evaluator's IFBench setup. Put `VLLM_VENV` and `PILOT_OUT` on local disk rather than a Drive mount.

```bash
nvidia-smi
df -h . /tmp
"$HF_PYTHON" host/install_vllm_pilot.py --venv "$VLLM_VENV"

pilot_args=(--model "$STUDENT" --tokenizer "$STUDENT" --upstream-root "$UPSTREAM"
            --output "$PILOT_OUT" --vllm-python "$VLLM_VENV/bin/python"
            --max-wall-seconds 900)
"$HF_PYTHON" scripts/vllm_dev_timing.py "${pilot_args[@]}" --prepare-only
"$HF_PYTHON" -u scripts/vllm_dev_timing.py "${pilot_args[@]}" --resume
```

The first pilot invocation can omit `--prepare-only` and `--resume` to avoid rehashing weights. Use `--resume` after a wall timeout or a controlled interruption to reuse previously committed whole chunks. Use `--grade-only` to regenerate graded artifacts without launching a GPU worker. The deadline bounds worker execution, including import and load. A failed worker is recorded and cannot be silently retried under the same output directory. Keep the partial files and worker logs. The worker explicitly forwards only a small allowlist of environment variables and does not inherit the original environment's Python paths, CUDA library overrides, NLTK configuration or auth tokens.

Native LoRA requires `--adapter`, its original PEFT `--adapter-expected-base` string and the independently verified `--adapter-base-sha256` for the training base. The base content digest printed by `--prepare-only` hashes the evaluator's sorted filename/size/SHA inventory without the machine-specific path. The adapter uses rank 16 BF16 execution. FP32 adapter tensors on disk are cast to BF16 by vLLM, which is not a claim of numerically identical PEFT execution. The worker validates the returned adapter ID. For any protocol decision, still check that the adapter changes deterministic outputs where the matching HF/PEFT adapter does, and test a restored full-weight checkpoint separately.

## Interpreting the output

- `pilot-manifest.json` records ordered tokenized prompts, canonical HF request IDs, independent request seeds and explicit decoding. It also records the local model and scorer inputs. `worker-runtime.json` captures the worker GPU, driver, CUDA and installed package identity. Preserve it with the install receipt.
- `stop-smoke-*.json` records three one-token forced cases using the first **dev** prompt. This is done before timed generation, separate from scores. In the pinned source, the scheduler checks stop token IDs before the length cap. The no-tokenizer detokenizer appends the returned IDs unchanged, including the terminal EOS. The worker checks that actual runtime behavior and asserts that effective configured stops are exactly token 128012. [Pinned scheduler](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/utils.py) · [Pinned detokenizer](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/detokenizer.py)
- `raw-chunk-*.json` records untouched generated token IDs and engine stop metadata in two ordered commits. `startup-*.json` records model startup, profiled cache block configuration and sampled device memory. `pilot-graded.json` and `pilot-summary.json` are separate outputs from the original tokenizer/verifier environment. Unscorable and stop-disagreement cases remain explicit.
- Join to the HF pilot by request ID and verify prompt-token hashes. Compare startup and per-domain wall time, observed generated tokens/second, sequence lengths, token-cap/EOS counts, preemptions and peak sampled device memory. NVML samples at 100 ms and may miss short spikes. Explicit eager, no-prefix-cache and scheduler settings are part of this pilot, not generic vLLM performance claims.
- The engines have the same numeric temperatures, caps and top-k/top-p but different kernels and random streams. HF seeds a batch and vLLM seeds each request. Do not compare trajectories bitwise or interpret score fluctuations as model improvements. Durable chunk replay is implemented and CPU-checked. GPU restart equivalence, native LoRA parity, worst-shape capacity and sealed-evaluation readiness are not established by this timing pilot.
