# Local RTX 3090 development timing pilot

This uses the same 64-request development-only roster as the A100 timing pilot. It has a separate protocol and runtime identity for an RTX 3090 24 GiB, vLLM 0.32.0, Torch 2.13.0+cu130 and CUDA 13.0. Both A100 0.34 sources remain unchanged.

Wait for local Stage 1B to finish and the RTX 3090 to become idle. Use the separate wheel environment installed and checked by the local controller. The original HF interpreter retains the tokenizer and verifier.

```bash
cd /home/ubuntu/ee599/mopd-mechanistic
work=/home/ubuntu/ee599
export NLTK_DATA=/home/ubuntu/.mopd-nltk-data
"$work/mopd-experiments/.venv/bin/python" -u scripts/vllm_dev_timing_3090.py \
  --model "$work/mopd-pilot/models/student" \
  --tokenizer "$work/mopd-pilot/models/student" \
  --upstream-root "$work/mopd-experiments/vendor/open-mopd" \
  --vllm-python "$work/.tools/vllm032-venv/bin/python" \
  --output "$work/mopd-mechanistic/evals/vllm-dev-timing-3090/MixSFT" \
  --max-wall-seconds 1200
```

Add `--prepare-only` to produce the request manifest without GPU use, then run with `--resume` on that exact output path. An uninterrupted first launch does not need either flag. Use a fresh output path for an alternate model or after a worker error.

- At most 16 sequences run actively, even though the worker submits the same two ordered 32-request domain chunks. It uses eager FlashAttention, no prefix cache, and a .88 device-memory target. The 10,240 model-token window preserves the full 2,048-prompt plus 8,192-math cap. At 16 fully resident max-length trajectories the BF16 KV payload would be 11.25 GiB, plus weights, allocation and scheduler overhead. Check the profiled capacity, observed peak and preemptions. The scheduler bound alone is not proof of worst-case residency.
- vLLM 0.32 supports explicit BF16 KV in FlashAttention on Ampere. The worker validates the actual BF16 KV specs, requires exactly EOS 128012, then checks uncapped EOS, EOS exactly at cap and a retained non-EOS special token at cap before timing. [Cache schema](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/config/cache.py) · [FlashAttention backend](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/attention/backends/flash_attn.py) · [Stop logic](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/core/sched/utils.py)
- Native LoRA uses the same provenance flags as the A100 pilot. On-disk FP32 LoRA tensors are cast to BF16. Successful loading and a returned LoRA identity are not proof of parity with HF/PEFT. Confirm actual adapter behavior and test a restored full checkpoint on dev before making a cohort decision.
- Compare timing, completion lengths, stops and generated tokens per second. HF and vLLM use different seeds and kernels. If adopted later, all finalists and dev comparisons needed for scientific claims must use one frozen local protocol. Do not mix local vLLM, A100 vLLM and HF scores or infer full-cohort reliability from one model. No sealed input is read by this pilot.

See [the A100 pilot documentation](VLLM_DEV_PILOT.md) for the raw/chunk, restart and independent grading artifacts. The local profile has passed CPU contract tests and real canonical MixSFT prompt preparation. Stop checks, throughput, cache residency and LoRA numerical behavior still require a real local run.
