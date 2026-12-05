# Stage 2 on the allocated A100 40 GiB runtime

The allocation inventory reports an NVIDIA A100-SXM4-40GB with 39.4935 GiB visible VRAM, Linux MemTotal 87,528,500 kB (83.47 GiB), MemAvailable 85,340,224 kB (81.39 GiB), CUDA-enabled Torch 2.14.1+cu130 and Python 3.13.16. The observed rate was 9.59 CU/h. Check the live Colab counter and actual cgroup limit again before launch. Host-wide MemAvailable does not establish how much memory the job container can allocate.

The [two-batch pilot](configs/stage2-a10040-cpu/pilot-full-C100-lr1e6-seed29-b2.json) and [eight-batch roster](configs/stage2-a10040-cpu/roster.json) use the CPU fallback profile. Full-weight runs keep BF16 student weights and gradients on the GPU and FP32 MasterAdamW state on the CPU. They load one frozen teacher at a time rather than retaining a host copy of both, keep the student GPU-resident after initialization, and save a weights-only final export. LoRA runs use the original GPU optimizer and the same teacher reload policy. Attention remains on the existing NVIDIA SDPA path, with no new allocator override.

The expected static payload for an unfrozen full model is 34.37 GiB of CPU optimizer state plus host loader or export working memory. The unsharded weights-only export can add 5.73 GiB of CPU staging. GPU payload is about 11.46 GiB for student plus teacher scoring, or for student plus BF16 gradients. Activation, KV, temporary, and allocator overhead are not included. This is a credible fit for the reported inventory, not a measured fit. A cgroup limit below roughly 48 GiB needs a separate memory review before this pilot.

Run from the runtime source root after model and artifact setup. The training script caps the pilot at two complete rollout batches or 5,400 seconds including a 480-second checkpoint reserve. The full roster has eight batches per cell and a 7,200-second cap per run. These are stop bounds, not completion estimates or CU authorizations.

    python scripts/train.py --config configs/stage2-a10040-cpu/pilot-full-C100-lr1e6-seed29-b2.json --validate-only
    python -u scripts/train.py --config configs/stage2-a10040-cpu/pilot-full-C100-lr1e6-seed29-b2.json

A complete pilot should log fixed probes at batches -1, 0, and 1, perform eight optimizer steps, and leave a checkpoint under runs/pilot-full-C100-lr1e6-seed29-b2/checkpoints/final. The checkpoint must be packed against the pinned MixSFT snapshot and retained with its verification receipt. If the pilot is incomplete, preserve its useful logs, but do not treat it as a complete Stage 2 cell. Use measured batch time, CPU/GPU memory peaks, and observed CU rate to price continuation before dispatch.
