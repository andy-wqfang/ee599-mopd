#!/usr/bin/env python3
"""Prepare, run, and grade the fixed vLLM 0.32 graph dev pilot on a local RTX 3090."""
from pathlib import Path

try:
    from . import vllm_dev_timing as shared, vllm_token_worker_3090_graph_r2 as local
except ImportError:
    import vllm_dev_timing as shared
    import vllm_token_worker_3090_graph_r2 as local


def main():
    # Bind an explicit alternate profile for this CLI invocation only. Reusing
    # the original CLI preserves its prompt/tokenizer/LoRA/grade/resume behavior
    # without altering either of the already-uploaded A100 sources.
    a100_worker = shared.worker
    prepare = shared.load_context

    def prepare_3090(args):
        manifest, tasks, tokenizer, verifier = prepare(args)
        protocol = manifest["protocol"]
        protocol["hardware"] = dict(local.HARDWARE)
        protocol["sources"]["local_driver"] = local.file_hash(Path(__file__))
        protocol["sources"]["a100_worker_helpers"] = local.file_hash(Path(a100_worker.__file__))
        manifest["protocol_sha256"] = local.object_hash(protocol)
        local.check_plan(manifest)
        return manifest, tasks, tokenizer, verifier

    shared.worker = local
    shared.load_context = prepare_3090
    try:
        return shared.main()
    finally:
        shared.worker = a100_worker
        shared.load_context = prepare


if __name__ == "__main__":
    raise SystemExit(main())
