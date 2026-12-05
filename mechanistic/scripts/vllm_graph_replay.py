"""Proof of actual vLLM v2 FULL_DECODE_ONLY replay for the graph R2 profile."""
from collections import Counter
import os

if __package__:
    from . import vllm_token_worker_3090_graph_r2 as reference
else:
    import vllm_token_worker_3090_graph_r2 as reference

GRAPH_ENV = {"VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1"}
CAPTURE_SIZES = tuple(reference.GRAPH_CONFIG["cudagraph_capture_sizes"])
HOOK = "vllm.v1.worker.gpu.cudagraph_utils.ModelCudaGraphManager.run_fullgraph"
MIN_KV_TOKENS = 16 * 10240


def enable_environment():
    # Set before importing vLLM; mirror graph R2's isolated worker.
    os.environ.update(GRAPH_ENV)


def check_startup(proof):
    if (proof["graph_config"] != reference.GRAPH_CONFIG or proof["hook"] != HOOK
        or type(proof["captured"]) is not int or proof["captured"] < len(CAPTURE_SIZES)
        or type(proof["cache_capacity_tokens"]) is not int or proof["cache_capacity_tokens"] < MIN_KV_TOKENS):
        raise ValueError("Graph R2 startup mode, capture count or KV capacity differs")


def check_replay(proof, single_decode=False):
    counts = proof["replay_sizes"]
    if (proof["hook"] != HOOK or type(proof["full_replays"]) is not int or proof["full_replays"] < 1
        or not isinstance(counts, dict) or not counts
        or any(k not in {str(n) for n in CAPTURE_SIZES} or type(v) is not int or v < 1 for k, v in counts.items())
        or sum(counts.values()) != proof["full_replays"]
        or (single_decode and (proof["full_replays"] != 1 or counts != {"1": 1}))):
        raise ValueError("No valid actual v2 FULL graph replay proof")


class Recorder:
    """Count only successful replays in the in-process GPU runner."""
    def __init__(self):
        from vllm.compilation.counter import compilation_counter
        from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

        self.counts = Counter()
        self.manager = ModelCudaGraphManager
        self.original = self.manager.run_fullgraph
        self.compilation_counter = compilation_counter
        self.prior_captures = compilation_counter.num_cudagraph_captured

    def __enter__(self):
        def track(instance, desc):
            out = self.original(instance, desc)
            self.counts[str(desc.num_tokens)] += 1
            return out
        self.manager.run_fullgraph = track
        return self

    def __exit__(self, *_):
        self.manager.run_fullgraph = self.original

    def startup(self, engine_config):
        config = engine_config.compilation_config
        capacity = engine_config.cache_config.kv_cache_size_tokens
        captured = self.compilation_counter.num_cudagraph_captured - self.prior_captures
        reference.verify_graph(config, capacity, captured)
        observed = dict(mode=config.mode.value, cudagraph_mode=config.cudagraph_mode.name,
                        cudagraph_capture_sizes=config.cudagraph_capture_sizes,
                        max_cudagraph_capture_size=config.max_cudagraph_capture_size,
                        cudagraph_num_of_warmups=config.cudagraph_num_of_warmups,
                        cudagraph_specialize_lora=config.cudagraph_specialize_lora)
        proof = {"graph_config": observed, "captured": captured, "cache_capacity_tokens": capacity, "hook": HOOK}
        check_startup(proof)
        return proof

    def reset(self):
        self.counts.clear()

    def proof(self, single_decode=False):
        result = {"hook": HOOK, "full_replays": sum(self.counts.values()), "replay_sizes": dict(self.counts)}
        check_replay(result, single_decode)
        return result
