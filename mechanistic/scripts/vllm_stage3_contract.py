"""Frozen local Stage 3 decoder contract, shared by worker, launcher and reporter."""
import re
from pathlib import Path

if __package__:
    from . import evaluate_domains as hf, vllm_graph_replay as graph, vllm_token_worker as raw, vllm_token_worker_3090 as local
    from .validate_run import check_inventory, is_sha, read_json, require
else:
    import evaluate_domains as hf
    import vllm_graph_replay as graph
    import vllm_token_worker as raw
    import vllm_token_worker_3090 as local
    from validate_run import check_inventory, is_sha, read_json, require

PROFILE = "vllm-0.32.0-cu130-rtx3090-stage3-v1"
GRAPH_PROFILE = "vllm-0.32.0-cu130-rtx3090-full-decode-graph-r2-stage3-v1"
PROFILES = (PROFILE, GRAPH_PROFILE)
VALIDATOR_SOURCE = Path(__file__).resolve().with_name("validate_run.py")
DEV_PATH = hf.ROOT / "data" / "dev.jsonl"
DEV_SHA = "1e50259d4c789cf5f3ae3bb57e6e1a9ef08f62e136808aa929457a366db2eb25"
ENGINE = {"profile": PROFILE, "version": local.VERSION, "settings": local.SETTINGS, "hardware": local.HARDWARE}
GRAPH_ENGINE = dict(ENGINE, profile=GRAPH_PROFILE, settings=graph.reference.SETTINGS)
BATCH = {"math": 32, "if": 32}
SEED_MODE = "sha256-canonical-json-root-and-request-id-first-15-hex"
TEMPLATE = {"enable_thinking": True, "max_prompt_tokens": 2048, "thinking_prefix_policy": "restore-template-think-prefix"}
SMOKE_IDS = [128000, 198]  # Fixed synthetic IDs, never a scored/held-out prompt.
ADAPTER = {"mode": "native-rank16-lora", "execution_dtype": "bfloat16", "checkpoint_cast": "FP32-to-BF16-if-needed"}
COMMON_ENV = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0", "PYTHONHASHSEED": "0"}
CHECKER_INPUT = "Preserve special tokens. Remove one confirmed terminal EOS and restore only exact template prefix."
RESUME = "Commit full chunks in order. Retry only the incomplete whole chunk after a recorded bounded interruption."


def engine_for(profile):
    require(profile in PROFILES, "Unsupported Stage 3 vLLM engine profile")
    return GRAPH_ENGINE if profile == GRAPH_PROFILE else ENGINE


def engine_environment(profile):
    return COMMON_ENV | (graph.GRAPH_ENV if profile == GRAPH_PROFILE else {})


def decoder_fields(stage, profile=PROFILE):
    require(stage in {"dev", "final"}, "Unknown Stage 3 split")
    return dict(stage=stage, engine=engine_for(profile), seed=1701, seed_mode=SEED_MODE, batch_sizes=BATCH,
                math_samples_per_prompt=1 if stage == "dev" else 8, if_samples_per_prompt=1,
                math_max_new_tokens=8192, if_max_new_tokens=1024, math_temperature=.6, if_temperature=1.,
                top_p=.95, top_k=20, stop_token_ids=[raw.EOS], sampling=raw.SAMPLING,
                stop_smoke=raw.STOP_SMOKE, smoke_prompt_token_ids=SMOKE_IDS, adapter_policy=ADAPTER,
                attention_backend_policy="FLASH_ATTN", allocator_environment=engine_environment(profile),
                checker_input=CHECKER_INPUT, resume_policy=RESUME, **TEMPLATE)


def validate_protocol(protocol, stage, data_sha):
    require(is_sha(data_sha) and protocol["data_sha256"] == data_sha
            and all(protocol[k] == v for k, v in decoder_fields(stage, protocol["engine"]["profile"]).items()),
            "Stage 3 vLLM decoder freeze differs")
    sources = protocol["sources"]
    require(set(sources) == {"orchestrator", "worker", "contract", "hf_helpers", "pilot_host_helpers",
                             "pilot_worker_helpers", "pilot_3090_helpers", "graph_replay", "graph_r2_reference",
                             "grader", "reporter", "training_validator"}
            and all(is_sha(v) for v in sources.values())
            and protocol["evaluation_code_sha256"] == sources["orchestrator"]
            and protocol["verifier_code_sha256"] == sources["grader"]
            and all(is_sha(protocol[k]) for k in ("chat_template_sha256", "tokenizer_vocab_sha256", "compiler_sha256")),
            "Invalid Stage 3 source, compiler or tokenizer provenance")


def validate_development_data(path, digest):
    require(path is not None and path.resolve() == DEV_PATH.resolve() and digest == DEV_SHA,
            "vLLM development must use the independently pinned canonical dev roster")


def validate_checkpoint_layout(artifact, kind):
    """Reject extra weights that vLLM's broader safetensors glob can load."""
    files, path = artifact["files"], Path(artifact["path"])
    weights = check_inventory(files, kind)
    observed = {p.name for p in path.iterdir() if p.suffix in {".safetensors", ".bin"}}
    require(weights == observed and all(name.endswith(".safetensors") and (path / name).is_file() for name in weights),
            "Checkpoint contains unpinned or non-safetensor weights")
    index = "model.safetensors.index.json" if kind == "full" else "adapter_model.safetensors.index.json"
    if index in files:
        mapping = read_json(path / index)["weight_map"]
        require(isinstance(mapping, dict) and set(mapping.values()) == weights, "Checkpoint index does not cover exactly pinned shards")
    else:
        require(not (path / index).exists(), "Unpinned checkpoint index")
    if kind == "lora":
        require(weights == {"adapter_model.safetensors"} and index not in files,
                "Native rank-16 LoRA requires one standard safetensors file")


def load_snapshot(path):
    """Detect ordinary concurrent changes around hashing and model loading."""
    if path is None:
        return None
    root = Path(path).resolve(strict=True)
    require(root.is_dir(), "Checkpoint load path must be a directory")

    def stamp(stats):
        return [stats.st_dev, stats.st_ino, stats.st_mode, stats.st_size, stats.st_mtime_ns, stats.st_ctime_ns]

    root_before = stamp(root.stat())
    entries = {item.name: [stamp(item.lstat()), stamp(item.stat()), str(item.resolve())] for item in sorted(root.iterdir())}
    require(root_before == stamp(root.stat()), "Checkpoint directory changed during load snapshot")
    return {"path": str(root), "directory": root_before, "entries": entries}


def verify_load_snapshot(artifacts, expected):
    observed = {key: load_snapshot(artifacts[key]["path"] if artifacts[key] else None) for key in ("model", "adapter")}
    require(observed == expected, "Checkpoint changed between validation and model load")


def build_plan(tasks, encoded):
    chunks = []
    for batch, _ in hf.planned_batches(tasks, BATCH, 1701):
        chunk = []
        for task in batch:
            ids, prefix, suffix = encoded[str(task["row"]["id"])]
            key = task["request_id"]
            chunk.append(dict(request_id=key, domain=task["row"]["domain"], row_sha256=task["row_sha256"],
                              sample_index=task["sample_index"], prompt_token_ids=ids,
                              prompt_token_ids_sha256=hf.object_hash(ids), seed=raw.request_seed(key),
                              checker_prefix=prefix, template_suffix=suffix))
        chunks.append(chunk)
    return chunks


def validate_plan(plan, manifest, tasks=None):
    require(hf.object_hash(plan) == manifest["request_plan_sha256"] and isinstance(plan, list) and plan,
            "Request plan checksum or inventory differs")
    expected_batches = hf.planned_batches(tasks, BATCH, 1701) if tasks is not None else None
    if expected_batches is not None:
        require(len(plan) == len(expected_batches), "Frozen request chunk count differs")
    seen, prompts, prior = set(), {}, 0
    for i, batch in enumerate(plan):
        require(isinstance(batch, list) and 1 <= len(batch) <= 32, "Invalid vLLM request chunk size")
        domain = batch[0]["domain"]
        rank = ("math", "if").index(domain)
        require(rank >= prior, "Chunk domain order differs")
        prior = rank
        if expected_batches is not None:
            require(len(batch) == len(expected_batches[i][0]), "Frozen chunk size differs")
        for j, request in enumerate(batch):
            ids, key = request["prompt_token_ids"], request["request_id"]
            raw.check_ids(ids, 2048)
            require(request["domain"] == domain and is_sha(key) and key not in seen
                    and is_sha(request["row_sha256"]) and type(request["sample_index"]) is int
                    and request["prompt_token_ids_sha256"] == hf.object_hash(ids)
                    and request["seed"] == raw.request_seed(key)
                    and isinstance(request["checker_prefix"], str) and isinstance(request["template_suffix"], str)
                    and (not request["checker_prefix"] or request["template_suffix"].endswith(request["checker_prefix"])),
                    "Invalid or duplicate planned vLLM request")
            identity = (ids, request["checker_prefix"], request["template_suffix"])
            require(prompts.setdefault(request["row_sha256"], identity) == identity, "One question has differing encoded prompts")
            seen.add(key)
            if expected_batches is not None:
                task = expected_batches[i][0][j]
                require((key, request["row_sha256"], request["sample_index"]) ==
                        (task["request_id"], task["row_sha256"], task["sample_index"]), "Canonical request order/identity differs")
    return plan


def validate_runtime(runtime, protocol):
    profile = protocol["engine"]["profile"]
    require(runtime["engine_profile"] == profile and "RTX 3090" in runtime["gpu"] and
            runtime["capability"] == [8, 6] and 23 <= runtime["gpu_total_bytes"] / 2**30 < 25
            and runtime["cuda"] == "13.0" and runtime["packages"]["torch"] == local.TORCH_VERSION
            and runtime["packages"]["vllm"] == local.VERSION and runtime["resolved_stop_token_ids"] == [raw.EOS]
            and runtime["compiler_sha256"] == protocol["compiler_sha256"]
            and all(isinstance(runtime[k], str) and runtime[k] for k in ("driver", "gpu_uuid", "python", "executable"))
            and all(runtime[k] == protocol[k] for k in ("chat_template_sha256", "tokenizer_vocab_sha256"))
            and all(is_sha(runtime[k]) for k in ("install_receipt_sha256", "torch_record_sha256", "vllm_record_sha256"))
            and all(runtime["environment"].get(k) == v for k, v in engine_environment(profile).items()),
            "vLLM runtime identity differs")
    return runtime


def committed(directory, manifest, runtime, plan, complete=False):
    mhash, rhash = hf.object_hash(manifest), hf.object_hash(runtime)
    found = sorted(directory.glob("raw-chunk-*.json"))
    require(all(p.is_file() and not p.is_symlink() for p in found)
            and {p.name for p in found} == {raw.chunk_path(directory, i).name for i in range(len(found))}
            and len(found) <= len(plan), "Unexpected or noncontiguous vLLM raw chunks")
    if complete:
        require(len(found) == len(plan), "Missing committed vLLM raw chunks")
    for i in range(len(found)):
        path = raw.chunk_path(directory, i)
        chunk = raw.checked_chunk(path, i, plan[i], mhash, rhash)
        require(type(chunk["generation_seconds"]) in (int, float) and chunk["generation_seconds"] > 0,
                "Invalid generation wall time")
        name = chunk["evidence"]["name"]
        require(isinstance(name, str) and re.fullmatch(r"evidence-[0-9]+\.json", name), "Invalid stop smoke evidence path")
        evidence_path = directory / name
        require(evidence_path.is_file() and not evidence_path.is_symlink()
                and hf.file_hash(evidence_path) == chunk["evidence"]["sha256"],
                "Missing or changed stop smoke and startup evidence")
        evidence = read_json(evidence_path)
        require(evidence["manifest_sha256"] == mhash and evidence["runtime_sha256"] == rhash
                and evidence["effective_stop_token_ids"] == [raw.EOS] and evidence["resolved_kv_dtype"] == "torch.bfloat16"
                and evidence["max_num_seqs"] == local.SETTINGS["max_num_seqs"]
                and type(evidence["native_adapter"]) is bool and evidence["native_adapter"] == bool(manifest["artifacts"]["adapter"])
                and evidence["smoke_prompt_token_ids"] == SMOKE_IDS
                and len(evidence["smoke_rows"]) == len(raw.STOP_SMOKE), "Runtime stop smoke or KV proof differs")
        if manifest["protocol"]["engine"]["profile"] == GRAPH_PROFILE:
            graph.check_startup(evidence["graph_startup"])
            graph.check_replay(chunk["graph_replay"])
            require(type(chunk["preemptions"]) is int and chunk["preemptions"] == 0,
                    "Graph R2 chunk lacks observed zero-preemption evidence")
        for row, (token, cap, finish) in zip(evidence["smoke_rows"], raw.STOP_SMOKE, strict=True):
            require(row["ids"] == [token] and raw.stop_classification(row["ids"], cap, row["engine_finish"], row["engine_stop"]) == finish,
                    "Runtime failed the boundary or special-token smoke")
        require(all(r["finish_reason"] in {"eos", "token_cap"} for r in chunk["rows"]), "Raw trajectory has a stop disagreement")
        yield i, chunk
