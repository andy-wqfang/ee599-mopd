#!/usr/bin/env python3
"""Resumable RTX 3090 Stage 3 generation, with the canonical local HF grader."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

if __package__:
    from . import vllm_stage3_contract as c, vllm_stage3_worker as worker, vllm_dev_timing as helpers
    from . import report_results as report
    from . import vllm_stage3_lease as lease
else:
    import vllm_stage3_contract as c
    import vllm_stage3_worker as worker
    import vllm_dev_timing as helpers
    import report_results as report
    import vllm_stage3_lease as lease

hf, raw, require = c.hf, c.raw, c.require


def source_hashes():
    paths = dict(orchestrator=__file__, worker=worker.__file__, contract=c.__file__, hf_helpers=hf.__file__,
                 pilot_host_helpers=helpers.__file__, pilot_worker_helpers=raw.__file__,
                 pilot_3090_helpers=c.local.__file__, grader=hf.ROOT / "src" / "verifiers.py",
                 reporter=report.__file__, training_validator=c.VALIDATOR_SOURCE,
                 graph_replay=c.graph.__file__, graph_r2_reference=c.graph.reference.__file__)
    return {name: hf.file_hash(path) for name, path in paths.items()}


def prepare_protocol(args):
    from transformers import AutoTokenizer
    from src.verifiers import Verifier

    require(c.is_sha(args.data_sha256) and c.is_sha(args.compiler_sha256), "Expected pinned data/compiler SHA-256")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    require(tokenizer.chat_template and tokenizer.eos_token_id == raw.EOS, "Tokenizer template or EOS differs")
    verifier = Verifier(args.upstream_root)
    sources = source_hashes()
    protocol = c.decoder_fields(args.stage, args.engine_profile) | dict(
        data_sha256=args.data_sha256, compiler_sha256=args.compiler_sha256, sources=sources,
        lease_source_sha256=hf.file_hash(lease.__file__),
        evaluation_code_sha256=sources["orchestrator"], verifier_code_sha256=sources["grader"],
        tokenizer_identity=hf.tokenizer_identity(args.tokenizer),
        chat_template_sha256=hf.object_hash(tokenizer.chat_template),
        tokenizer_vocab_sha256=hf.object_hash(tokenizer.get_vocab()),
        scorer_identity=hf.scorer_identity(args.upstream_root),
        grader_runtime=dict(python=sys.version, nltk_data=os.getenv("NLTK_DATA"),
                            versions={name: importlib.metadata.version(name) for name in ("transformers", "tokenizers")}))
    c.validate_protocol(protocol, args.stage, args.data_sha256)
    return protocol, tokenizer, verifier


def frozen_authorization(args, protocol):
    profile = protocol["engine"]["profile"]
    if args.stage == "dev":
        require(args.frozen_final_spec is None and args.frozen_final_spec_sha256 is None,
                "Do not pass final freeze options for development")
        c.validate_development_data(args.data, args.data_sha256)
        path, sha = args.dev_spec, args.dev_spec_sha256
        require(path is not None and c.is_sha(sha) and hf.file_hash(path) == sha,
                "Development evaluation requires a pinned candidate spec")
        spec, root = c.read_json(path), path.resolve().parent
        require(spec["stage"] == "dev" and spec["engine_profile"] == profile
                and spec["data_sha256"] == args.data_sha256 and (root / spec["data"]).resolve() == args.data.resolve()
                and spec.get("protocol_sha256", hf.object_hash(protocol)) == hf.object_hash(protocol)
                and isinstance(spec["candidates"], dict) and args.candidate in spec["candidates"]
                and (root / spec["candidates"][args.candidate]["evaluation"]).resolve() == args.output.resolve(),
                "Development spec differs from the requested candidate, data, protocol or output")
        return spec, root
    require(args.dev_spec is None and args.dev_spec_sha256 is None, "Do not pass dev authorization to final")
    path, sha = args.frozen_final_spec, args.frozen_final_spec_sha256
    require(path is not None and c.is_sha(sha) and hf.file_hash(path) == sha, "Final requires an external frozen roster/spec SHA")
    spec = c.read_json(path)
    root = path.resolve().parent
    report.validate_vllm_final_roster(spec, root)
    require(spec["stage"] == "final" and spec["engine_profile"] == profile
            and spec["data_sha256"] == args.data_sha256 and (root / spec["data"]).resolve() == args.data.resolve()
            and spec["protocol_sha256"] == hf.object_hash(protocol) and c.is_sha(spec["runtime_sha256"])
            and isinstance(spec["candidates"], dict) and len(spec["candidates"]) >= 2 and args.candidate in spec["candidates"],
            "Final freeze differs from requested data, protocol, runtime, or roster")
    expected = spec["candidates"][args.candidate]
    require((root / expected["evaluation"]).resolve() == args.output.resolve(), "Candidate output is outside the frozen roster")
    return spec, root


def prepare(args, protocol, tokenizer, verifier, spec, spec_root):
    from transformers import AutoTokenizer

    load_snapshot = {key: c.load_snapshot(getattr(args, key)) for key in ("model", "adapter")}
    native = tokenizer if args.tokenizer.resolve() == args.model.resolve() else AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False)
    require(native.eos_token_id == raw.EOS and native.get_vocab() == tokenizer.get_vocab()
            and native.special_tokens_map == tokenizer.special_tokens_map, "Model vocabulary or special tokens differ")
    model = helpers.check_model(args.model)
    c.validate_checkpoint_layout(model, "full")
    model_sha = hf.object_hash(model["files"])
    adapter = helpers.check_adapter(args.adapter, args.adapter_expected_base, args.adapter_base_sha256,
                                    model_sha) if args.adapter else None
    if adapter:
        c.validate_checkpoint_layout(adapter, "lora")
    artifacts = dict(model=model, model_content_sha256=model_sha, adapter=adapter,
                     adapter_expected_base=args.adapter_expected_base, adapter_base_sha256=args.adapter_base_sha256,
                     evaluated_adapter_policy=c.ADAPTER if adapter else None)
    c.verify_load_snapshot(artifacts, load_snapshot)
    if spec is not None:
        report.read_candidate_artifacts(spec["candidates"][args.candidate], artifacts, spec_root, strict_base=True)

    # First access to scored inputs is after every external final authorization,
    # identity and frozen protocol check. Preview never calls this function.
    rows = report.read_inputs(args.data, args.data_sha256, args.stage)
    records = hf.load_data(args.data, verifier)
    require(records == list(rows.values()), "Input changed during verifier preflight")
    tasks = hf.make_tasks(records, protocol["math_samples_per_prompt"])
    encode_args = SimpleNamespace(**c.TEMPLATE)
    encoded = {key: hf.encode_prompt(tokenizer, row, encode_args) for key, row in rows.items()}
    plan = c.build_plan(tasks, encoded)
    manifest = dict(schema_version=1, protocol=protocol, comparison_protocol_sha256=hf.object_hash(protocol),
                    artifacts=artifacts, artifact_load_snapshot=load_snapshot, request_plan_sha256=hf.object_hash(plan),
                    dev_spec_sha256=args.dev_spec_sha256,
                    dev_candidate_sha256=report.vllm_dev_candidate_sha(spec["candidates"][args.candidate])
                    if args.stage == "dev" else None,
                    frozen_final_spec_sha256=args.frozen_final_spec_sha256, candidate=args.candidate,
                    expected_runtime_sha256=spec.get("runtime_sha256") if spec is not None else None)
    c.validate_plan(plan, manifest, tasks)
    return manifest, tasks, plan


def grade(directory, manifest, plan, tasks, tokenizer, verifier, invocation_started=None):
    start = time.monotonic()
    runtime = c.validate_runtime(c.read_json(directory / "runtime.json"), manifest["protocol"])
    runtime_sha, manifest_sha = hf.object_hash(runtime), hf.object_hash(manifest)
    profile = manifest["protocol"]["engine"]["profile"]
    if manifest["protocol"]["stage"] == "final":
        require(runtime_sha == manifest["expected_runtime_sha256"], "Frozen runtime differs while grading")
    terminal, timing, task_for = {}, [], {task["request_id"]: task for task in tasks}
    target = directory / "responses.jsonl"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                     prefix="responses.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        for index, chunk in c.committed(directory, manifest, runtime, plan, complete=True):
            batch = plan[index]
            batch_ids = [r["request_id"] for r in batch]
            timing.append(dict(index=index, domain=batch[0]["domain"], generation_seconds=chunk["generation_seconds"],
                               generated_tokens=sum(len(r["generated_token_ids"]) for r in chunk["rows"]),
                               responses=len(batch), evidence=chunk["evidence"],
                               **{key: chunk.get(key) for key in ("device_peak_bytes_sampled", "preemptions",
                                                                "nvml_interval_seconds", "graph_replay")}))
            for req, response in zip(batch, chunk["rows"], strict=True):
                task = task_for[req["request_id"]]
                row, ids = task["row"], response["generated_token_ids"]
                text = tokenizer.decode(ids[:-1] if response["finish_reason"] == "eos" else ids, skip_special_tokens=False)
                checker = req["checker_prefix"] + text
                result = dict(response, request_seed=req["seed"], chunk_index=index, batch_request_ids=batch_ids,
                              engine_profile=profile, runtime_sha256=runtime_sha, manifest_sha256=manifest_sha,
                              row_sha256=task["row_sha256"], id=row["id"], domain=row["domain"], dataset=row.get("dataset"),
                              sample_index=task["sample_index"], request_status="resolved", attempt=1, prompt=row["prompt"],
                              prompt_tokens=len(req["prompt_token_ids"]), generated_tokens=len(ids),
                              max_new_tokens=manifest["protocol"][f'{row["domain"]}_max_new_tokens'],
                              raw_response=tokenizer.decode(ids, skip_special_tokens=False), response_without_terminal_eos=text,
                              checker_response=checker, checker_prefix=req["checker_prefix"],
                              generation_template_suffix=req["template_suffix"], verification=verifier.verify(row, checker).to_dict())
                del result["seed"]
                stream.write(hf.canonical(result) + "\n")
                terminal[req["request_id"]] = {k: result[k] for k in
                    ("verification", "finish_reason", "generated_tokens", "request_status")}
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    status = "complete" if all(r["verification"]["status"] in {"pass", "fail"} for r in terminal.values()) else "complete_with_errors"
    summary = hf.summary(tasks, terminal, terminal, manifest_sha,
                         time.monotonic() - (start if invocation_started is None else invocation_started), status)
    summary.update(engine_profile=profile, runtime_sha256=runtime_sha,
                   request_plan_sha256=manifest["request_plan_sha256"], responses_sha256=hf.file_hash(target),
                   grading_seconds=time.monotonic() - start, chunk_timings=timing,
                   total_committed_generation_seconds=sum(t["generation_seconds"] for t in timing))
    raw.atomic(directory / "summary.json", summary)
    return status


def run_worker(args, deadline):
    # Match the validated pilot environment without changing that immutable
    # launcher. Production additionally passes the live shared lease FD.
    exe = args.vllm_python.absolute()
    env_root = exe.parent.parent
    cfg = env_root / "pyvenv.cfg"
    require(cfg.is_file() and exe.is_file() and env_root.resolve() != Path(sys.prefix).resolve()
            and "include-system-site-packages = false" in cfg.read_text().lower(),
            "Pass the separate isolated vLLM venv's bin/python")
    env = {key: os.environ[key] for key in ("HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_VISIBLE_DEVICES") if key in os.environ}
    cache = env_root / "pilot-cache"
    cache.mkdir(exist_ok=True)
    env.update(PATH=f"{exe.parent}:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TRANSFORMERS_OFFLINE="1",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", VLLM_ENABLE_V1_MULTIPROCESSING="0",
               PYTHONHASHSEED="0", VLLM_USE_FLASHINFER_SAMPLER="0", XDG_CACHE_HOME=str(cache),
               VLLM_CACHE_ROOT=str(cache / "vllm"), HF_HOME=str(cache / "hf"), TRITON_CACHE_DIR=str(cache / "triton"),
               TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"))
    failure = args.output / "worker-failed.json"
    require(not failure.exists(), "Prior worker failed; retain its artifacts and do not retry")
    if time.monotonic() >= deadline:
        raise subprocess.TimeoutExpired(str(exe), args.max_wall_seconds)
    with lease.gpu_lease(args.gpu_lease_fd) as fd, (args.output / "worker.log").open("a", encoding="utf-8") as log:
        argv = [str(exe), str(Path(worker.__file__).resolve()), "--output", str(args.output.resolve()),
                "--gpu-lease-fd", str(fd)]
        proc = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, pass_fds=(fd,))
        try:
            if proc.wait(timeout=max(0., deadline - time.monotonic())):
                message = f"Worker exited {proc.returncode}; see worker.log"
                raw.atomic(failure, {"returncode": proc.returncode, "message": message})
                raise helpers.WorkerFailed(message)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def execute(args):
    started = time.monotonic()
    if getattr(args, "gpu_lease_fd", None) is not None:
        lease.verify_gpu_lease(args.gpu_lease_fd)
    protocol, tokenizer, verifier = prepare_protocol(args)
    if args.protocol_preview:
        print(hf.canonical({"protocol": protocol, "protocol_sha256": hf.object_hash(protocol)}))
        return 0
    spec, spec_root = frozen_authorization(args, protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    mpath, ppath, state_path = (args.output / name for name in ("manifest.json", "request-plan.json", "state.json"))

    def interrupt(*_):
        raise KeyboardInterrupt("Stage 3 clean stop requested")

    with hf.output_lock(args.output):
        signal.signal(signal.SIGTERM, interrupt)
        manifest, tasks, plan = prepare(args, protocol, tokenizer, verifier, spec, spec_root)
        mhash = hf.object_hash(manifest)
        if mpath.exists():
            require(args.resume or args.grade_only, "Existing evaluation needs explicit --resume or --grade-only")
            require(c.read_json(mpath) == manifest and c.read_json(ppath) == plan, "Manifest/model, source, tokenizer or plan changed")
            prior_state = c.read_json(state_path)
            require(prior_state["manifest_sha256"] == mhash and prior_state["phase"] in
                    {"prepared", "interrupted", "generated", "complete"}, "No bounded interruption or verified checkpoint to resume")
            if prior_state["phase"] == "interrupted":
                name = prior_state["receipt"]
                require(re.fullmatch(r"interrupt-[0-9]+\.json", name), "Invalid interruption receipt path")
                proof = args.output / name
                detail = c.read_json(proof)
                require(hf.file_hash(proof) == prior_state["receipt_sha256"] and detail["manifest_sha256"] == mhash
                        and detail["type"] in {"TimeoutExpired", "KeyboardInterrupt"}, "Bounded interruption receipt differs")
        else:
            require(not (args.resume or args.grade_only) and not ppath.exists() and not state_path.exists()
                    and not list(args.output.glob("raw-chunk-*")), "No fresh output directory or verified resume state")
            raw.atomic(ppath, plan)
            raw.atomic(mpath, manifest)
            prior_state = {"phase": "prepared"}

        def save(phase, **values):
            raw.atomic(state_path, dict(phase=phase, manifest_sha256=mhash, updated_unix=time.time(), **values))

        if prior_state["phase"] == "complete":
            summary = c.read_json(args.output / "summary.json")
            runtime = c.validate_runtime(c.read_json(args.output / "runtime.json"), protocol)
            require(summary["status"] == "complete" and summary["manifest_sha256"] == mhash
                    and summary["responses_sha256"] == hf.file_hash(args.output / "responses.jsonl")
                    and summary["runtime_sha256"] == hf.object_hash(runtime), "Completed result changed")
            sum(1 for _ in c.committed(args.output, manifest, runtime, plan, complete=True))
            return 0
        if args.prepare_only:
            if prior_state["phase"] == "prepared":
                save("prepared")
            return 0

        try:
            if not args.grade_only and prior_state["phase"] != "generated":
                save("running")
                run_worker(args, started + args.max_wall_seconds)
                save("generated")
            elif args.grade_only:
                # Refuse incomplete coverage before entering grading. An
                # incomplete grade-only attempt must not poison safe resume.
                runtime = c.validate_runtime(c.read_json(args.output / "runtime.json"), protocol)
                sum(1 for _ in c.committed(args.output, manifest, runtime, plan, complete=True))
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            stamp = time.time_ns()
            proof = args.output / f"interrupt-{stamp}.json"
            raw.atomic(proof, dict(manifest_sha256=mhash, type=type(exc).__name__, reason=str(exc)))
            save("interrupted", receipt=proof.name, receipt_sha256=hf.file_hash(proof))
            return 2
        except Exception as exc:
            if not args.grade_only:
                save("failed", error=f"{type(exc).__name__}: {exc}")
            raise

        save("grading")
        try:
            phase = grade(args.output, manifest, plan, tasks, tokenizer, verifier, started)
        except KeyboardInterrupt:
            save("generated", grading_interrupted=True)
            return 2
        except Exception as exc:
            save("failed", error=f"{type(exc).__name__}: {exc}")
            raise
        save(phase)
        return 0 if phase == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "upstream-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("data", "model", "adapter", "output", "vllm-python", "frozen-final-spec", "dev-spec"):
        parser.add_argument("--" + name, type=Path)
    for name in ("adapter-expected-base", "adapter-base-sha256", "frozen-final-spec-sha256", "dev-spec-sha256", "candidate"):
        parser.add_argument("--" + name)
    parser.add_argument("--stage", choices=("dev", "final"), required=True)
    parser.add_argument("--engine-profile", choices=c.PROFILES, default=c.PROFILE)
    parser.add_argument("--data-sha256", required=True)
    parser.add_argument("--compiler-sha256", required=True)
    parser.add_argument("--max-wall-seconds", type=float, default=3600)
    parser.add_argument("--gpu-lease-fd", type=int, help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    for name in ("protocol-preview", "prepare-only", "grade-only"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.protocol_preview and not (args.data and args.model and args.output and
            (args.vllm_python or args.prepare_only or args.grade_only)):
        parser.error("Evaluation needs --data, --model, --output and --vllm-python (except prepare/grade-only)")
    present = tuple(map(bool, (args.adapter, args.adapter_expected_base, args.adapter_base_sha256)))
    if not (0 < args.max_wall_seconds < float("inf")) or len(set(present)) != 1:
        parser.error("Require a bounded positive deadline and matching adapter provenance flags")
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
