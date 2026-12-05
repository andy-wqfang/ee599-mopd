#!/usr/bin/env python3
"""Review, then explicitly launch the local Graph R2 development restart/queue."""
import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
sys.path.insert(0, str(ROOT))
from scripts import evaluate_vllm_stage3 as evaluator, vllm_stage3_contract as c, vllm_stage3_lease as gpu
from scripts.validate_run import parse_json

hf, raw, require = c.hf, c.raw, c.require
LOGS = ROOT / "host-logs"
HF = WORK / "mopd-experiments/.venv/bin/python"
VENV = WORK / ".tools/vllm032-venv"
UPSTREAM = WORK / "mopd-experiments/vendor/open-mopd"
NLP = WORK.parent / ".mopd-nltk-data"
MODELS = WORK / "mopd-pilot/models"
BASE = MODELS / "student"
LOCK = LOGS / "local-controller/controller.lock"
COHORT = LOGS / "vllm-3090-graph-cohort-timing-receipt.json"
GRAPH = c.GRAPH_PROFILE
GIB = 2**30
MODEL_LOCK_SHA = "15e1dd847de8ca920c1186dc8553294c2a3a30bfb7d6334c61195d98054c1301"
TRAIN_SHA = "59159fa3a14fd5b78ef55ccab1691bf55189ac640d0f28d0cde4ac79f4778612"
PIP_RECEIPT_SHA = "aba507186df07f94d1e83fc10249ce45824f81cd85277ca450cf0a05191e3380"
COMPILER_SHA = "1c97577ab5d3b5c49cabd1499d62c6ed177aef5aaa31b9dc8f901088cfd54364"
BASELINES = {"MixSFT": "student", "RL-Math": "math_teacher", "RL-IF": "if_teacher"}
METADATA = ("resolved_config.json", "status.json", "training.jsonl", "fixed_probe_manifest.json", "rollouts.jsonl")
FULL_PINS = {
    "C100": ("8325070c31f539e8b3618ea6cd8adc820fe3fc6c406be7643dc20fd9a09a809c",
             "50003591813f9af467d0b703caf557dda20bda710cecf54490f4c498feeb1890",
             "889fda6876ee15fb20583400aee97030c4f6968a28ec9cd419b7ecf742da17a5"),
    "C000": ("22fd661ff9f6e36432de73d2ba470f71bbcc13aff827341db76ce3188b8511ad",
             "dec8028ebfb62eb0e61c74089f01a255188914ca7e6b3a550aac118111a98cc4",
             "2460de2d1fe323fd4d5484cd522b3a507c9b69bc40fe2b4cc2493a30148a749c"),
}


def checked_file(path, expected=None):
    require(path.is_file() and not path.is_symlink(), f"Expected a regular pinned file: {path}")
    digest = hf.file_hash(path)
    require(expected is None or expected == digest, f"File hash changed: {path}")
    return digest


def sources():
    pinned = evaluator.source_hashes()
    files = set(p for folder in ("scripts", "src") for p in (ROOT / folder).rglob("*.py"))
    files.add(Path(__file__).resolve())
    return pinned, {str(p.relative_to(ROOT)): checked_file(p) for p in sorted(files)}


def env(cpu=False):
    e = os.environ | {"NLTK_DATA": str(NLP), "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
                      "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}
    if cpu:
        e["CUDA_VISIBLE_DEVICES"] = ""
    else:
        e.pop("CUDA_VISIBLE_DEVICES", None)
    return e


def disk(path, reserve=0):
    free = shutil.disk_usage(path).free
    require(free >= 4 * GIB + reserve, f"Durable disk below 4 GiB plus required headroom at {path}")
    return free


def memory(needed):
    mem = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
               if line.startswith("MemAvailable:"))
    require(mem >= needed + 12 * GIB, "Insufficient host memory for full restore/run")
    fs = subprocess.check_output(["findmnt", "-n", "-T", "/dev/shm", "-o", "FSTYPE"], text=True).strip()
    require(fs == "tmpfs" and shutil.disk_usage("/dev/shm").free >= needed + 2 * GIB, "Insufficient writable tmpfs reserve")
    rel = next((line.split("::", 1)[1] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::")), None)
    require(rel and rel.startswith("/"), "Unified cgroup accounting absent")
    cgroot = Path("/sys/fs/cgroup")
    cg = cgroot / rel.lstrip("/")
    require(cg.is_dir(), "Current cgroup not accessible")
    # A real unified hierarchy root is unbounded and may omit the memory
    # controller files. A container root exposing all three is accounted for.
    while cg != cgroot or all((cg / meter).is_file() for meter in ("memory.current", "memory.max", "memory.high")):
        current = int((cg / "memory.current").read_text())
        for meter in ("memory.max", "memory.high"):
            cap = (cg / meter).read_text().strip()
            require(cap == "max" or int(cap) - current >= needed + 12 * GIB, "Insufficient cgroup memory headroom")
        if cg == cgroot:
            break
        cg = cg.parent


def select_full(cell):
    config_sha, pack_sha, archive_sha = FULL_PINS[cell]
    run = f"full-{cell}-lr1e6-seed29"
    end = LOGS / f"stage2-h1-full-{cell.lower()}-end-to-end.json"
    backup = ROOT / "checkpoints" / run
    pack, download = backup / "final-eval-archive.json", backup / "final-eval-download.json"
    config = ROOT / "configs/stage2-a10040-cpu" / f"{run}.json"
    src = LOGS / "controller" / f"pack-{run.lower()}" / "metadata"
    packet = c.read_json(pack)
    receipt, copy = c.read_json(end), c.read_json(download)
    archive = backup / packet["archive"]["name"]
    require(archive.name == "final-eval.delta.gz" and receipt["outcome"] == "complete_verified_backup"
            and receipt["verified_backup"]["pack_receipt_sha256"] == copy["pack_receipt"]["sha256"] == pack_sha
            and c.read_json(src / pack.name) == packet and copy["status"] == "verified"
            and receipt["verified_backup"]["archive"] == packet["archive"] == copy["archive"]
            and packet["archive"]["sha256"] == archive_sha and archive.stat().st_size == packet["archive"]["bytes"]
            and packet["run_id"] == run and packet["checkpoint_identity"]["completed_rollout_batches"] == 8
            and packet["checkpoint_identity"]["optimizer_steps"] == 32, f"Archived scientific cell differs: {run}")
    files = {str(p): checked_file(p, h) for p, h in ((pack, pack_sha), (config, config_sha), (end, None), (download, None))}
    for name in METADATA:
        p = src / name
        files[str(p)] = checked_file(p, packet["run_metadata_sha256"].get(name))
    return dict(run=run, pack=str(pack), pack_sha256=pack_sha, archive=str(archive), archive_sha256=archive_sha,
                config=str(config), config_sha256=config_sha, metadata=str(src), pins=files,
                restore_bytes=sum(entry["bytes"] for entry in packet["reconstructed_files"].values()))


def baseline_spec(directory):
    lock_path = ROOT / "configs/model-lock.json"
    checked_file(lock_path, MODEL_LOCK_SHA)
    lock = c.read_json(lock_path)
    return dict(stage="dev", engine_profile=GRAPH, data=str(c.DEV_PATH), data_sha256=c.DEV_SHA,
                candidates={name: {"kind": "baseline", "evaluation": str(directory / "results" / name),
                                   "model_files": lock[key]["weights"] | lock[key]["metadata"]}
                            for name, key in BASELINES.items()})


def new_plan(directory):
    disk(directory.parent, GIB)
    require(not directory.exists() and not directory.is_symlink(), "Use a new durable plan directory")
    for path, digest in ((c.DEV_PATH, c.DEV_SHA), (ROOT / "data/train.jsonl", TRAIN_SHA),
                         (VENV / "install-receipt.json", PIP_RECEIPT_SHA), (VENV / "bin/gcc", COMPILER_SHA)):
        checked_file(path, digest)
    spec = baseline_spec(directory)
    fulls = {cell: select_full(cell) for cell in FULL_PINS}
    source_protocol, source_files = sources()
    directory.mkdir(mode=0o700)
    snapshot = directory / "source"
    for name, digest in source_files.items():
        dest = snapshot / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
        checked_file(dest, digest)
        dest.chmod(0o400)
    spec_path = directory / "dev-spec-v1.json"
    raw.atomic(spec_path, spec)
    spec_path.chmod(0o400)
    plan = {"kind": "graph-r2-stage3-development-restart-and-queue-v1", "directory": str(directory),
            "stage": "dev", "sealed_inputs": False, "profile": GRAPH, "dev_spec": str(spec_path),
            "dev_spec_sha256": checked_file(spec_path), "protocol_source_hashes": source_protocol, "source_files": source_files,
            "restart": {"candidate": "MixSFT", "first_commit": 0, "signal": "SIGTERM", "attempts": 2,
                        "first_wall_limit": 900, "continuation_wall_limit": 3600},
            "queue": ["RL-Math", "RL-IF", "C100", "C000"], "fulls": fulls,
            "limits": {"durable_floor_bytes": 4 * GIB, "tmpfs_reserve_bytes": 2 * GIB, "host_ram_reserve_bytes": 12 * GIB}}
    path = directory / "launch-plan.json"
    raw.atomic(path, plan)
    path.chmod(0o400)
    print(f"{checked_file(path)}  {path}")


def verify_sources(directory, plan):
    for name, digest in plan["source_files"].items():
        checked_file(ROOT / name, digest)
        checked_file(directory / "source" / name, digest)
    require(evaluator.source_hashes() == plan["protocol_source_hashes"], "Production code/source drift")
    for path, digest in ((Path(plan["dev_spec"]), plan["dev_spec_sha256"]), (c.DEV_PATH, c.DEV_SHA),
                         (VENV / "install-receipt.json", PIP_RECEIPT_SHA), (VENV / "bin/gcc", COMPILER_SHA)):
        checked_file(path, digest)


def check_graph_gate():
    receipt = c.read_json(COHORT)
    require(receipt["phase"] == "done" and receipt["outcome"] == "complete_development_timing"
            and receipt["exit_code"] == 0 and receipt["sealed_inputs"] is False, "Controller graph cohort is not complete")
    from scripts import vllm_token_worker_3090_graph_r2 as r2
    sanity = Path(receipt["lora_output"]).parent / "LoRA-C100-native-hf-graph-sanity-r1"
    numeric = c.read_json(sanity / "summary.json")["graph_shared_prefix_decode"]
    sanity_plan = c.read_json(sanity / "plan.json")
    require(sanity_plan["engine"]["profile"] == GRAPH and numeric["native_replay_verified_contexts"] == 24
            and numeric["contexts"] > 0 and numeric["hf_effect_contexts"] > 0 and numeric["native_effect_contexts"] > 0,
            "Controller graph native-LoRA numerical gate lacks shared-prefix effect/replay evidence")
    for path in (ROOT / "evals/vllm-dev-timing-3090/MixSFT-graph-r2", Path(receipt["lora_output"]), Path(receipt["full_output"])):
        manifest = c.read_json(path / "pilot-manifest.json")
        summary = c.read_json(path / "pilot-summary.json")
        require(manifest["protocol"]["engine"]["settings"] == r2.SETTINGS and summary["status"] == "complete"
                and summary["expected_responses"] == summary["resolved_responses"] == 64
                and all(v["preemptions"] == 0 for v in summary["chunks"].values()),
                "Graph cohort candidate lacks complete timing/zero-preemption proof")
        for index in (0, 1):
            dispatch = c.read_json(path / f"graph-dispatch-{index}.json")
            require(dispatch["index"] == index and sum(dispatch["replay_sizes"].values()) ==
                    dispatch["dispatch_counts"]["FULL"] > 0, "Graph cohort candidate lacks actual replay")
    return checked_file(COHORT)


def lease():
    return gpu.gpu_lease(path=LOCK)


def command(model, name, spec, output, wall):
    return [str(HF), "-u", str(ROOT / "scripts/evaluate_vllm_stage3.py"), "--stage", "dev",
            "--engine-profile", GRAPH, "--tokenizer", str(BASE), "--model", str(model), "--data", str(c.DEV_PATH),
            "--data-sha256", c.DEV_SHA, "--compiler-sha256", COMPILER_SHA, "--upstream-root", str(UPSTREAM),
            "--vllm-python", str(VENV / "bin/python"), "--dev-spec", str(spec), "--dev-spec-sha256", checked_file(spec),
            "--candidate", name, "--output", str(output), "--max-wall-seconds", str(wall)]


def run_tool(argv, log, cpu=False, timeout=600):
    with log.open("xb") as stream:
        subprocess.run(argv, cwd=ROOT, env=env(cpu), stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, check=True)


def invoke(argv, log, output, wall, stop_after_first=False, gpu_fd=None):
    started = time.monotonic()
    requested, start_chunk_sha = False, None
    passed = ()
    if gpu_fd is not None:
        passed = (gpu.verify_gpu_lease(gpu_fd, LOCK),)
        argv = [*argv, "--gpu-lease-fd", str(gpu_fd)]
    with log.open("xb") as stream:
        proc = subprocess.Popen(argv, cwd=ROOT, env=env(), stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True, pass_fds=passed)
        try:
            while proc.poll() is None:
                disk(output, 256 * 2**20)
                require(time.monotonic() - started < wall + 120, "Outer evaluation wall deadline")
                chunk = raw.chunk_path(output, 0)
                if stop_after_first and not requested and chunk.is_file():
                    require(not raw.chunk_path(output, 1).exists(), "Missed first-chunk interruption window")
                    before = c.read_json(output / "state.json")
                    require(before["phase"] == "running", "Evaluator is not running at the clean stop boundary")
                    start_chunk_sha = checked_file(chunk)
                    proc.send_signal(signal.SIGTERM)
                    requested = True
                time.sleep(.20 if stop_after_first and not requested else .50)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    # The evaluator owns its nested worker session. Forcibly
                    # killing only the parent here could orphan that worker.
                    raise RuntimeError(f"Evaluator PID {proc.pid} did not stop cleanly; inspect before any GPU launch")
    return {"returncode": proc.returncode, "wall_seconds": time.monotonic() - started, "sigterm_requested": requested,
            "first_chunk_sha256_at_request": start_chunk_sha, "log_sha256": checked_file(log)}


def completed(output):
    manifest = c.read_json(output / "manifest.json")
    runtime = c.validate_runtime(c.read_json(output / "runtime.json"), manifest["protocol"])
    plan = c.validate_plan(c.read_json(output / "request-plan.json"), manifest)
    chunks = list(c.committed(output, manifest, runtime, plan, complete=True))
    inventory = {r["request_id"]: i for i, batch in enumerate(plan) for r in batch}
    records = [c.read_json(output / "summary.json"), c.read_json(output / "state.json")]
    summary, state = records
    require(state["phase"] == summary["status"] == "complete" and len(chunks) == 8
            and summary["expected_responses"] == summary["resolved_responses"] == len(inventory) == 256
            and summary["responses_sha256"] == checked_file(output / "responses.jsonl"), "Development result not completed")
    seen = set()
    with (output / "responses.jsonl").open() as stream:
        for line in stream:
            item = parse_json(line)
            key = item["request_id"]
            require(key in inventory and key not in seen and inventory[key] == item["chunk_index"]
                    and item["attempt"] == 1 and item["verification"]["status"] in {"pass", "fail"},
                    "Duplicate, missing or unscored development request")
            seen.add(key)
    require(seen == set(inventory), "Incomplete exact request coverage")
    names = {"manifest.json", "request-plan.json", "runtime.json", "summary.json", "responses.jsonl", "state.json"}
    for index, chunk in chunks:
        names.add(raw.chunk_path(output, index).name)
        names.add(chunk["evidence"]["name"])
    artifact_sha256 = {name: checked_file(output / name) for name in sorted(names)}
    return {"manifest_sha256": hf.object_hash(manifest), "runtime_sha256": hf.object_hash(runtime),
            "request_plan_sha256": manifest["request_plan_sha256"], "protocol_sha256": manifest["comparison_protocol_sha256"],
            "responses_sha256": summary["responses_sha256"], "graded_requests": len(seen),
            "committed_generation_seconds": summary["total_committed_generation_seconds"],
            "final_invocation_seconds": summary["invocation_elapsed_seconds"], "grading_seconds": summary["grading_seconds"],
            "first_chunk_sha256": artifact_sha256[raw.chunk_path(output, 0).name],
            "artifact_sha256": artifact_sha256}


def verify_same_plan(result, proof):
    for field in ("runtime_sha256", "request_plan_sha256", "protocol_sha256"):
        require(result[field] == proof[field], f"Candidate cohort {field} differs from MixSFT restart proof")


def proof_run(directory, plan, review_sha, gate_sha, gpu_fd):
    candidate = "MixSFT"
    spec = Path(plan["dev_spec"])
    output = directory / "results" / candidate
    require(not output.exists() and not output.is_symlink(), "Existing MixSFT proof output; no retry")
    planned = plan["restart"]
    first = planned["first_wall_limit"]
    second = planned["continuation_wall_limit"]
    require(planned["signal"] == "SIGTERM" and planned["first_commit"] == 0 and planned["attempts"] == 2,
            "Not the bounded restart protocol")
    started = time.monotonic()
    disk(directory, GIB)
    run_tool(command(BASE, candidate, spec, output, first) + ["--prepare-only"], directory / "proof-prepare.log", cpu=True)
    verify_sources(directory, plan)
    prepared = c.read_json(output / "manifest.json")
    require(prepared["protocol"]["engine"]["profile"] == GRAPH and prepared["dev_spec_sha256"] == plan["dev_spec_sha256"],
            "Prepared baseline identity differs")
    first_result = invoke(command(BASE, candidate, spec, output, first) + ["--resume"],
                          directory / "proof-interrupt.log", output, first, stop_after_first=True, gpu_fd=gpu_fd)
    phase = c.read_json(output / "state.json")
    require(first_result["returncode"] == 2 and first_result["sigterm_requested"] and phase["phase"] == "interrupted",
            "Clean deliberate interruption did not complete")
    stop_path = output / phase["receipt"]
    require(stop_path.parent == output and checked_file(stop_path) == phase["receipt_sha256"], "Interruption receipt differs")
    stop = c.read_json(stop_path)
    require(stop["type"] == "KeyboardInterrupt" and stop["manifest_sha256"] == hf.object_hash(prepared)
            and phase["manifest_sha256"] == stop["manifest_sha256"], "Interruption was not the requested parent signal")
    before = c.read_json(output / "runtime.json")
    plan_data = c.validate_plan(c.read_json(output / "request-plan.json"), prepared)
    require(len(list(c.committed(output, prepared, before, plan_data))) == 1, "Expected exactly first raw chunk after clean stop")
    first_chunk = checked_file(raw.chunk_path(output, 0))
    require(first_result["first_chunk_sha256_at_request"] == first_chunk, "First-chunk bytes changed while stopping")
    interruption = dict(first_result, status="verified_clean_interruption", first_chunk_sha256=first_chunk,
                        committed_chunks=1, runtime_sha256=hf.object_hash(before), manifest_sha256=hf.object_hash(prepared),
                        interruption_receipt=str(stop_path), interruption_receipt_sha256=phase["receipt_sha256"],
                        state_at_stop=phase, launch_plan_sha256=review_sha, cohort_gate_sha256=gate_sha)
    raw.atomic(directory / "proof-interruption.json", interruption)
    disk(directory, GIB)
    verify_sources(directory, plan)
    continued = invoke(command(BASE, candidate, spec, output, second) + ["--resume"],
                       directory / "proof-resume.log", output, second, gpu_fd=gpu_fd)
    require(continued["returncode"] == 0 and not continued["sigterm_requested"], "Continuation did not complete")
    result = completed(output)
    require(result["first_chunk_sha256"] == first_chunk and result["runtime_sha256"] == interruption["runtime_sha256"]
            and result["manifest_sha256"] == interruption["manifest_sha256"], "Continuation changed the first chunk or identity")
    verify_sources(directory, plan)
    archive = directory / "MixSFT-dev-evaluation.tar.gz"
    run_tool([str(HF), str(ROOT / "scripts/backup_vllm_stage3.py"), "--evaluation", str(output),
              "--output", str(archive)], directory / "proof-backup.log", cpu=True)
    disk(directory)
    result.update(status="complete_verified_controlled_restart", first_invocation=first_result,
                  continuation_invocation=continued, first_chunk_preserved=True, sealed_inputs=False,
                  launcher_wall_seconds=time.monotonic() - started, archive_sha256=checked_file(archive),
                  archive=str(archive), interruption_summary_sha256=checked_file(directory / "proof-interruption.json"),
                  interruption_receipt_sha256=interruption["interruption_receipt_sha256"],
                  total_attempt_wall_seconds=first_result["wall_seconds"] + continued["wall_seconds"],
                  launch_plan_sha256=review_sha, cohort_gate_sha256=gate_sha)
    raw.atomic(directory / "proof-completion.json", result)


def restore_full(directory, description, evidence):
    for name, digest in description["pins"].items():
        checked_file(Path(name), digest)
    archive, pack = map(Path, (description["archive"], description["pack"]))
    checked_file(archive, description["archive_sha256"])
    packet = c.read_json(pack)
    memory(description["restore_bytes"])
    disk(directory, GIB)
    parent = Path(tempfile.mkdtemp(prefix=f"ee599-stage3-{description['run']}-", dir="/dev/shm"))
    raw.atomic(evidence / "scratch-custody.json", {"status": "staging", "scratch": str(parent),
               "archive": str(archive), "archive_sha256": description["archive_sha256"]})
    run = parent / description["run"]
    relative = Path(packet["checkpoint_relative_path"])
    require(relative.parts in (("checkpoints", "final"), ("checkpoints", "batch-00008")),
            "Pack checkpoint is outside its expected run layout")
    model = run / relative
    model.parent.mkdir(parents=True, mode=0o700)
    for name in METADATA:
        source = Path(description["metadata"]) / name
        shutil.copyfile(source, run / name)
        checked_file(run / name, description["pins"][str(source)])
    run_tool([str(HF), str(ROOT / "scripts/delta.py"), "restore", "--base", str(BASE),
              "--archive", str(archive), "--output", str(model)], evidence / "restore.log", cpu=True)
    validation = evidence / "validation.json"
    run_tool([str(HF), str(ROOT / "scripts/validate_run.py"), "--run", str(run), "--config", description["config"],
              "--config-sha256", description["config_sha256"], "--training-data", str(ROOT / "data/train.jsonl"),
              "--training-data-sha256", TRAIN_SHA, "--archive-receipt", str(pack), "--archive-receipt-sha256",
              description["pack_sha256"], "--probe-data", str(c.DEV_PATH), "--probe-data-sha256", c.DEV_SHA,
              "--output", str(validation)], evidence / "validate.log", cpu=True)
    rebuilt = c.read_json(validation)
    require(rebuilt["status"] == "complete" and rebuilt["run_id"] == description["run"]
            and rebuilt["completed_rollout_batches"] == 8 and rebuilt["optimizer_steps"] == 32,
            "Restored full candidate lacks independent completed scientific validation")
    for name, pin in packet["reconstructed_files"].items():
        checked_file(model / name, pin["sha256"])
    # Model and all ancestor directories inside the private lease are read-only
    # for the lifetime of the evaluator. Cleanup is an explicit post-success step.
    for p in sorted(parent.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        require(not p.is_symlink(), "Unexpected symlink in private restore")
        p.chmod(0o500 if p.is_dir() else 0o400)
    parent.chmod(0o500)
    raw.atomic(evidence / "scratch-custody.json", {"status": "validated_read_only", "scratch": str(parent),
               "run": str(run), "model": str(model), "archive": str(archive), "archive_sha256": description["archive_sha256"],
               "validation_sha256": checked_file(validation)})
    return parent, model, validation


def remove_full(parent, model, description, evidence):
    require(parent.parent == Path("/dev/shm") and parent.name.startswith("ee599-stage3-")
            and parent.stat().st_uid == os.getuid() and model.is_relative_to(parent) and not parent.is_symlink(),
            "Private scratch changed; refusing cleanup")
    expected = c.read_json(Path(description["pack"]))["reconstructed_files"]
    require({p.name for p in model.iterdir()} == set(expected), "Restore inventory changed; keep scratch for review")
    for name, pin in expected.items():
        checked_file(model / name, pin["sha256"])
    for directory in [parent] + [p for p in parent.rglob("*") if p.is_dir()]:
        require(not directory.is_symlink() and directory.stat().st_uid == os.getuid(), "Scratch cleanup scope changed")
        directory.chmod(0o700)
    shutil.rmtree(parent)
    raw.atomic(evidence / "scratch-cleanup.json", {"status": "removed_only_verified_private_tmpfs",
               "scratch": str(parent), "retained_archive": description["archive"], "archive_sha256": description["archive_sha256"]})


def verify_queue_baseline(directory, proof):
    require(proof["status"] == "complete_verified_controlled_restart" and proof["first_chunk_preserved"] is True,
            "No successful restart proof")
    output = directory / "results" / "MixSFT"
    verified = completed(output)
    fields = {"manifest_sha256", "runtime_sha256", "request_plan_sha256", "protocol_sha256",
              "responses_sha256", "graded_requests", "first_chunk_sha256", "artifact_sha256"}
    require(all(verified[field] == proof[field] for field in fields), "Baseline manifest, grades or raw evidence differ from reviewed proof")
    stop_path = directory / "proof-interruption.json"
    checked_file(stop_path, proof["interruption_summary_sha256"])
    stopped = c.read_json(stop_path)
    inner = Path(stopped["interruption_receipt"])
    require(inner.parent == output and inner.name.startswith("interrupt-") and inner.suffix == ".json"
            and stopped["interruption_receipt_sha256"] == proof["interruption_receipt_sha256"]
            and stopped["first_chunk_sha256"] == proof["first_chunk_sha256"]
            and stopped["manifest_sha256"] == proof["manifest_sha256"],
            "Interruption identity differs from reviewed baseline")
    checked_file(inner, proof["interruption_receipt_sha256"])
    archive = directory / "MixSFT-dev-evaluation.tar.gz"
    require(Path(proof["archive"]) == archive, "Baseline backup path differs from review")
    checked_file(archive, proof["archive_sha256"])


def queue_run(directory, plan, proof, gpu_fd):
    verify_queue_baseline(directory, proof)
    spec = c.read_json(Path(plan["dev_spec"])) | {"runtime_sha256": proof["runtime_sha256"],
                                                "protocol_sha256": proof["protocol_sha256"]}
    queue = directory / "queue"
    queue.mkdir(mode=0o700)
    receipts = []
    for index, name in enumerate(plan["queue"], 1):
        disk(directory, GIB)
        verify_sources(directory, plan)
        evidence = queue / name
        evidence.mkdir(mode=0o700)
        parent = None
        if name in BASELINES:
            model = MODELS / BASELINES[name]
        else:
            parent, model, validation = restore_full(directory, plan["fulls"][name], evidence)
            cell = plan["fulls"][name]
            spec["candidates"][name] = dict(kind="full", evaluation=str(directory / "results" / name),
                run_id=cell["run"], validation=str(validation), validation_sha256=checked_file(validation),
                frozen_config_sha256=cell["config_sha256"], archive_receipt=cell["pack"], archive_receipt_sha256=cell["pack_sha256"])
        spec_path = directory / f"dev-spec-v{index+1}.json"
        raw.atomic(spec_path, spec)
        spec_path.chmod(0o400)
        destination = Path(spec["candidates"][name]["evaluation"])
        require(not destination.exists(), f"Existing dev output for {name}; no retry")
        argv = command(model, name, spec_path, destination, 3600)
        run_tool(argv + ["--prepare-only"], evidence / "prepare.log", cpu=True)
        verify_sources(directory, plan)
        result = invoke(argv + ["--resume"], evidence / "run.log", destination, 3600, gpu_fd=gpu_fd)
        require(result["returncode"] == 0, f"Dev candidate stopped or failed: {name}; no automatic retry")
        verified = completed(destination)
        verify_same_plan(verified, proof)
        archive = evidence / "evaluation.tar.gz"
        run_tool([str(HF), str(ROOT / "scripts/backup_vllm_stage3.py"), "--evaluation", str(destination),
                  "--output", str(archive)], evidence / "backup.log", cpu=True)
        if parent:
            remove_full(parent, model, plan["fulls"][name], evidence)
        receipts.append(dict(name=name, run=result, **verified, evaluation=str(destination), archive_sha256=checked_file(archive)))
        raw.atomic(queue / "progress.json", {"completed": receipts, "sealed_inputs": False, "automatic_retry": False})
    raw.atomic(queue / "complete.json", {"status": "complete_verified_development_queue", "candidates": receipts,
               "report_spec": str(spec_path), "report_spec_sha256": checked_file(spec_path), "sealed_inputs": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare-plan", "check", "run-proof", "run-queue"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--reviewed-plan-sha256")
    parser.add_argument("--proof-sha256")
    args = parser.parse_args()
    directory = args.directory.absolute()
    require(directory.is_relative_to(ROOT / "evals") and directory.parent.resolve() == (ROOT / "evals").resolve(),
            "Use a new named directory directly under project evals")
    if args.mode == "prepare-plan":
        new_plan(directory)
        return 0
    path = directory / "launch-plan.json"
    require(c.is_sha(args.reviewed_plan_sha256), "Independent reviewed plan SHA is required")
    checked_file(path, args.reviewed_plan_sha256)
    plan = c.read_json(path)
    require(plan["kind"] == "graph-r2-stage3-development-restart-and-queue-v1" and plan["directory"] == str(directory)
            and plan["stage"] == "dev" and plan["sealed_inputs"] is False and plan["profile"] == GRAPH
            and plan["queue"] == ["RL-Math", "RL-IF", "C100", "C000"], "Wrong release plan")
    verify_sources(directory, plan)
    for cell, expected in plan["fulls"].items():
        require(select_full(cell) == expected, f"Training archive pin or metadata drift: {cell}")
    if args.mode == "check":
        print(f"CPU-only review passes for {path}")
        return 0
    require(bool(os.environ.get("TMUX")), "Launch only inside the approved host tmux session")
    require((args.mode == "run-queue") == bool(args.proof_sha256), "Queue requires separately released restart receipt SHA")

    def stop(*_):
        raise KeyboardInterrupt("Operator stopped launcher; no auto-retry")

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    with lease() as gpu_fd:
        gate_sha = check_graph_gate()
        marker = directory / f"{args.mode}-started.json"
        require(not marker.exists(), "Existing launch claim; inspect without retry")
        raw.atomic(marker, {"mode": args.mode, "started_unix": time.time(), "reviewed_plan_sha256": args.reviewed_plan_sha256,
                   "graph_cohort_receipt_sha256": gate_sha, "sealed_inputs": False})
        try:
            if args.mode == "run-proof":
                proof_run(directory, plan, args.reviewed_plan_sha256, gate_sha, gpu_fd)
            else:
                proof_path = directory / "proof-completion.json"
                checked_file(proof_path, args.proof_sha256)
                proof = c.read_json(proof_path)
                require(proof["launch_plan_sha256"] == args.reviewed_plan_sha256 and proof["cohort_gate_sha256"] == gate_sha,
                        "Restart proof does not match reviewed plan and graph cohort")
                queue_run(directory, plan, proof, gpu_fd)
        except BaseException as exc:
            raw.atomic(directory / f"{args.mode}-failure.json", {"error": f"{type(exc).__name__}: {exc}",
                       "recorded_unix": time.time(), "automatically_retried": False})
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
