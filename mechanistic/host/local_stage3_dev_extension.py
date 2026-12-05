#!/usr/bin/env python3
"""Independently release one remaining Stage-3 dev candidate, or report the complete cohort."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import tarfile
import tempfile
import time

# Load only the host helper whose workspace and snapshot copies are pinned by R3.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from host.local_stage3_3090 import (BASE, BASELINES, MODELS, GIB, GRAPH, HF, LOGS, METADATA, MODEL_LOCK_SHA, ROOT,
                              TRAIN_SHA, c, checked_file, check_graph_gate, command, completed,
                              disk, hf, invoke, lease, memory, raw, remove_full, require,
                              restore_full, run_tool, verify_queue_baseline, verify_same_plan,
                              verify_sources)
from scripts.validate_run import runtime_identity

R3 = ROOT / "evals/vllm-stage3-graph-r2-dev-r3"
R3_SHA = "1c8bc87c4e96ad78f0e514047f2571da5493fc49e9984d8f88b0ff8e95c37b6b"
EXTENSION = ROOT / "evals/vllm-stage3-graph-r2-dev-r3-extension"
RULE = ROOT / "DEV_SELECTION_RULE.md"
RULE_FREEZE = LOGS / "dev-selection-rule-freeze.json"
RULE_FREEZE_SHA = "60242e1aa1151d0fcc3486f8d9296f7f2dc7d43947a2c9e1dcd97180b94c55be"
SCHEDULING = ROOT / "DEV_SELECTION_SCHEDULING.md"
SCHEDULING_SHA = "96bca992d93c7c93df2abd609661e24d422831e2cc05029f8f23dc59932d21e3"
SCHEDULING_FREEZE = LOGS / "dev-selection-scheduling-freeze.json"
SCHEDULING_FREEZE_SHA = "f89a2591bd620cb4b2ba0bf8b9890da13d87d3a07d356529ef5eb6d8cc644b3d"
AUDIT = ROOT / "analysis/audit_tied_embeddings.py"
AUDIT_SHA = "b7a8fbf32b1145310ad9938a9e2651d4267687ae9c07fb61e01774e74ee44dc7"
CONFIG_ROOT = ROOT / "configs/stage2-a10040-cpu"
MODEL_LOCK = ROOT / "configs/model-lock.json"
C100_1E6 = "full-C100-lr1e6-seed29"
C000_1E6 = "full-C000-lr1e6-seed29"
C101 = "full-C101-lr1e6-seed29"
C100_3E6 = "full-C100-lr3e6-seed29"
FROZEN = "full-freezeemb-C100-lr3e6-seed29"
LORA = "lora-C100-lr1e5-seed29"
# Admission priority is not a selection tie-break. Prefer C101 when it is
# independently released. No process waits for an archive or colleague.
CELLS = {
    C101: ("full", "bd19493010da7bde8393f198fc6087aabc541a867386c35e09fa929288b69c5a"),
    C100_1E6: ("full", "8325070c31f539e8b3618ea6cd8adc820fe3fc6c406be7643dc20fd9a09a809c"),
    C000_1E6: ("full", "22fd661ff9f6e36432de73d2ba470f71bbcc13aff827341db76ce3188b8511ad"),
    C100_3E6: ("full", "a1a39bc489aec3904f61c72d9c2d831c04414a4f34c0f76db9d7f1bbe2dead00"),
    FROZEN: ("full", "8199785208a8be254488872d1a2d1788ad26bb902c78929fbf4da5d19f2c5f33"),
    LORA: ("lora", "00a89db16255b33dcf1f01bb1038c16223396a6449f2e2c11f25fdb1a931f985"),
}
TEACHERS = ("RL-Math", "RL-IF")
LEGACY = {C100_1E6: "C100", C000_1E6: "C000"}
FOLLOWUPS = (*CELLS, *TEACHERS)
RANK_ORDER = (C100_1E6, C101, C000_1E6, C100_3E6, FROZEN, LORA)
R3_QUEUE = ("RL-Math", "RL-IF", "C100", "C000")
WALL = 3600
MIB = 2**20
BOUND = {"full": 8 * GIB, "lora": 256 * MIB}
RELEASE_KIND = "graph-r2-stage3-development-single-extension-v1"
COMPLETE = "complete_verified_development_extension"


def fixed_file(path, digest=None, cap=None):
    require(path == path.resolve(strict=True) and path.is_file() and not path.is_symlink(),
            f"Expected a regular non-redirected local file: {path}")
    if cap is not None:
        require(0 < path.stat().st_size <= cap, f"Unexpected size at {path}")
    return checked_file(path, digest)


def pinned_json(path, digest=None, cap=MIB):
    fixed_file(path, digest, cap)
    return c.read_json(path)


def write_pin(path, value):
    require(not path.exists() and not path.is_symlink(), f"Existing pinned output: {path}")
    raw.atomic(path, value)
    path.chmod(0o400)
    return fixed_file(path)


def rule_identity():
    frozen = pinned_json(RULE_FREEZE, RULE_FREEZE_SHA)
    require(frozen["production_baseline_complete"] is False
            and frozen["selection_candidate_production_grades_examined"] is False
            and frozen["sealed_inputs_read"] is False
            and set(frozen["files"]) == {RULE.name, "scripts/report_results.py", "scripts/vllm_stage3_contract.py",
                                         "configs/stage2-cuda/roster.json"}, "Prospective rule freeze differs")
    for name, digest in frozen["files"].items():
        fixed_file(ROOT / name, digest)
    clarified = pinned_json(SCHEDULING_FREEZE, SCHEDULING_FREEZE_SHA)
    require(clarified["original_rule_sha256"] == frozen["files"][RULE.name]
            and clarified["clarification_sha256"] == fixed_file(SCHEDULING, SCHEDULING_SHA)
            and clarified["production_baseline_complete"] is False
            and clarified["selection_candidate_production_grades_examined"] is False
            and clarified["ranking_changed"] is False
            and clarified["teacher_baselines_may_run_during_matched_control_training"] is True,
            "Prospective scheduling clarification freeze differs")
    return {"rule_sha256": frozen["files"][RULE.name], "rule_freeze_sha256": RULE_FREEZE_SHA,
            "scheduling_sha256": SCHEDULING_SHA, "scheduling_freeze_sha256": SCHEDULING_FREEZE_SHA}


def r3_plan():
    plan = pinned_json(R3 / "launch-plan.json", R3_SHA)
    require(plan["kind"] == "graph-r2-stage3-development-restart-and-queue-v1"
            and plan["directory"] == str(R3) and plan["profile"] == GRAPH and plan["stage"] == "dev"
            and plan["sealed_inputs"] is False and tuple(plan["queue"]) == R3_QUEUE,
            "Extension is not based on the immutable R3 dev queue")
    verify_sources(R3, plan)
    fixed_file(ROOT / "data/train.jsonl", TRAIN_SHA)
    rule_identity()
    return plan


def base_identity():
    base = pinned_json(MODEL_LOCK, MODEL_LOCK_SHA)["student"]
    return {"repo_id": base["repo_id"], "revision": base["revision"], "model_lock_sha256": MODEL_LOCK_SHA,
            "files": base["weights"] | base["metadata"]}


def metadata_directory(run_id):
    controller = LOGS / "controller"
    packed = controller / f"pack-{run_id.lower()}" / "metadata"
    trained = controller / f"train-{run_id.lower()}" / "metadata"
    # The upload cap can omit the probe manifest from pack controller metadata.
    # The original trainer copy preserves the whole run and shares the status
    # and resolved-config digests authenticated by the independent pack receipt.
    if run_id in LEGACY:
        return packed
    return trained if all((trained / name).is_file() for name in METADATA) else packed


def backup_description(run_id, receipt, receipt_sha):
    kind, config_sha = CELLS[run_id]
    require(receipt.parent == LOGS and re.fullmatch(r"stage2-[a-z0-9-]+-end-to-end\.json", receipt.name)
            and c.is_sha(receipt_sha), "Give a separately verified Stage-2 end-to-end receipt and digest")
    end = pinned_json(receipt, receipt_sha)
    require(end["outcome"] == "complete_verified_backup" and end["phase"] == "done" and end["exit_code"] == 0
            and end["run_id"] == run_id and end["backup_verified"] is True,
            f"No completed, verified training archive yet for {run_id}")
    backup = ROOT / "checkpoints" / run_id
    packed = LOGS / "controller" / f"pack-{run_id.lower()}" / "metadata"
    metadata = metadata_directory(run_id)
    config = CONFIG_ROOT / f"{run_id}.json"
    pack = backup / "final-eval-archive.json"
    download = backup / "final-eval-download.json"
    archive = backup / ("final-eval.delta.gz" if kind == "full" else "final-eval.tar.gz")
    reference = end["verified_backup"]
    require(reference["run_id"] == run_id and reference["completed_rollout_batches"] == 8
            and reference["optimizer_steps"] == 32 and reference["raw_rollouts"] == 256
            and reference["archive_path"] == str(archive) and reference["download_receipt"] == str(download)
            and c.is_sha(reference["pack_receipt_sha256"]), "Training handoff does not prove the full 8/32/256 budget")
    pack_sha = reference["pack_receipt_sha256"]
    packet = pinned_json(pack, pack_sha)
    require(pinned_json(packed / pack.name, pack_sha) == packet, "Transferred and controller pack receipts differ")
    copy_sha = fixed_file(download, cap=MIB)
    copied = c.read_json(download)
    base = base_identity()
    archive_pin = packet["archive"]
    files = packet["reconstructed_files"]
    weight_key = "student_sha256" if kind == "full" else "adapter_sha256"
    terminal = packet["checkpoint_identity"]
    codec = "MOPD-checkpoint-delta-v1+gzip" if kind == "full" else "tar+gzip"
    require(packet["format"] == 1 and packet["run_id"] == run_id and packet["parameterization"] == kind
            and packet["codec"] == codec and packet["purpose"] == "weights-only evaluation backup"
            and packet["exact_resume_supported"] is False and packet["base"] == base
            and packet["checkpoint_relative_path"] in {"checkpoints/final", "checkpoints/batch-00008"}
            and set(terminal) == {"checkpoint_format", "completed_rollout_batches", "optimizer_steps", weight_key}
            and terminal["checkpoint_format"] == 1 and terminal["completed_rollout_batches"] == 8
            and terminal["optimizer_steps"] == 32 and c.is_sha(terminal[weight_key])
            and copied["status"] == "verified" and copied["run_id"] == run_id
            and copied["pack_receipt"] == {"name": pack.name, "bytes": pack.stat().st_size, "sha256": pack_sha}
            and copied["source_base_revision"] == base["revision"]
            and copied["verified_reconstruction_files_in_pack_receipt"] == len(files)
            and archive_pin == copied["archive"] == reference["archive"]
            and set(archive_pin) == {"name", "bytes", "sha256"} and archive_pin["name"] == archive.name
            and type(archive_pin["bytes"]) is int and 0 < archive_pin["bytes"] <= BOUND[kind]
            and c.is_sha(archive_pin["sha256"]), "Training archive, base, completed boundary or download receipt differs")
    weights = c.check_inventory(files, kind)
    require("checkpoint_receipt.json" in files and "training_state.pt" not in files
            and (kind != "lora" or weights == {"adapter_model.safetensors"}), "Unexpected restored model inventory")
    restore_bytes = sum(value["bytes"] for value in files.values())
    require(restore_bytes <= BOUND[kind], "Restore exceeds candidate materialization bound")
    require(archive.stat().st_size == archive_pin["bytes"], "Incomplete compressed archive")
    fixed_file(archive, archive_pin["sha256"], BOUND[kind])
    cfg = pinned_json(config, config_sha)
    require(cfg["run_id"] == run_id and cfg["seed"] == 29 and cfg["arm"] == "C"
            and cfg["parameterization"] == kind and cfg["freeze_embeddings"] is (run_id == FROZEN)
            and cfg["max_rollout_batches"] == 8 and cfg["optimizer_updates_per_rollout"] == 4
            and cfg["training"]["rollout_batch_size"] == 32 and cfg["model_revisions"]["student"] == base["revision"],
            "Source A100 training config differs")
    pins = {str(path): digest for path, digest in ((pack, pack_sha), (packed / pack.name, pack_sha),
            (config, config_sha), (receipt, receipt_sha), (download, copy_sha))}
    require(set(packet["run_metadata_sha256"]) == {"resolved_config.json", "status.json"}
            and all(c.is_sha(digest) for digest in packet["run_metadata_sha256"].values()),
            "Missing source run metadata pins")
    metadata_bytes = 0
    for name in METADATA:
        path = metadata / name
        observed = fixed_file(path, packet["run_metadata_sha256"].get(name), 64 * MIB)
        pins[str(path)] = observed
        if metadata != packed and (packed / name).is_file():
            mirror = packed / name
            pins[str(mirror)] = fixed_file(mirror, observed, 64 * MIB)
        metadata_bytes += path.stat().st_size
    return dict(run=run_id, kind=kind, config=str(config), config_sha256=config_sha, metadata=str(metadata), pins=pins,
                pack=str(pack), pack_sha256=pack_sha, archive=str(archive), archive_sha256=archive_pin["sha256"],
                restore_bytes=restore_bytes, metadata_bytes=metadata_bytes)


def extension_root():
    require(EXTENSION.parent.resolve(strict=True) == EXTENSION.parent, "Extension output parent is redirected")
    EXTENSION.mkdir(mode=0o700, exist_ok=True)
    require(EXTENSION.is_dir() and not EXTENSION.is_symlink() and EXTENSION.stat().st_uid == os.getuid(),
            "Expected our private extension root")


def release_object(run_id, receipt, receipt_sha):
    if run_id in TEACHERS:
        require(receipt is None and receipt_sha is None, "Immutable source baseline needs no training receipt")
        description = {"run": run_id, "kind": "baseline", "model": str(MODELS / BASELINES[run_id])}
    else:
        require(receipt is not None, "An immutable scientific candidate needs an independent training archive receipt")
        description = backup_description(run_id, receipt, receipt_sha)
    audit_sha = fixed_file(AUDIT, AUDIT_SHA) if run_id == FROZEN else None
    return dict(kind=RELEASE_KIND, stage="dev", sealed_inputs=False, automatic_retry=False, max_wall_seconds=WALL,
                run_id=run_id, training_receipt=str(receipt) if receipt else None,
                training_receipt_sha256=receipt_sha, source=description,
                r3_launch_plan_sha256=R3_SHA, graph_profile=GRAPH, selection_rule=rule_identity(), audit_source_sha256=audit_sha,
                extension_source_sha256=fixed_file(Path(__file__).resolve()))


def prepare_release(run_id, receipt, receipt_sha):
    r3_plan()
    release = release_object(run_id, receipt, receipt_sha)
    disk(EXTENSION.parent, GIB)
    extension_root()
    evidence = EXTENSION / run_id
    evidence.mkdir(mode=0o700)
    path = evidence / "release.json"
    print(f"{write_pin(path, release)}  {path}")


def verify_release(run_id, sha):
    require(c.is_sha(sha), "An independently reviewed single-candidate release SHA is required")
    evidence = EXTENSION / run_id
    release = pinned_json(evidence / "release.json", sha)
    path = Path(release["training_receipt"]) if release["training_receipt"] else None
    require(release == release_object(run_id, path, release["training_receipt_sha256"]),
            "Candidate release, sources or archive pins changed")
    return evidence, release


def r3_context(plan, proof_sha, queue_sha, *, verify_queue_results=False):
    require(c.is_sha(proof_sha) and (queue_sha is None or c.is_sha(queue_sha)),
            "Supply a reviewed completed R3 proof SHA, and the reviewed immutable queue SHA if using that route")
    proof = pinned_json(R3 / "proof-completion.json", proof_sha)
    require(proof["launch_plan_sha256"] == R3_SHA and proof["sealed_inputs"] is False,
            "The immutable R3 MixSFT proof differs")
    require(proof["cohort_gate_sha256"] == check_graph_gate(), "Live graph cohort gate differs from R3 proof")
    verify_queue_baseline(R3, proof)
    initial = pinned_json(Path(plan["dev_spec"]), plan["dev_spec_sha256"])
    if queue_sha is None:
        require(not (R3 / "run-queue-started.json").exists(),
                "The immutable four-candidate queue started. Use its separately reviewed completion SHA for the remaining four")
        return proof, initial | {"runtime_sha256": proof["runtime_sha256"], "protocol_sha256": proof["protocol_sha256"]}
    queue = pinned_json(R3 / "queue/complete.json", queue_sha)
    require(queue["status"] == "complete_verified_development_queue" and queue["sealed_inputs"] is False
            and tuple(entry["name"] for entry in queue["candidates"]) == R3_QUEUE
            and queue["report_spec"] == str(R3 / "dev-spec-v5.json"), "The immutable queue is not complete")
    spec = pinned_json(Path(queue["report_spec"]), queue["report_spec_sha256"])
    require(spec == initial | {"runtime_sha256": proof["runtime_sha256"], "protocol_sha256": proof["protocol_sha256"],
            "candidates": spec["candidates"]} and set(spec["candidates"]) == {"MixSFT", *R3_QUEUE}
            and all(spec["candidates"][name] == item for name, item in initial["candidates"].items()),
            "Pinned R3 queue spec differs from the baseline protocol")
    for entry in queue["candidates"]:
        name = entry["name"]
        output = R3 / "results" / name
        require(entry["run"]["returncode"] == 0 and entry["graded_requests"] == 256
                and entry["evaluation"] == spec["candidates"][name]["evaluation"] == str(output)
                and c.is_sha(entry["archive_sha256"]), "R3 queue did not finish successfully")
        verify_same_plan(entry, proof)
        if verify_queue_results:
            require(all(entry[key] == val for key, val in completed(output).items()), f"R3 queue output changed: {name}")
            fixed_file(R3 / "queue" / name / "evaluation.tar.gz", entry["archive_sha256"])
    for name in ("C100", "C000"):
        cell = plan["fulls"][name]
        expected = spec["candidates"][name]
        require(expected == {"kind": "full", "evaluation": str(R3 / "results" / name), "run_id": cell["run"],
                "validation": str(R3 / "queue" / name / "validation.json"),
                "validation_sha256": fixed_file(R3 / "queue" / name / "validation.json", expected["validation_sha256"]),
                "frozen_config_sha256": cell["config_sha256"], "archive_receipt": cell["pack"],
                "archive_receipt_sha256": cell["pack_sha256"]}, f"Unexpected R3 training identity: {name}")
    return proof, spec


def extract_lora(archive, destination, inventory):
    # pack_run writes flat, ordinary tar entries with no PAX/GNU extensions.
    # Bound reads by the independently pinned inventory and verify the gzip trailer.
    deadline = time.monotonic() + 300
    destination.mkdir(mode=0o700)
    seen = set()
    with gzip.open(archive, "rb") as stream:
        for _ in inventory:
            member = tarfile.TarInfo.frombuf(stream.read(tarfile.BLOCKSIZE), "utf-8", "strict")
            require(member.type in {tarfile.REGTYPE, tarfile.AREGTYPE} and member.name in inventory
                    and Path(member.name).name == member.name and member.name not in seen
                    and member.size == inventory[member.name]["bytes"], "Unsafe or unexpected LoRA tar member")
            seen.add(member.name)
            digest = hashlib.sha256()
            remaining = member.size
            with (destination / member.name).open("xb") as target:
                while remaining:
                    data = stream.read(min(MIB, remaining))
                    require(data and time.monotonic() < deadline, "Truncated LoRA member or restore deadline")
                    digest.update(data)
                    target.write(data)
                    remaining -= len(data)
            require(digest.hexdigest() == inventory[member.name]["sha256"], "LoRA tar member digest changed")
            pad = (-member.size) % tarfile.BLOCKSIZE
            require(stream.read(pad) == bytes(pad), "Malformed LoRA archive padding")
        # Inspect trailer inside the gzip context after all expected members.
        tail = stream.read(tarfile.RECORDSIZE + 2 * tarfile.BLOCKSIZE + 1)
        require(2 * tarfile.BLOCKSIZE <= len(tail) <= tarfile.RECORDSIZE + 2 * tarfile.BLOCKSIZE
                and len(tail) % tarfile.BLOCKSIZE == 0 and not any(tail) and not stream.read(1)
                and seen == set(inventory), "Unexpected LoRA archive trailing payload or incomplete inventory")


def restore_lora(evidence, description):
    run_id = description["run"]
    pack = Path(description["pack"])
    archive = Path(description["archive"])
    packet = pinned_json(pack, description["pack_sha256"])
    parent = Path(tempfile.mkdtemp(prefix=f"ee599-stage3-{run_id}-", dir="/dev/shm"))
    custody = evidence / "scratch-custody.json"
    details = {"scratch": str(parent), "archive": str(archive), "archive_sha256": description["archive_sha256"]}
    raw.atomic(custody, details | {"status": "staging"})
    run = parent / run_id
    model = run / packet["checkpoint_relative_path"]
    model.parent.mkdir(mode=0o700, parents=True)
    for name in METADATA:
        source = Path(description["metadata"]) / name
        expected = description["pins"][str(source)]
        fixed_file(source, expected)
        shutil.copyfile(source, run / name)
        fixed_file(run / name, expected)
    extract_lora(archive, model, packet["reconstructed_files"])
    validation = evidence / "validation.json"
    run_tool([str(HF), str(ROOT / "scripts/validate_run.py"), "--run", str(run), "--config", description["config"],
              "--config-sha256", description["config_sha256"], "--training-data", str(ROOT / "data/train.jsonl"),
              "--training-data-sha256", TRAIN_SHA, "--archive-receipt", str(pack), "--archive-receipt-sha256",
              description["pack_sha256"], "--probe-data", str(c.DEV_PATH), "--probe-data-sha256", c.DEV_SHA,
              "--output", str(validation)], evidence / "validate.log", cpu=True)
    for path in sorted(parent.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        require(not path.is_symlink(), "Unexpected link in private LoRA restore")
        path.chmod(0o500 if path.is_dir() else 0o400)
    parent.chmod(0o500)
    raw.atomic(custody, details | {"status": "validated_read_only", "run": str(run), "model": str(model),
                                 "validation_sha256": fixed_file(validation)})
    return parent, model, validation


def validate_scientific(receipt, run_id, description, reference_runtime):
    expected = dict(schema_version=2, status="complete", run_id=run_id, parameterization=description["kind"],
                    arm="C", seed=29, completed_rollout_batches=8, optimizer_steps=32, partial_batch=None,
                    frozen_config_sha256=description["config_sha256"], training_data_sha256=TRAIN_SHA,
                    archive_receipt_sha256=description["pack_sha256"], base_identity=base_identity())
    require(all(receipt[key] == value for key, value in expected.items())
            and receipt["schedule"]["trajectories_per_batch"] == 32 and receipt["schedule"]["ordered_trajectories"] == 256
            and c.is_sha(receipt["schedule"]["ordered_schedule_sha256"]) and receipt["runtime"] == reference_runtime
            and "A100-SXM4-40GB" in receipt["runtime"]["hardware"]["gpu"]
            and receipt["probe"]["dev_sha256"] == c.DEV_SHA and receipt["probe"]["questions"] == 32
            and receipt["probe"]["boundaries"] == 9, "Restored run is not matched, exact 8/32/256 seed-29 training")


def candidate_spec(run_id, description, evidence, validation, cohort_spec):
    if description["kind"] == "baseline":
        expected = cohort_spec["candidates"][run_id]
        require(expected["kind"] == "baseline", "Baseline candidate missing from the immutable R3 source pins")
        return expected | {"evaluation": str(evidence / "result")}
    expected = {"kind": description["kind"], "run_id": run_id, "evaluation": str(evidence / "result"),
                "validation": str(validation), "validation_sha256": fixed_file(validation),
                "frozen_config_sha256": description["config_sha256"], "archive_receipt": description["pack"],
                "archive_receipt_sha256": description["pack_sha256"]}
    if description["kind"] == "lora":
        expected["model_files"] = base_identity()["files"]
    return expected


def audit_frozen(evidence, model, description):
    if description["run"] != FROZEN:
        return None
    fixed_file(AUDIT, AUDIT_SHA)
    report = evidence / "tied-embedding-audit.json"
    run_tool([str(HF), str(AUDIT), "--base", str(BASE), "--checkpoint", str(model), "--pack-receipt", description["pack"],
              "--pack-receipt-sha256", description["pack_sha256"], "--resolved-config",
              str(model.parent.parent / "resolved_config.json"), "--output-json", str(report)],
             evidence / "tied-embedding-audit.log", cpu=True)
    return audit_identity(evidence, description)


def audit_identity(evidence, description, sha=None):
    report = evidence / "tied-embedding-audit.json"
    observed = fixed_file(report, sha, MIB)
    audit = c.read_json(report)
    require(audit["run_id"] == FROZEN and audit["outcome"] == "frozen_exact_match" and audit["freeze_embeddings"] is True
            and audit["model_lock_sha256"] == MODEL_LOCK_SHA and audit["base_revision"] == base_identity()["revision"]
            and audit["pack_receipt_sha256"] == description["pack_sha256"]
            and audit["whole_matrix"]["bitwise_equal"] is True, "Frozen tied-matrix audit did not pass")
    return observed


def run_candidate(run_id, release_sha, proof_sha, queue_sha):
    require(bool(os.environ.get("TMUX")), "Launch only from the approved host tmux session")
    plan = r3_plan()
    evidence, release = verify_release(run_id, release_sha)
    proof, cohort_spec = r3_context(plan, proof_sha, queue_sha)
    require(queue_sha is None or run_id not in {*LEGACY, *TEACHERS},
            "The separately completed immutable R3 queue already owns this candidate")
    description = release["source"]
    trained = description["kind"] != "baseline"
    if trained:
        reference = plan["fulls"]["C100"]
        reference_path = Path(reference["metadata"]) / "status.json"
        reference_runtime = runtime_identity(pinned_json(reference_path, reference["pins"][str(reference_path)]),
                                             pinned_json(Path(reference["config"]), reference["config_sha256"]))
        status_path = Path(description["metadata"]) / "status.json"
        status = pinned_json(status_path, description["pins"][str(status_path)])
        config = pinned_json(Path(description["config"]), description["config_sha256"])
        require(runtime_identity(status, config) == reference_runtime, "Candidate was not trained on the matched A100 runtime")
        if run_id in LEGACY:
            released = plan["fulls"][LEGACY[run_id]]
            require(all(description[field] == released[field] for field in
                        ("run", "config_sha256", "pack_sha256", "archive_sha256", "metadata", "restore_bytes"))
                    and all(description["pins"][name] == digest for name, digest in released["pins"].items()),
                    "Separately released low-rate candidate differs from the R3 archive pin")

    def stop(*_):
        raise KeyboardInterrupt("Operator stopped extension; no automatic retry")

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    # No wait on a missing receipt or on a busy device. The existing GPU lock
    # also serializes extension scratch custody through verified cleanup.
    with lease() as gpu_fd:
        require(queue_sha is not None or not (R3 / "run-queue-started.json").exists(),
                "Immutable queue claimed the local follow-ups; do not duplicate them")
        if trained:
            require(not list(Path("/dev/shm").glob("ee599-stage3-*")), "Prior Stage-3 scratch is present; inspect custody first")
            memory(description["restore_bytes"] + description["metadata_bytes"])
        marker = evidence / "run-started.json"
        output = evidence / "result"
        require(not output.exists() and not output.is_symlink(), "Existing development output; no automatic retry")
        disk(evidence, GIB)
        write_pin(marker, dict(run_id=run_id, release_sha256=release_sha, proof_sha256=proof_sha, queue_sha256=queue_sha,
                              sealed_inputs=False, automatic_retry=False, started_unix=time.time()))
        try:
            verify_sources(R3, plan)
            parent = validation = None
            if description["kind"] == "full":
                parent, model, validation = restore_full(evidence, description, evidence)
            elif description["kind"] == "lora":
                fixed_file(Path(description["archive"]), description["archive_sha256"], BOUND["lora"])
                parent, model, validation = restore_lora(evidence, description)
            else:
                model = Path(description["model"])
            if trained:
                validate_scientific(pinned_json(validation), run_id, description, reference_runtime)
            audit_sha = audit_frozen(evidence, model, description)
            candidate = candidate_spec(run_id, description, evidence, validation, cohort_spec)
            spec = evidence / "dev-spec.json"
            single = cohort_spec | {"candidates": {run_id: candidate}}
            dev_sha = write_pin(spec, single)
            argv = command(BASE if description["kind"] == "lora" else model, run_id, spec, output, WALL)
            if description["kind"] == "lora":
                base_files = candidate["model_files"]
                declaration = pinned_json(model / "adapter_config.json")["base_model_name_or_path"]
                declared = config["models"]["student"]
                require(declared == "models/student" and declaration in {declared, f"/content/mopd-mechanistic/{declared}"},
                        "Same-A100 LoRA did not declare its pinned student base")
                model_sha = hf.object_hash(base_files)
                argv += ["--adapter", str(model), "--adapter-expected-base", declaration,
                         "--adapter-base-sha256", model_sha]
            run_tool(argv + ["--prepare-only"], evidence / "prepare.log", cpu=True)
            ready = pinned_json(output / "manifest.json", cap=8 * MIB)
            protocol = ready["protocol"]
            c.validate_protocol(protocol, "dev", c.DEV_SHA)
            require(ready["comparison_protocol_sha256"] == hf.object_hash(protocol) == proof["protocol_sha256"]
                    and ready["request_plan_sha256"] == proof["request_plan_sha256"]
                    and ready["expected_runtime_sha256"] == proof["runtime_sha256"]
                    and ready["dev_spec_sha256"] == dev_sha and ready["candidate"] == run_id
                    and (description["kind"] != "lora" or ready["artifacts"]["evaluated_adapter_policy"] == c.ADAPTER),
                    "Candidate CPU preflight does not match the frozen R3 request, decoder or runtime")
            verify_sources(R3, plan)
            result = invoke(argv + ["--resume"], evidence / "run.log", output, WALL, gpu_fd=gpu_fd)
            require(result["returncode"] == 0 and not result["sigterm_requested"], "Development evaluator failed; no automatic retry")
            result_evidence = completed(output)
            verify_same_plan(result_evidence, proof)
            evaluation_archive = evidence / "evaluation.tar.gz"
            disk(evidence, GIB)
            run_tool([str(HF), str(ROOT / "scripts/backup_vllm_stage3.py"), "--evaluation", str(output), "--output",
                      str(evaluation_archive)], evidence / "backup.log", cpu=True)
            backup_sha = fixed_file(evaluation_archive)
            disk(evidence)
            cleanup_sha = None
            if trained:
                fixed_file(Path(description["archive"]), description["archive_sha256"])
                remove_full(parent, model, description, evidence)
                require(not parent.exists(), "Private restore remains after cleanup")
                cleanup_sha = fixed_file(evidence / "scratch-cleanup.json")
            receipt = dict(status=COMPLETE, run_id=run_id, stage="dev", sealed_inputs=False, automatic_retry=False,
                           r3_plan_sha256=R3_SHA, r3_proof_sha256=proof_sha, r3_queue_sha256=queue_sha,
                           release_sha256=release_sha, candidate=candidate, spec_sha256=dev_sha, evaluator=result,
                           evaluation=result_evidence, evaluation_archive_sha256=backup_sha, audit_sha256=audit_sha,
                           scratch_cleanup_sha256=cleanup_sha)
            path = evidence / "complete.json"
            print(f"{write_pin(path, receipt)}  {path}")
        except BaseException as exc:
            raw.atomic(evidence / "run-failure.json", dict(error=f"{type(exc).__name__}: {exc}", sealed_inputs=False,
                       automatically_retried=False, recorded_unix=time.time()))
            raise


def verified_extension(run_id, receipt_sha, proof_sha, queue_sha, proof, cohort_spec):
    evidence = EXTENSION / run_id
    receipt = pinned_json(evidence / "complete.json", receipt_sha)
    require(receipt["status"] == COMPLETE and receipt["run_id"] == run_id and receipt["stage"] == "dev"
            and receipt["sealed_inputs"] is False and receipt["automatic_retry"] is False
            and receipt["r3_plan_sha256"] == R3_SHA and receipt["r3_proof_sha256"] == proof_sha
            and receipt["r3_queue_sha256"] == queue_sha and receipt["evaluator"]["returncode"] == 0
            and not (evidence / "run-failure.json").exists(), "Unresolved or off-plan extension result")
    _, release = verify_release(run_id, receipt["release_sha256"])
    description = release["source"]
    expected = candidate_spec(run_id, description, evidence, evidence / "validation.json", cohort_spec)
    spec = pinned_json(evidence / "dev-spec.json", receipt["spec_sha256"])
    require(receipt["candidate"] == expected and spec == cohort_spec | {"candidates": {run_id: expected}},
            "Extension report spec or candidate identity differs")
    result = completed(evidence / "result")
    verify_same_plan(result, proof)
    require(result == receipt["evaluation"], "Extension evaluation evidence changed")
    fixed_file(evidence / "evaluation.tar.gz", receipt["evaluation_archive_sha256"])
    if description["kind"] == "baseline":
        require(receipt["scratch_cleanup_sha256"] is None, "Unexpected scratch receipt for source baseline")
    else:
        cleanup = pinned_json(evidence / "scratch-cleanup.json", receipt["scratch_cleanup_sha256"])
        require(cleanup["status"] == "removed_only_verified_private_tmpfs" and cleanup["retained_archive"] == description["archive"]
                and cleanup["archive_sha256"] == description["archive_sha256"] and not Path(cleanup["scratch"]).exists(),
                "Extension checkpoint cleanup receipt differs")
    if run_id == FROZEN:
        require(c.is_sha(receipt["audit_sha256"]), "Missing frozen tied-matrix audit pin")
        audit_identity(evidence, description, receipt["audit_sha256"])
    else:
        require(receipt["audit_sha256"] is None, "Unexpected tied-matrix audit receipt")
    return expected


def select(report, *, legacy=False, pending=()):
    require(set(pending) <= set(TEACHERS), "Only the two scientific-nonranked teachers may be pending at selection")
    aliases = {run_id: LEGACY.get(run_id, run_id) if legacy else run_id for run_id in RANK_ORDER}
    all_names = {"MixSFT", *TEACHERS, *aliases.values()} - set(pending)
    require(report["stage"] == "dev" and set(report["results"]) == all_names,
            "Selection requires the exact six scientific production-development results and declared baseline set")
    rows = []
    for run_id, name in aliases.items():
        math, following = (report["results"][name]["domains"][domain] for domain in ("math", "if"))
        fmt = following["think_format_ok"]
        require(all(x["questions"] == x["responses"] == 128 for x in (math, following)) and fmt["n"] == 128,
                f"Invalid objective denominators for {run_id}")
        mc, ic, fc = math["correct_responses"], following["correct_responses"], fmt["count"]
        require(all(type(value) is int and 0 <= value <= 128 for value in (mc, ic, fc)), f"Invalid grade counts: {run_id}")
        rows.append(dict(run_id=run_id, report_candidate=name, math_correct=mc, strict_if_correct=ic,
                         think_format_ok=fc, eligible=fc >= 120, accuracy_sum=mc + ic, weaker_domain_correct=min(mc, ic)))
    ranked = sorted((row for row in rows if row["eligible"]), key=lambda r: (-r["accuracy_sum"], -r["weaker_domain_correct"]))
    winner = ranked[0]["run_id"] if ranked else None
    return dict(outcome="stabilized_candidate_selected" if winner else "no stabilized candidate under the prespecified rule",
                winner=winner, candidates=rows, eligible_rank_order=[r["run_id"] for r in ranked], format_minimum=120,
                math_n=128, if_n=128, stage="dev", sealed_inputs=False,
                pending_teacher_baselines=list(pending), complete_nine_model_comparison=not pending,
                overlap="32 fixed training probes overlap development; no sealed-test results enter selection")


def report_cohort(proof_sha, queue_sha, pins, run_selection, *, selection_only=False):
    required = set(CELLS) - (set(LEGACY) if queue_sha is not None else set())
    optional = set(TEACHERS) if queue_sha is None and selection_only else set()
    if queue_sha is None and not selection_only:
        required |= set(TEACHERS)
    require(required <= set(pins) <= required | optional,
            f"Incomplete or unexpected release receipts. Missing {sorted(required - set(pins))}, unexpected {sorted(set(pins) - required - optional)}")
    plan = r3_plan()
    proof, spec = r3_context(plan, proof_sha, queue_sha, verify_queue_results=True)
    candidates = dict(spec["candidates"]) if queue_sha else {"MixSFT": spec["candidates"]["MixSFT"]}
    for run_id in FOLLOWUPS:
        if run_id not in pins:
            continue
        candidates[run_id] = verified_extension(run_id, pins[run_id], proof_sha, queue_sha, proof, spec)
    pending = tuple(name for name in TEACHERS if name not in candidates)
    require(selection_only or not pending, "The full production report requires both teacher baselines")
    for name in pending:
        require(not (EXTENSION / name / "complete.json").is_file(),
                f"{name} has completed. Supply its receipt instead of listing it as pending")
    disk(EXTENSION, GIB)
    output = EXTENSION / ("selection-report" if selection_only else "report")
    output.mkdir(mode=0o700)
    report_spec = output / "dev-spec.json"
    spec_sha = write_pin(report_spec, spec | {"candidates": candidates})
    report = output / "production-dev-report.json"
    verify_sources(R3, plan)
    reporter_output = output / "reporter-output.json" if selection_only else report
    run_tool([str(HF), str(ROOT / "scripts/report_results.py"), "--spec", str(report_spec), "--output", str(reporter_output)],
             output / "report.log", cpu=True, timeout=1800)
    reporter_sha = fixed_file(reporter_output, cap=16 * MIB)
    reporter_output.chmod(0o400)
    built = c.read_json(reporter_output)
    require(built["stage"] == "dev" and built["spec_sha256"] == spec_sha and built["data_sha256"] == c.DEV_SHA
            and built["comparison_protocol_sha256"] == proof["protocol_sha256"]
            and built["runtime_sha256"] == proof["runtime_sha256"] and set(built["results"]) == set(candidates),
            "Reporter result differs from the complete R3 development cohort")
    report_sha = reporter_sha
    if selection_only:
        report_sha = write_pin(report, built | {"report_scope": "complete_scientific_selection_cohort",
                               "pending_teacher_baselines": list(pending), "complete_nine_model_comparison": not pending,
                               "unmodified_reporter_output_sha256": reporter_sha})
    selection = None
    if run_selection or selection_only:
        selection = select(built, legacy=queue_sha is not None, pending=pending) | {
            "report_sha256": report_sha, "source_rule": rule_identity()}
        if selection["winner"]:
            run_id = selection["winner"]
            alias = LEGACY.get(run_id, run_id) if queue_sha else run_id
            config = CONFIG_ROOT / f"{run_id}.json"
            config_pin = candidates[alias]["frozen_config_sha256"]
            validation_entry = candidates[alias]
            validation = pinned_json(Path(validation_entry["validation"]), validation_entry["validation_sha256"])
            resolved = metadata_directory(run_id) / "resolved_config.json"
            selection["frozen_config"] = str(config)
            selection["frozen_config_sha256"] = fixed_file(config, config_pin)
            selection["resolved_config"] = str(resolved)
            selection["resolved_config_sha256"] = fixed_file(resolved, validation["run_file_sha256"]["resolved_config.json"])
        write_pin(output / "selection.json", selection)
    path = output / "complete.json"
    status = "complete_verified_scientific_selection_report" if selection_only else "complete_verified_development_report"
    sha = write_pin(path, dict(status=status, stage="dev", sealed_inputs=False, pending_teacher_baselines=list(pending),
                               r3_launch_plan_sha256=R3_SHA, r3_proof_sha256=proof_sha, r3_queue_sha256=queue_sha,
                               extension_receipt_sha256=pins, report_spec_sha256=spec_sha, report_sha256=report_sha,
                               selection_sha256=fixed_file(output / "selection.json") if selection is not None else None,
                               selection_rule=rule_identity(), candidates=list(candidates)))
    print(f"{sha}  {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prepare = sub.add_parser("prepare", help="CPU-only single candidate pin from an independent verified backup receipt")
    prepare.add_argument("--candidate", required=True, choices=FOLLOWUPS)
    prepare.add_argument("--training-receipt", type=Path)
    prepare.add_argument("--training-receipt-sha256")
    check = sub.add_parser("check", help="CPU-only R3 or prepared candidate integrity check")
    check.add_argument("--candidate", choices=FOLLOWUPS)
    check.add_argument("--release-sha256")
    run = sub.add_parser("run", help="Explicitly released one-candidate production development evaluation")
    run.add_argument("--candidate", choices=FOLLOWUPS, required=True)
    run.add_argument("--release-sha256", required=True)
    report = sub.add_parser("report", help="CPU-only pinned production report after all nine results are complete")
    report.add_argument("--select", action="store_true", help="Apply the frozen exact selection rule to the verified report")
    selection = sub.add_parser("selection-report", help="CPU-only exact selection after all six scientific results")
    for command_parser in (report, selection):
        command_parser.add_argument("--candidate-receipt", action="append", metavar="RUN_ID=SHA256", required=True)
    for command_parser in (run, report, selection):
        command_parser.add_argument("--proof-sha256", required=True)
        command_parser.add_argument("--queue-sha256", help="Only with the separately completed immutable four-candidate queue")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare_release(args.candidate, args.training_receipt.absolute() if args.training_receipt else None,
                        args.training_receipt_sha256)
    elif args.mode == "check":
        require(bool(args.candidate) == bool(args.release_sha256), "Use both --candidate and --release-sha256 together")
        r3_plan()
        if args.candidate:
            verify_release(args.candidate, args.release_sha256)
        print("CPU-only Stage-3 extension integrity check passed")
    elif args.mode == "run":
        run_candidate(args.candidate, args.release_sha256, args.proof_sha256, args.queue_sha256)
    else:
        pins = {}
        for item in args.candidate_receipt:
            name, separator, digest = item.partition("=")
            require(separator and name in FOLLOWUPS and name not in pins and c.is_sha(digest),
                    "Invalid or duplicate extension receipt pin")
            pins[name] = digest
        report_cohort(args.proof_sha256, args.queue_sha256, pins, getattr(args, "select", False),
                      selection_only=args.mode == "selection-report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
