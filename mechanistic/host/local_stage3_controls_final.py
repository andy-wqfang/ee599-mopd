#!/usr/bin/env python3
"""Separately reviewed matched-control dev and whole-roster Stage-3 final lifecycle."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import math
import os
from pathlib import Path
import re
import signal
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
EXT_SHA = "7dd7f6bbbb2597582674f7b4c825455bc99642ec5d65963e58c133949b0e3b17"
HOST_SHA = "af7c5fde8fd7e246d6bef0e8fb94767bb3bc9ee314bac63b58e71d76b8d095a5"
for name, digest in (("local_stage3_3090.py", HOST_SHA), ("local_stage3_dev_extension.py", EXT_SHA)):
    if hashlib.sha256((ROOT / "host" / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Pinned host dependency differs: {name}")
sys.path.insert(0, str(ROOT))
from host import local_stage3_3090 as host, local_stage3_dev_extension as x
from scripts import report_results as reporter
from scripts.train import resolve_config
from scripts.validate_run import parse_json

OUT = ROOT / "evals/vllm-stage3-graph-r2-controls-final-v1"
CONTROL = OUT / "controls-dev"
FINAL = OUT / "final"
RESTORE_ROOT = Path("/dev/shm")
MATCHED = x.LOGS / "stage2-matched-ab"
IDENTITY = x.LOGS / "stage3-final-dataset-identity.json"
PROOF_SHA = "33cb15672d26976f97055bcb2036ada68cbed48a9e5ab048a5779d33d2050b07"
MAKER_SHA = "dc6f71762fe34513730158731a2c17f31bdd489b98281e2814ccf902e634bd74"
ARMS = {"A": "math_teacher", "B": "if_teacher"}
BASELINES = ("MixSFT", "RL-Math", "RL-IF")
STANDARD = (x.C000_1E6, x.C100_1E6, x.C101, x.LORA)
EXTRA = (x.C100_3E6, x.FROZEN)
FINAL_DOMAINS = {"math": 480, "if": 841}
BENCH = {f"{domain}/{name}": count for (domain, name), count in reporter.FINAL_SPLITS.items()}
GIB, MIB = 2**30, 2**20
MAX_MODEL_WALL = 12 * 3600
BOOTSTRAP = {"bootstrap_draws": 2000, "bootstrap_seed": 1701}
FINAL_LIMITS = {"authorization": 3600, "restore_or_model_verification": 1800, "continuation_custody": 1800,
                "prepare_only": 1800, "manifest_and_source_check": 600, "evaluator_watchdog_reserve": 120,
                "evaluator_clean_stop_reserve": 40, "completion_verification": 1200, "backup_and_cleanup": 2400,
                "interruption_attestation": 600, "cohort_reverification_pass": 3600,
                "paired_reporter": 3600, "report_verification_and_publication": 600}
c, hf, raw = x.c, x.hf, x.raw
require, fixed = x.require, x.fixed_file


def present(path):
    return path.exists() or path.is_symlink()


@contextmanager
def final_phase(name, observed):
    """Local phase limit plus measured elapsed. The GPU has its own clean watchdog."""
    limit = FINAL_LIMITS[name]
    started = time.monotonic()
    old = signal.getsignal(signal.SIGALRM)
    require(signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0), "Nested final phase alarms are unsupported")

    def expired(*_):
        raise TimeoutError(f"Final {name} exceeded its {limit}s local wall limit")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        observed[name] = time.monotonic() - started


def pinned(path, digest, cap=MIB):
    require(c.is_sha(digest), f"Separately reviewed SHA is required for {path.name}")
    return x.pinned_json(path, digest, cap)


def fresh_root(path):
    require(path.is_relative_to(OUT) and OUT.parent.resolve(strict=True) == OUT.parent, "Invalid follow-up output path")
    require(not present(path), f"Existing follow-up claim: {path}")
    for parent in reversed([p for p in path.parents if p.is_relative_to(OUT)]):
        parent.mkdir(mode=0o700, exist_ok=True)
        require(parent.is_dir() and not parent.is_symlink() and parent.stat().st_uid == os.getuid(), "Unsafe output ancestor")
    path.mkdir(mode=0o700)


def dependency_pins():
    return {"wrapper_sha256": fixed(Path(__file__).resolve()), "extension_sha256": fixed(ROOT / "host/local_stage3_dev_extension.py", EXT_SHA),
            "host_sha256": fixed(ROOT / "host/local_stage3_3090.py", HOST_SHA),
            "roster_maker_sha256": fixed(ROOT / "scripts/make_roster.py", MAKER_SHA), "rules": x.rule_identity()}


def cohort_context():
    plan = x.r3_plan()
    proof, cohort = x.r3_context(plan, PROOF_SHA, None)
    return plan, proof, cohort


def selection_context(selection_sha, matched_sha):
    require(c.is_sha(selection_sha), "Expected exact selection decision SHA")
    plan_path = MATCHED / selection_sha / "plan.json"
    matched = pinned(plan_path, matched_sha)
    origin = matched["origin"]
    require(matched["schema"] == "stage2-matched-ab-plan-v1" and matched["session"] == "ee599-gpu"
            and matched["make_roster_sha256"] == MAKER_SHA and origin["selection_sha256"] == selection_sha
            and matched["remote_config_dir"] == f"configs/stage2-matched-ab-{selection_sha}"
            and set(matched["controls"]) == set(ARMS), "Invalid Stage-2 matched plan identity")
    location = x.EXTENSION / "selection-report"
    completion = pinned(location / "complete.json", origin["completion_sha256"])
    selection = pinned(location / "selection.json", selection_sha)
    report = pinned(location / "production-dev-report.json", origin["report_sha256"], 16 * MIB)
    _, proof, cohort = cohort_context()
    pending = tuple(completion["pending_teacher_baselines"])
    require(completion["status"] == "complete_verified_scientific_selection_report" and completion["stage"] == "dev"
            and completion["sealed_inputs"] is False and completion["r3_launch_plan_sha256"] == x.R3_SHA
            and completion["r3_proof_sha256"] == PROOF_SHA and completion["r3_queue_sha256"] is None
            and completion["selection_sha256"] == selection_sha and completion["report_sha256"] == origin["report_sha256"]
            and completion["selection_rule"] == selection["source_rule"] == x.rule_identity()
            and selection["report_sha256"] == origin["report_sha256"] and report["pending_teacher_baselines"] == list(pending)
            and report["stage"] == "dev" and report["data_sha256"] == c.DEV_SHA
            and report["comparison_protocol_sha256"] == proof["protocol_sha256"] and report["runtime_sha256"] == proof["runtime_sha256"],
            "Selection did not originate in the completed R3 development cohort")
    expected = x.select(report, pending=pending)
    winner = expected["winner"]
    require(winner in x.CELLS and all(selection[key] == value for key, value in expected.items()) and origin["winner"] == winner,
            "No eligible winner or selection disagrees with the frozen rule")
    raw_report = pinned(location / "reporter-output.json", report["unmodified_reporter_output_sha256"], 16 * MIB)
    dev_spec = pinned(location / "dev-spec.json", completion["report_spec_sha256"])
    extensions = completion["extension_receipt_sha256"]
    require(set(extensions) == set(x.CELLS) | (set(x.TEACHERS) - set(pending)) and dev_spec["stage"] == "dev"
            and dev_spec["data"] == str(c.DEV_PATH) and dev_spec["data_sha256"] == c.DEV_SHA
            and set(dev_spec["candidates"]) == set(completion["candidates"]) == set(report["results"])
            and set(dev_spec["candidates"]) == {"MixSFT", *extensions}
            and raw_report["spec_sha256"] == completion["report_spec_sha256"] and raw_report["stage"] == "dev"
            and report == (raw_report | {"report_scope": "complete_scientific_selection_cohort",
                "pending_teacher_baselines": list(pending), "complete_nine_model_comparison": not pending,
                "unmodified_reporter_output_sha256": report["unmodified_reporter_output_sha256"]}),
            "Selection report and its complete development manifest disagree")
    require(x.verified_extension(winner, extensions[winner], PROOF_SHA, None, proof, cohort) == dev_spec["candidates"][winner],
            "The selected run no longer matches the independently pinned development evaluation")
    source = x.CONFIG_ROOT / f"{winner}.json"
    source_sha = x.CELLS[winner][1]
    resolved = x.metadata_directory(winner) / "resolved_config.json"
    resolved_sha = selection["resolved_config_sha256"]
    cfg = pinned(resolved, resolved_sha)
    require(selection["frozen_config"] == str(source) and selection["frozen_config_sha256"] == source_sha
            and selection["resolved_config"] == str(resolved) and origin["winner_config_path"] == str(resolved)
            and origin["winner_config_sha256"] == resolved_sha and origin["winner_frozen_sha256"] == source_sha
            and resolve_config(pinned(source, source_sha)) == cfg, "Matched plan does not preserve the exact winning resolved config")
    roster = pinned(plan_path.parent / "controls-roster.json", matched["files"]["controls-roster.json"])
    require(len(roster["runs"]) == 2, "Expected both matched configs")
    controls = {}
    for index, arm in enumerate(ARMS, 1):
        name = control_name(winner, arm)
        filename = f"{name}.json"
        path = plan_path.parent / filename
        sha = matched["files"][filename]
        row = roster["runs"][index - 1]
        require(matched["controls"][arm] == dict(run_id=name, config=filename, teacher=ARMS[arm])
                and (row["priority"], row["run_id"], row["config"], row["sha256"]) == (index, name, filename, sha),
                "Control roster identity differs")
        control = pinned(path, sha)
        validate_control(cfg, resolved_sha, control, arm)
        controls[arm] = (path, sha, control)
    require(set(matched["files"]) == {"controls-roster.json", *(path.name for path, _, _ in controls.values())},
            "Matched plan has unapproved files")
    return origin, controls


def control_name(winner, arm):
    match = re.fullmatch(r"(full(?:-freezeemb)?|lora)-C([01]{3})-(lr[0-9]+e[0-9]+)-seed29", winner)
    require(match is not None and arm in ARMS, "Unexpected selected control naming")
    return f"{match[1]}-{arm}{match[2]}-{match[3]}-seed29"


def validate_control(winner, winner_sha, control, arm):
    name = control_name(winner["run_id"], arm)
    expected = winner | {"arm": arm, "run_id": name, "output_dir": str(Path(winner["output_dir"]).with_name(name)),
                         "matched_arm_c": {"run_id": winner["run_id"], "config_sha256": winner_sha}}
    require(winner["arm"] == "C" and winner["seed"] == 29 and winner["max_rollout_batches"] == 8
            and winner["optimizer_updates_per_rollout"] == 4 and winner["training"]["rollout_batch_size"] == 32
            and resolve_config(control) == expected, f"Arm {arm} changed a non-routing winning training setting")


def control_description(arm, origin, config, matched_sha, end_sha):
    path, config_sha, cfg = config
    run, kind = cfg["run_id"], cfg["parameterization"]
    end_path = path.with_name(f"{run}-end-to-end.json")
    end = pinned(end_path, end_sha)
    expected_end = dict(phase="done", outcome="complete_verified_backup", backup_verified=True, exit_code=0,
                        run_id=run, arm=arm, session="ee599-gpu", plan_sha256=matched_sha,
                        selection_sha256=origin["selection_sha256"], selection_complete_sha256=origin["completion_sha256"],
                        report_sha256=origin["report_sha256"], winner=origin["winner"],
                        winner_config_sha256=origin["winner_config_sha256"], winner_frozen_sha256=origin["winner_frozen_sha256"],
                        control_config=str(path), control_config_sha256=config_sha)
    require(all(end[key] == value for key, value in expected_end.items()), "Matched control terminal handoff differs")
    custody = x.LOGS / "controller"
    train_id, pack_id = (f"{phase}-{run.lower()}" for phase in ("train", "pack"))
    terminal = {}
    pins = {str(path): config_sha, str(end_path): end_sha}
    for job in (train_id, pack_id):
        job_path = custody / job / "receipt.json"
        digest = fixed(job_path, cap=MIB)
        state = pinned(job_path, digest)
        require(state["job_id"] == job and state["phase"] == "finished" and state["returncode"] == 0
                and state["stop_reason"] is None and state["error"] is None and re.fullmatch(r"[0-9a-f]{32}", state["attempt"]),
                "Matched train or pack terminal receipt failed")
        terminal[job] = digest
        pins[str(job_path)] = digest
    meta = custody / train_id / "metadata"
    pack_meta = custody / pack_id / "metadata"
    local = ROOT / "checkpoints" / run
    pack_path = local / "final-eval-archive.json"
    archive = local / ("final-eval.delta.gz" if kind == "full" else "final-eval.tar.gz")
    download = local / "final-eval-download.json"
    published = end["verified_backup"]
    pack_sha = published["pack_receipt_sha256"]
    packet = pinned(pack_path, pack_sha)
    pin = packet["archive"]
    base = x.base_identity()
    identity = packet["checkpoint_identity"]
    param = "student_sha256" if kind == "full" else "adapter_sha256"
    routes = dict.fromkeys(("math", "if"), ARMS[arm])
    download_sha = fixed(download, cap=MIB)
    copied = pinned(download, download_sha)
    route_receipt = dict(run_id=run, arm=arm, parameterization=kind, matched_arm_c=cfg["matched_arm_c"],
                         archive=pin, archive_path=str(archive), download_receipt=str(download), pack_receipt_sha256=pack_sha,
                         checkpoint_identity=identity, teacher_by_prompt_domain=routes,
                         actual_teacher_score_counts={"math": 128, "if": 128}, completed_rollout_batches=8,
                         optimizer_steps=32, raw_rollouts=256, fixed_probes=9)
    require(all(published[key] == value for key, value in route_receipt.items())
            and packet["format"] == 1 and packet["parameterization"] == kind and packet["run_id"] == run and packet["base"] == base
            and packet["purpose"] == "weights-only evaluation backup" and packet["exact_resume_supported"] is False
            and packet["codec"] == ("MOPD-checkpoint-delta-v1+gzip" if kind == "full" else "tar+gzip")
            and packet["checkpoint_relative_path"] in {"checkpoints/final", "checkpoints/batch-00008"}
            and identity["completed_rollout_batches"] == 8 and identity["optimizer_steps"] == 32 and c.is_sha(identity[param])
            and pin["name"] == archive.name and pin["bytes"] == archive.stat().st_size and c.is_sha(pin["sha256"])
            and copied["status"] == "verified" and copied["session"] == "ee599-gpu" and copied["run_id"] == run
            and copied["remote_run_dir"] == f"/content/mopd-mechanistic/runs/{run}"
            and copied["archive"] == pin and copied["source_base_revision"] == base["revision"]
            and copied["pack_receipt"] == {"name": pack_path.name, "bytes": pack_path.stat().st_size, "sha256": pack_sha},
            "Matched checkpoint, route, terminal budget, base, or transfer differs")
    files = packet["reconstructed_files"]
    weights = c.check_inventory(files, kind)
    packed_size = sum(entry["bytes"] for entry in files.values())
    require(0 < packed_size <= x.BOUND[kind] and "checkpoint_receipt.json" in files and "training_state.pt" not in files
            and (kind != "lora" or weights == {"adapter_model.safetensors"})
            and copied["verified_reconstruction_files_in_pack_receipt"] == len(files), "Unexpected matched restore inventory")
    fixed(archive, pin["sha256"], x.BOUND[kind])
    pins.update({str(pack_path): pack_sha, str(pack_meta / pack_path.name): fixed(pack_meta / pack_path.name, pack_sha),
                 str(download): download_sha})
    metadata_bytes = 0
    require(set(packet["run_metadata_sha256"]) == {"resolved_config.json", "status.json"}, "Missing terminal metadata identity")
    for name in host.METADATA:
        src = meta / name
        pins[str(src)] = fixed(src, packet["run_metadata_sha256"].get(name), 64 * MIB)
        metadata_bytes += src.stat().st_size
        if (pack_meta / name).is_file():
            pins[str(pack_meta / name)] = fixed(pack_meta / name, pins[str(src)], 64 * MIB)
    resolved = pinned(meta / "resolved_config.json", pins[str(meta / "resolved_config.json")])
    state = pinned(meta / "status.json", pins[str(meta / "status.json")])
    require(resolved == resolve_config(cfg) and state["run_id"] == run and state["status"] == "complete"
            and state["completed_rollout_batches"] == 8 and state["optimizer_steps"] == 32 and state["partial_batch"] is None
            and state["teacher_by_prompt_domain"] == routes and state["final_" + param] == identity[param]
            and state["hardware"]["gpu"] == "NVIDIA A100-SXM4-40GB" and state["train_file_sha256"] == x.TRAIN_SHA,
            "Controller training status or matched config differs from authenticated archive")
    return dict(run=run, kind=kind, config=str(path), config_sha256=config_sha, metadata=str(meta), pins=pins,
                pack=str(pack_path), pack_sha256=pack_sha, archive=str(archive), archive_sha256=pin["sha256"],
                restore_bytes=packed_size, metadata_bytes=metadata_bytes), terminal


def arm_release(arm, selection_sha, matched_sha, end_sha):
    origin, configs = selection_context(selection_sha, matched_sha)
    desc, terminal = control_description(arm, origin, configs[arm], matched_sha, end_sha)
    return dict(schema="matched-stage3-dev-release-v1", stage="dev", sealed_inputs=False, automatic_retry=False,
                arm=arm, selection_sha256=selection_sha, matched_plan_sha256=matched_sha, arm_end_sha256=end_sha,
                winner=origin["winner"], controller_receipts=terminal, source=desc, proof_sha256=PROOF_SHA, pins=dependency_pins())


def check_arm_release(arm, digest):
    evidence = CONTROL / f"Arm-{arm}"
    release = pinned(evidence / "release.json", digest)
    require(release == arm_release(arm, release["selection_sha256"], release["matched_plan_sha256"], release["arm_end_sha256"]),
            "Matched control development release is not the independently validated source")
    return evidence, release


def restore(evidence, desc):
    require(not list(RESTORE_ROOT.glob("ee599-stage3-*")), "Prior Stage-3 scratch exists; inspect before restoring another model")
    host.disk(evidence, GIB)
    host.memory(desc["restore_bytes"] + desc["metadata_bytes"])
    for path, sha in desc["pins"].items():
        fixed(Path(path), sha)
    fixed(Path(desc["archive"]), desc["archive_sha256"], x.BOUND[desc["kind"]])
    return (host.restore_full(evidence, desc, evidence) if desc["kind"] == "full" else x.restore_lora(evidence, desc))


def adapter_args(desc, model):
    if desc["kind"] != "lora":
        return []
    config = pinned(Path(desc["config"]), desc["config_sha256"])
    declared = config["models"]["student"]
    release = c.read_json(model / "adapter_config.json")
    source = release["base_model_name_or_path"]
    require(declared == "models/student" and source in {declared, f"/content/mopd-mechanistic/{declared}"}, "Unpinned native LoRA base")
    return ["--adapter", str(model), "--adapter-expected-base", source,
            "--adapter-base-sha256", hf.object_hash(x.base_identity()["files"])]


def verify_ab_validation(arm, release, receipt):
    desc = release["source"]
    require(receipt["schema_version"] == 2 and receipt["status"] == "complete" and receipt["arm"] == arm
            and receipt["run_id"] == desc["run"] and receipt["parameterization"] == desc["kind"] and receipt["seed"] == 29
            and receipt["completed_rollout_batches"] == 8 and receipt["optimizer_steps"] == 32 and receipt["partial_batch"] is None
            and receipt["schedule"]["trajectories_per_batch"] == 32 and receipt["schedule"]["ordered_trajectories"] == 256
            and receipt["teacher_by_prompt_domain"] == dict.fromkeys(("math", "if"), ARMS[arm])
            and receipt["training_data_sha256"] == x.TRAIN_SHA and receipt["base_identity"] == x.base_identity()
            and receipt["probe"]["questions"] == 32 and receipt["probe"]["boundaries"] == 9 and receipt["probe"]["dev_sha256"] == c.DEV_SHA
            and receipt["archive_receipt_sha256"] == desc["pack_sha256"] and receipt["frozen_config_sha256"] == desc["config_sha256"],
            "Independent matched scientific validation differs from the authorized arm")
    winner_evidence = x.EXTENSION / release["winner"]
    matched = pinned(MATCHED / release["selection_sha256"] / "plan.json", release["matched_plan_sha256"])
    selection = pinned(x.EXTENSION / "selection-report/complete.json", matched["origin"]["completion_sha256"])
    winner_sha = selection["extension_receipt_sha256"][release["winner"]]
    winner_receipt = pinned(winner_evidence / "complete.json", winner_sha)
    _, proof, cohort = cohort_context()
    winner = x.verified_extension(release["winner"], winner_sha, PROOF_SHA, None, proof, cohort)
    require(winner_receipt["candidate"] == winner, "Matched winner changed since selection")
    reference = pinned(Path(winner["validation"]), winner["validation_sha256"])
    require(receipt["runtime"] == reference["runtime"] and receipt["schedule"] == reference["schedule"],
            "Matched control does not share the exact selected training runtime and prompt schedule")


def evaluator_manifest(output, name, stage, spec_sha, proof, expected_protocol):
    manifest = c.read_json(output / "manifest.json")
    require(manifest["candidate"] == name and manifest["protocol"]["stage"] == stage
            and manifest["comparison_protocol_sha256"] == hf.object_hash(manifest["protocol"]) == expected_protocol
            and manifest["expected_runtime_sha256"] == proof["runtime_sha256"], "Candidate manifest differs from frozen profile")
    if stage == "dev":
        require(manifest["dev_spec_sha256"] == spec_sha and manifest["frozen_final_spec_sha256"] is None
                and manifest["request_plan_sha256"] == proof["request_plan_sha256"], "Matched dev plan differs from R3")
    else:
        require(manifest["frozen_final_spec_sha256"] == spec_sha and manifest["dev_spec_sha256"] is None,
                "Final result was not generated under the independently frozen whole roster")
    return manifest


def backup_and_remove(evidence, output, scratch, desc):
    path = evidence / "evaluation.tar.gz"
    host.disk(evidence, GIB)
    host.run_tool([str(host.HF), str(ROOT / "scripts/backup_vllm_stage3.py"), "--evaluation", str(output),
                   "--output", str(path)], evidence / "backup.log", cpu=True, timeout=1800)
    digest = fixed(path)
    cleanup = None
    if scratch is not None:
        parent, model, _ = scratch
        fixed(Path(desc["archive"]), desc["archive_sha256"])
        host.remove_full(parent, model, desc, evidence)
        cleanup = fixed(evidence / "scratch-cleanup.json")
    host.disk(evidence)
    return digest, cleanup


def run_ab(arm, digest):
    require(bool(os.getenv("TMUX")), "Use the separately reviewed approved host tmux session")
    evidence, release = check_arm_release(arm, digest)
    desc = release["source"]
    plan, proof, cohort = cohort_context()
    name, output = f"Arm-{arm}", evidence / "result"
    with host.lease() as fd:
        x.write_pin(evidence / "run-started.json", {"release_sha256": digest, "stage": "dev", "sealed_inputs": False})
        try:
            scratch = restore(evidence, desc)
            _, model, validation = scratch
            verify_ab_validation(arm, release, c.read_json(validation))
            source = x.candidate_spec(name, desc, evidence, validation, cohort) | {"run_id": desc["run"]}
            if desc["kind"] == "lora":
                source["model_files"] = x.base_identity()["files"]
            spec = evidence / "dev-spec.json"
            spec_sha = x.write_pin(spec, cohort | {"candidates": {name: source}})
            args = host.command(host.BASE if desc["kind"] == "lora" else model, name, spec, output, x.WALL)
            args += adapter_args(desc, model)
            host.run_tool(args + ["--prepare-only"], evidence / "prepare.log", cpu=True)
            evaluator_manifest(output, name, "dev", spec_sha, proof, proof["protocol_sha256"])
            host.verify_sources(x.R3, plan)
            attempt = host.invoke(args + ["--resume"], evidence / "evaluate.log", output, x.WALL, gpu_fd=fd)
            require(attempt["returncode"] == 0, "Matched development did not complete; no automatic retry")
            result = host.completed(output)
            host.verify_same_plan(result, proof)
            archive, cleanup = backup_and_remove(evidence, output, scratch, desc)
            target = evidence / "complete.json"
            result_sha = x.write_pin(target, dict(schema="matched-stage3-dev-complete-v1", stage="dev", sealed_inputs=False,
                arm=arm, release_sha256=digest, proof_sha256=PROOF_SHA, expected=source, evaluation=result, attempt=attempt,
                dev_spec_sha256=spec_sha, archive_sha256=archive, cleanup_sha256=cleanup))
            print(f"{result_sha}  {target}")
        except BaseException as error:
            raw.atomic(evidence / "run-failure.json", {"status": "manual_review", "error": f"{type(error).__name__}: {error}"})
            raise


def completed_control(arm, digest, origin, matched_sha, proof):
    evidence = CONTROL / f"Arm-{arm}"
    receipt = pinned(evidence / "complete.json", digest)
    _, release = check_arm_release(arm, receipt["release_sha256"])
    desc = release["source"]
    require(receipt["schema"] == "matched-stage3-dev-complete-v1" and receipt["stage"] == "dev" and receipt["sealed_inputs"] is False
            and receipt["arm"] == arm and receipt["proof_sha256"] == PROOF_SHA and receipt["attempt"]["returncode"] == 0
            and release["selection_sha256"] == origin["selection_sha256"] and release["matched_plan_sha256"] == matched_sha
            and not present(evidence / "run-failure.json"), "Unresolved or different matched development result")
    expected = receipt["expected"]
    validation = evidence / "validation.json"
    require(expected == (x.candidate_spec(f"Arm-{arm}", desc, evidence, validation, {}) | {"run_id": desc["run"]}),
            "Matched dev validation or pack spec differs")
    verify_ab_validation(arm, release, pinned(validation, expected["validation_sha256"]))
    output = evidence / "result"
    result = host.completed(output)
    host.verify_same_plan(result, proof)
    require(result == receipt["evaluation"], "Matched dev artifact changed")
    dev_spec = pinned(evidence / "dev-spec.json", receipt["dev_spec_sha256"])
    require(dev_spec["stage"] == "dev" and dev_spec["engine_profile"] == host.GRAPH and dev_spec["data"] == str(c.DEV_PATH)
            and dev_spec["data_sha256"] == c.DEV_SHA and dev_spec["candidates"] == {f"Arm-{arm}": expected}
            and dev_spec["protocol_sha256"] == proof["protocol_sha256"] and dev_spec["runtime_sha256"] == proof["runtime_sha256"],
            "Matched development spec changed")
    evaluator_manifest(output, f"Arm-{arm}", "dev", receipt["dev_spec_sha256"], proof, proof["protocol_sha256"])
    fixed(evidence / "evaluation.tar.gz", receipt["archive_sha256"])
    cleanup = pinned(evidence / "scratch-cleanup.json", receipt["cleanup_sha256"])
    require(cleanup["status"] == "removed_only_verified_private_tmpfs" and cleanup["retained_archive"] == desc["archive"]
            and cleanup["archive_sha256"] == desc["archive_sha256"] and not present(Path(cleanup["scratch"])), "Matched dev cleanup differs")
    return expected, desc


def finalists(winner):
    require(winner in {*STANDARD, *EXTRA}, "Missing stabilized Arm-C finalist")
    return (*BASELINES, *STANDARD, *((winner,) if winner in EXTRA else ()), "Arm-A", "Arm-B")


def full_dev(completion_sha, origin, proof, cohort):
    base = x.EXTENSION / "report"
    complete = pinned(base / "complete.json", completion_sha)
    pins = complete["extension_receipt_sha256"]
    require(complete["status"] == "complete_verified_development_report" and complete["stage"] == "dev"
            and complete["sealed_inputs"] is False and complete["r3_launch_plan_sha256"] == x.R3_SHA
            and complete["r3_proof_sha256"] == PROOF_SHA and complete["r3_queue_sha256"] is None
            and complete["selection_rule"] == x.rule_identity() and complete["pending_teacher_baselines"] == []
            and set(pins) == set(x.FOLLOWUPS), "Missing complete nine-model R3 development cohort")
    candidates = {"MixSFT": cohort["candidates"]["MixSFT"]}
    descriptions = {}
    for run in x.FOLLOWUPS:
        expected = x.verified_extension(run, pins[run], PROOF_SHA, None, proof, cohort)
        candidates[run] = expected
        receipt = pinned(x.EXTENSION / run / "complete.json", pins[run])
        release = pinned(x.EXTENSION / run / "release.json", receipt["release_sha256"])
        descriptions[run] = release["source"]
    descriptions["MixSFT"] = {"kind": "baseline", "model": str(host.BASE), "run": "MixSFT"}
    spec = pinned(base / "dev-spec.json", complete["report_spec_sha256"])
    report = pinned(base / "production-dev-report.json", complete["report_sha256"], 16 * MIB)
    require(spec == cohort | {"candidates": candidates} and complete["candidates"] == list(candidates)
            and report["stage"] == "dev" and report["data_sha256"] == c.DEV_SHA
            and report["spec_sha256"] == complete["report_spec_sha256"]
            and report["comparison_protocol_sha256"] == proof["protocol_sha256"] and report["runtime_sha256"] == proof["runtime_sha256"]
            and x.select(report)["winner"] == origin["winner"], "Completed nine-model dev report or selected winner differs")
    return candidates, descriptions


def dataset_manifest(digest):
    identity = pinned(IDENTITY, digest)
    required = {"schema", "stage", "path", "sha256", "questions", "responses", "benchmark_questions"}
    require(set(identity) == required and identity["schema"] == "stage3-final-dataset-metadata-v1"
            and identity["stage"] == "final" and c.is_sha(identity["sha256"]) and identity["sha256"] != c.DEV_SHA
            and identity["questions"] == 901 and identity["responses"] == 1321 and identity["benchmark_questions"] == BENCH,
            "Final custodian metadata lacks independent identity and exact benchmark counts")
    path = Path(identity["path"])
    # Treat this path as opaque. No exists/stat/resolve/open on it here.
    require(path.is_absolute() and str(path) == identity["path"] and ".." not in path.parts and path != c.DEV_PATH
            and path.suffix == ".jsonl" and not path.is_relative_to(OUT) and path != IDENTITY, "Invalid opaque final input path")
    return identity


def dev_cost(output):
    summary = c.read_json(output / "summary.json")
    grouped = {domain: {"seconds": [], "tokens": 0} for domain in FINAL_DOMAINS}
    for chunk in summary["chunk_timings"]:
        seconds, tokens = chunk["generation_seconds"], chunk["generated_tokens"]
        require(type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0 and type(tokens) is int and tokens > 0,
                "Missing measured development throughput")
        row = grouped[chunk["domain"]]
        row["seconds"].append(tokens / seconds)
        row["tokens"] += tokens
    require(all(len(row["seconds"]) == 4 and row["tokens"] > 0 for row in grouped.values()), "Incomplete per-domain timing")
    artifacts = [output / "responses.jsonl", output / "request-plan.json", *output.glob("raw-chunk-*.json")]
    bytes_seen = sum(path.stat().st_size for path in artifacts)
    wall = summary["invocation_elapsed_seconds"]
    gen = summary["total_committed_generation_seconds"]
    grading = summary["grading_seconds"]
    require(all(type(item) in (int, float) and math.isfinite(item) and item > 0 for item in (wall, gen, grading)),
            "Missing complete measured development wall")
    return {"slowest_dev_chunk_tokens_per_s": {d: min(r["seconds"]) for d, r in grouped.items()},
            "dev_generated_tokens": sum(r["tokens"] for r in grouped.values()), "observed_raw_prompt_graded_bytes": bytes_seen,
            "dev_overhead_seconds": max(0., wall - gen - grading), "dev_grading_seconds": grading}


def estimate(measured, kind="full"):
    cap = {"math": 8192, "if": 1024}
    projection = sum(FINAL_DOMAINS[domain] * cap[domain] / measured["slowest_dev_chunk_tokens_per_s"][domain]
                     for domain in FINAL_DOMAINS)
    evaluator_overhead = measured["dev_overhead_seconds"] + measured["dev_grading_seconds"] * 1321 / 256
    wall = max(3 * 3600, int(math.ceil((projection + evaluator_overhead) * 1.5 / 300) * 300))
    require(wall <= MAX_MODEL_WALL, "Development-derived candidate bound exceeds 12 hours; stop before any final access")
    token_max = sum(FINAL_DOMAINS[d] * cap[d] for d in cap)
    # Price prompt/graded/uncompressed raw plus separately retained compressed backup,
    # with a floor and margin. This is an estimate, not a hard serialization bound.
    per_token = max(64, 1.5 * measured["observed_raw_prompt_graded_bytes"] / measured["dev_generated_tokens"])
    durable = math.ceil(max(GIB, (token_max * per_token * 2 + 128 * MIB)) / (128 * MIB)) * 128 * MIB
    names = ("restore_or_model_verification", "prepare_only", "manifest_and_source_check", "evaluator_watchdog_reserve",
             "evaluator_clean_stop_reserve", "completion_verification", "backup_and_cleanup")
    initial = {name: FINAL_LIMITS[name] for name in names}
    continuation = {name: FINAL_LIMITS[name] for name in names if name not in {"restore_or_model_verification", "prepare_only"}}
    continuation |= {"continuation_custody": FINAL_LIMITS["continuation_custody"]}
    planning_allowance = {"restore_or_model_verification": 600 if kind == "full" else 300, "prepare_only": 300,
                          "manifest_and_source_check": 120, "completion_verification": 180, "backup_and_cleanup": 300}
    return measured | {"upper_cap_tokens": token_max, "cap_scaled_generation_seconds": projection,
                       "evaluator_overhead_projected_seconds": evaluator_overhead,
                       "max_wall_per_invocation_seconds": wall, "durable_estimate_bytes": durable,
                       "end_to_end_planning_seconds": math.ceil(projection + evaluator_overhead + sum(planning_allowance.values())),
                       "estimated_outside_evaluator_phase_seconds": planning_allowance,
                       "outside_evaluator_phase_limits_seconds": initial,
                       "primary_model_operational_bound_seconds": wall + sum(initial.values()),
                       "continuation_outside_evaluator_phase_limits_seconds": continuation,
                       "continuation_model_operational_bound_seconds": wall + sum(continuation.values())}


def cohort_projection(projected):
    outer = {"authorization": FINAL_LIMITS["authorization"],
             "before_report_roster_reverification": FINAL_LIMITS["cohort_reverification_pass"],
             "paired_reporter": FINAL_LIMITS["paired_reporter"],
             "before_publication_roster_reverification": FINAL_LIMITS["cohort_reverification_pass"],
             "report_verification_and_publication": FINAL_LIMITS["report_verification_and_publication"]}
    return {"primary_evaluator_limits_seconds": sum(p["max_wall_per_invocation_seconds"] for p in projected.values()),
            "primary_end_to_end_planning_seconds": sum(p["end_to_end_planning_seconds"] for p in projected.values()) + sum(outer.values()),
            "primary_end_to_end_operational_bound_seconds": sum(p["primary_model_operational_bound_seconds"] for p in projected.values()) + sum(outer.values()),
            "cohort_outside_model_phase_limits_seconds": outer,
            "one_reviewed_continuation_additional_evaluator_limit_seconds": max(p["max_wall_per_invocation_seconds"] for p in projected.values()),
            "one_reviewed_continuation_additional_end_to_end_bound_seconds":
                max(p["continuation_model_operational_bound_seconds"] for p in projected.values()) + FINAL_LIMITS["authorization"]
                + FINAL_LIMITS["interruption_attestation"] + FINAL_LIMITS["cohort_reverification_pass"],
            "bound_scope": "Active wrapper work with phase deadlines and clean-stop allowance. Excludes operator wait between separate invocations."}


def final_intent(selection_sha, matched_sha, full_dev_sha, arm_shas, dataset_sha):
    origin, _ = selection_context(selection_sha, matched_sha)
    plan, proof, cohort = cohort_context()
    data = dataset_manifest(dataset_sha)
    candidates, descriptions = full_dev(full_dev_sha, origin, proof, cohort)
    for arm, digest in arm_shas.items():
        candidates[f"Arm-{arm}"], descriptions[f"Arm-{arm}"] = completed_control(arm, digest, origin, matched_sha, proof)
    order = finalists(origin["winner"])
    final = {name: candidates[name] | {"evaluation": str(FINAL / "results" / name)} for name in order}
    dev_manifest = c.read_json(x.R3 / "results/MixSFT/manifest.json")
    require(hf.object_hash(dev_manifest["protocol"]) == proof["protocol_sha256"], "Production baseline protocol changed")
    predicted = dev_manifest["protocol"] | c.decoder_fields("final", host.GRAPH) | {"data_sha256": data["sha256"]}
    c.validate_protocol(predicted, "final", data["sha256"])
    reporter.validate_vllm_analysis_sources(predicted)
    measured = {name: dev_cost(Path(candidates[name]["evaluation"])) for name in order}
    mix = measured["MixSFT"]
    mix["observed_dev_wrapper_attempt_wall_seconds"] = proof["total_attempt_wall_seconds"]
    mix["dev_committed_generation_seconds"] = proof["committed_generation_seconds"]
    mix["observed_dev_interruptions"] = 1
    mix["dev_overhead_seconds"] = max(mix["dev_overhead_seconds"], proof["total_attempt_wall_seconds"]
                                     - proof["committed_generation_seconds"] - mix["dev_grading_seconds"])
    projected = {name: estimate(measured[name], descriptions[name]["kind"]) for name in order}
    spec = dict(stage="final", engine_profile=host.GRAPH, data=data["path"], data_sha256=data["sha256"],
                runtime_sha256=proof["runtime_sha256"], protocol_sha256=hf.object_hash(predicted), candidates=final, **BOOTSTRAP)
    return dict(schema="stage3-final-intent-v1", stage="final", no_dataset_access=True, automatic_retry=False,
        selection_sha256=selection_sha, matched_plan_sha256=matched_sha, full_dev_sha256=full_dev_sha, arm_dev_sha256=arm_shas,
        dataset_metadata_sha256=dataset_sha, selection_winner=origin["winner"], order=list(order),
        r3_launch_plan_sha256=x.R3_SHA, production_proof_sha256=PROOF_SHA, source_files=plan["source_files"],
        source_pins=dependency_pins(), predicted_protocol=predicted, spec=spec, datasets=BENCH,
        descriptions={name: descriptions[name] for name in order}, model_projection=projected,
        wall_projection=cohort_projection(projected),
        projected_durable_bytes=sum(p["durable_estimate_bytes"] for p in projected.values()) + GIB,
        durable_floor_bytes=4 * GIB, questions_per_model=901, responses_per_model=1321, chunks_per_model=42)


def check_intent(digest, rebuild=True):
    intent = pinned(FINAL / "freeze-intent.json", digest, 16 * MIB)
    require(intent["schema"] == "stage3-final-intent-v1" and intent["no_dataset_access"] is True
            and intent["source_pins"] == dependency_pins() and tuple(intent["order"]) == finalists(intent["selection_winner"]),
            "Final intent or prospective roster changed")
    if rebuild:
        rebuilt = final_intent(intent["selection_sha256"], intent["matched_plan_sha256"], intent["full_dev_sha256"],
                               intent["arm_dev_sha256"], intent["dataset_metadata_sha256"])
        require(intent == rebuilt, "Development, trained archive or final projection changed after review")
    return intent


def run_preview(intent_sha):
    """Future explicitly approved metadata-only preview. It never receives a data path."""
    intent = check_intent(intent_sha)
    argv = [str(host.HF), "-u", str(ROOT / "scripts/evaluate_vllm_stage3.py"), "--protocol-preview", "--stage", "final",
            "--engine-profile", host.GRAPH, "--tokenizer", str(host.BASE), "--upstream-root", str(host.UPSTREAM),
            "--data-sha256", intent["spec"]["data_sha256"], "--compiler-sha256", host.COMPILER_SHA]
    log = FINAL / "protocol-preview.log"
    host.run_tool(argv, log, cpu=True)
    documents = []
    for line in log.read_text().splitlines():
        try:
            candidate = parse_json(line)
        except ValueError:
            continue
        if isinstance(candidate, dict) and set(candidate) == {"protocol", "protocol_sha256"}:
            documents.append(candidate)
    require(len(documents) == 1, "Expected one exact structured preview record")
    preview = documents[0]
    require(preview == {"protocol": intent["predicted_protocol"], "protocol_sha256": intent["spec"]["protocol_sha256"]},
            "Metadata-only protocol preview differs from prospective production freeze")
    path = FINAL / "protocol-preview.json"
    sha = x.write_pin(path, {"intent_sha256": intent_sha, "opened_final_input": False,
                             "preview_source_log_sha256": fixed(log), **preview})
    print(f"{sha}  {path}")


def freeze(intent_sha, preview_sha):
    intent = check_intent(intent_sha)
    preview = pinned(FINAL / "protocol-preview.json", preview_sha)
    require(preview["intent_sha256"] == intent_sha and preview["opened_final_input"] is False
            and preview["protocol"] == intent["predicted_protocol"] and preview["protocol_sha256"] == intent["spec"]["protocol_sha256"],
            "Unexpected prospective final protocol preview")
    fixed(FINAL / "protocol-preview.log", preview["preview_source_log_sha256"])
    reporter.validate_vllm_final_roster(intent["spec"], FINAL)
    host.disk(FINAL, intent["projected_durable_bytes"])
    path = FINAL / "frozen-spec.json"
    sha = x.write_pin(path, intent["spec"])
    receipt = FINAL / "freeze-receipt.json"
    receipt_sha = x.write_pin(receipt, {"schema": "stage3-final-freeze-v1", "intent_sha256": intent_sha,
        "preview_sha256": preview_sha, "frozen_spec_sha256": sha, "opened_final_input": False, "launch_authorized": False,
        "order": intent["order"], "protocol_sha256": preview["protocol_sha256"], "runtime_sha256": intent["spec"]["runtime_sha256"],
        "source_pins": intent["source_pins"], "projected_durable_bytes": intent["projected_durable_bytes"],
        "wall_projection": intent["wall_projection"]})
    print(f"{sha}  {path}\n{receipt_sha}  {receipt}")


def authorized(intent_sha, freeze_sha, spec_sha):
    require(bool(os.getenv("TMUX")), "Use the approved persistent host tmux session")
    intent = check_intent(intent_sha)
    freeze_receipt = pinned(FINAL / "freeze-receipt.json", freeze_sha)
    spec = pinned(FINAL / "frozen-spec.json", spec_sha, 16 * MIB)
    require(freeze_receipt["schema"] == "stage3-final-freeze-v1" and freeze_receipt["intent_sha256"] == intent_sha
            and freeze_receipt["frozen_spec_sha256"] == spec_sha and freeze_receipt["opened_final_input"] is False
            and freeze_receipt["launch_authorized"] is False and freeze_receipt["order"] == intent["order"]
            and freeze_receipt["source_pins"] == intent["source_pins"] and freeze_receipt["wall_projection"] == intent["wall_projection"]
            and spec == intent["spec"]
            and spec["runtime_sha256"] == freeze_receipt["runtime_sha256"]
            and spec["protocol_sha256"] == freeze_receipt["protocol_sha256"], "Final release does not bind exact whole cohort and spec")
    preview = pinned(FINAL / "protocol-preview.json", freeze_receipt["preview_sha256"])
    require(preview["intent_sha256"] == intent_sha and preview["opened_final_input"] is False
            and preview["protocol"] == intent["predicted_protocol"], "Prospective final preview changed")
    fixed(FINAL / "protocol-preview.log", preview["preview_source_log_sha256"])
    reporter.validate_vllm_final_roster(spec, FINAL)
    # The first data access, well after every externally reviewed pin above,
    # occurs only in the evaluator subprocess after checkpoint verification.
    return intent


def final_plan_geometry(plan):
    widths = [32] * 41 + [9]
    require([len(chunk) for chunk in plan] == widths, "Final request geometry is not 42 exact chunks")
    questions = {domain: defaultdict(list) for domain in FINAL_DOMAINS}
    inventory = {}
    for index, chunk in enumerate(plan):
        domain = "math" if index < 15 else "if"
        for request in chunk:
            identity = request["request_id"]
            require(request["domain"] == domain and identity not in inventory, "Final request duplicates or domain violates frozen order")
            questions[domain][request["row_sha256"]].append(request["sample_index"])
            inventory[identity] = (index, domain, request["row_sha256"], request["sample_index"])
    require(len(inventory) == 1321 and len(questions["math"]) == 60 and len(questions["if"]) == 841
            and all(sorted(samples) == list(range(8)) for samples in questions["math"].values())
            and all(samples == [0] for samples in questions["if"].values())
            and not questions["math"].keys() & questions["if"].keys(), "Final plan is not 901 questions and 1,321 exact requests")
    return inventory


def final_response_coverage(stream, inventory):
    seen = set()
    for line in stream:
        row = parse_json(line)
        key = row["request_id"]
        require(key in inventory and key not in seen
                and inventory[key] == (row["chunk_index"], row["domain"], row["row_sha256"], row["sample_index"])
                and row["request_status"] == "resolved" and row["attempt"] == 1
                and row["verification"]["status"] in {"pass", "fail"}, "Missing, duplicated or ungraded final request")
        seen.add(key)
    require(seen == set(inventory), "Incomplete exact final grade coverage")
    return len(seen)


def final_completed(output, name, intent, spec_sha):
    spec = intent["spec"]
    manifest = evaluator_manifest(output, name, "final", spec_sha, spec, spec["protocol_sha256"])
    c.validate_protocol(manifest["protocol"], "final", spec["data_sha256"])
    require(manifest["protocol"] == intent["predicted_protocol"], "Sealed runtime manifest changed the decoder or data identity")
    runtime = c.validate_runtime(c.read_json(output / "runtime.json"), manifest["protocol"])
    require(hf.object_hash(runtime) == spec["runtime_sha256"], "Actual final runtime differs from production dev")
    plan = c.validate_plan(c.read_json(output / "request-plan.json"), manifest)
    inventory = final_plan_geometry(plan)
    summary, state = (c.read_json(output / filename) for filename in ("summary.json", "state.json"))
    manifest_sha = hf.object_hash(manifest)
    response_sha = fixed(output / "responses.jsonl")
    require(summary["status"] == state["phase"] == "complete" and summary["manifest_sha256"] == state["manifest_sha256"] == manifest_sha
            and summary["responses_sha256"] == response_sha and summary["runtime_sha256"] == spec["runtime_sha256"]
            and summary["request_plan_sha256"] == manifest["request_plan_sha256"]
            and summary["expected_responses"] == summary["resolved_responses"] == 1321
            and set(summary["datasets"]) == set(BENCH), "Final result incomplete or uses different benchmarks")
    for key, count in BENCH.items():
        row = summary["datasets"][key]
        responses = count * (8 if key.startswith("math/") else 1)
        require(row["expected_responses"] == row["resolved_responses"] == row["scored_responses"] == responses
                and row["missing_responses"] == row["unscored_responses"] == 0, "Off-roster final benchmark response count")
    artifacts = {output / name for name in ("manifest.json", "request-plan.json", "runtime.json", "summary.json", "state.json", "responses.jsonl")}
    chunks = 0
    for index, chunk in c.committed(output, manifest, runtime, plan, complete=True):
        chunks += 1
        artifacts.update((raw.chunk_path(output, index), output / chunk["evidence"]["name"]))
    require(chunks == 42, "Final raw commits lack complete Graph R2 replay/zero-preemption evidence")
    with (output / "responses.jsonl").open(encoding="utf-8") as stream:
        final_response_coverage(stream, inventory)
    return {"manifest_sha256": manifest_sha, "runtime_sha256": spec["runtime_sha256"], "responses_sha256": response_sha,
            "request_plan_sha256": manifest["request_plan_sha256"], "questions": 901, "requests": 1321, "chunks": 42,
            "committed_generation_seconds": summary["total_committed_generation_seconds"],
            "grading_seconds": summary["grading_seconds"], "artifacts": {p.name: fixed(p) for p in sorted(artifacts)}}


def verify_pause(output, name, intent, spec_sha):
    spec = intent["spec"]
    state = c.read_json(output / "state.json")
    require(state["phase"] == "interrupted" and re.fullmatch(r"interrupt-[0-9]+\.json", state["receipt"]),
            "Evaluator did not record a bounded clean interruption")
    interrupt = pinned(output / state["receipt"], state["receipt_sha256"])
    manifest = evaluator_manifest(output, name, "final", spec_sha, spec, spec["protocol_sha256"])
    manifest_sha = hf.object_hash(manifest)
    require(interrupt["type"] in {"TimeoutExpired", "KeyboardInterrupt"}
            and state["manifest_sha256"] == interrupt["manifest_sha256"] == manifest_sha,
            "Unrecognized interrupt reason or changed final manifest")
    plan = c.validate_plan(c.read_json(output / "request-plan.json"), manifest)
    final_plan_geometry(plan)
    runtime_path = output / "runtime.json"
    if present(runtime_path):
        runtime = c.validate_runtime(c.read_json(runtime_path), manifest["protocol"])
        require(hf.object_hash(runtime) == spec["runtime_sha256"], "Paused final runtime differs")
        chunks = {raw.chunk_path(output, index).name: fixed(raw.chunk_path(output, index))
                  for index, _ in c.committed(output, manifest, runtime, plan)}
    else:
        require(not list(output.glob("raw-chunk-*.json")), "Raw chunks without runtime identity")
        chunks = {}
    return {"phase_receipt": state["receipt"], "phase_receipt_sha256": state["receipt_sha256"],
            "manifest_sha256": manifest_sha, "request_plan_sha256": manifest["request_plan_sha256"], "raw_chunks": chunks,
            "committed_requests": sum(len(plan[index]) for index in range(len(chunks)))}


def directory_identity(path):
    info = path.stat(follow_symlinks=False)
    return [info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_mtime_ns, info.st_ctime_ns]


def snapshot_pause_files(evidence, target, scratch, log, attempt):
    log_sha = fixed(log)
    require(attempt.get("log_sha256") in {None, log_sha}, "Evaluator attempt log changed before pausing")
    answer = {"attempt_log": str(log), "attempt_log_sha256": log_sha, "scratch": None}
    if scratch is not None:
        parent, model, validation = scratch
        require(validation == evidence / "validation.json", "Unexpected paused validation path")
        validation_sha = fixed(validation, target["validation_sha256"])
        custody_path = evidence / "scratch-custody.json"
        custody_sha = fixed(custody_path)
        custody = pinned(custody_path, custody_sha)
        require(custody["status"] == "validated_read_only" and custody["scratch"] == str(parent)
                and custody["model"] == str(model) and custody["validation_sha256"] == validation_sha,
                "Paused scratch custody no longer names the validated restore")
        answer["scratch"] = {"custody_sha256": custody_sha, "validation_sha256": validation_sha,
                             "scratch_path": str(parent), "checkpoint_path": str(model),
                             "scratch_identity": directory_identity(parent), "checkpoint_identity": directory_identity(model)}
    return answer


def manifest_model_paths(desc, model, manifest):
    seen = manifest["artifacts"]
    want_model = host.BASE if desc["kind"] == "lora" else model
    require(seen["model"]["path"] == str(want_model.resolve(strict=True))
            and (seen["adapter"]["path"] == str(model.resolve(strict=True)) if desc["kind"] == "lora" else seen["adapter"] is None),
            "Paused restored model or adapter is not the exact manifest artifact path")
    c.verify_load_snapshot(seen, manifest["artifact_load_snapshot"])


def check_restored_custody(evidence, desc, target, manifest, pause_files):
    scratch = pause_files["scratch"]
    require(isinstance(scratch, dict), "Paused trained finalist has no pinned scratch custody")
    custody = pinned(evidence / "scratch-custody.json", scratch["custody_sha256"])
    validation = evidence / "validation.json"
    require(scratch["validation_sha256"] == target["validation_sha256"] == custody["validation_sha256"],
            "Paused validation receipt is not the one in the frozen roster")
    fixed(validation, scratch["validation_sha256"])
    parent, model = (Path(custody[key]) for key in ("scratch", "model"))
    restore_run = parent / desc["run"]
    packet = pinned(Path(desc["pack"]), desc["pack_sha256"])
    require(custody["status"] == "validated_read_only" and parent.parent == RESTORE_ROOT
            and parent.name.startswith(f"ee599-stage3-{desc['run']}-") and parent.is_dir() and not parent.is_symlink()
            and model == restore_run / packet["checkpoint_relative_path"] and model.is_dir() and not model.is_symlink()
            and str(parent) == scratch["scratch_path"] and str(model) == scratch["checkpoint_path"]
            and directory_identity(parent) == scratch["scratch_identity"] and directory_identity(model) == scratch["checkpoint_identity"]
            and custody["archive"] == desc["archive"] and custody["archive_sha256"] == desc["archive_sha256"],
            "Mutable, missing or off-plan restored scratch: no final continuation")
    require(all(not p.is_symlink() and p.stat().st_uid == os.getuid() and p.stat().st_mode & 0o222 == 0
                for p in (parent, *parent.rglob("*"))), "Restored checkpoint stopped being private read-only")
    manifest_model_paths(desc, model, manifest)
    require({p.name for p in model.iterdir()} == set(packet["reconstructed_files"]), "Scratch checkpoint inventory changed")
    for name, identity in packet["reconstructed_files"].items():
        require((model / name).stat().st_size == identity["bytes"], "Scratch archive inventory no longer matches")
        fixed(model / name, identity["sha256"])
    return parent, model, validation


def verify_continuation_files(evidence, desc, target, manifest, pause):
    files = pause["paused_files"]
    log = evidence / "attempt-1.log"
    require(files["attempt_log"] == str(log) and pause["attempt"]["log_sha256"] == files["attempt_log_sha256"],
            "Paused evaluator attempt log is not canonical")
    fixed(log, files["attempt_log_sha256"])
    if desc["kind"] == "baseline":
        require(files["scratch"] is None, "Unexpected scratch custody on a baseline pause")
        model = Path(desc["model"])
        manifest_model_paths(desc, model, manifest)
        return model, None
    scratch = check_restored_custody(evidence, desc, target, manifest, files)
    return scratch[1], scratch


def verify_model_files(model, expected):
    artifact = hf.artifact_identity(model)
    require(artifact["files"] == expected["model_files"], "Baseline model/tokenizer bytes differ from whole final freeze")
    c.validate_checkpoint_layout(artifact, "full")


def final_args(intent, spec_sha, name, model, desc):
    spec = intent["spec"]
    # Only called after `authorized` on the final execution path.
    return [str(host.HF), "-u", str(ROOT / "scripts/evaluate_vllm_stage3.py"), "--stage", "final",
            "--engine-profile", host.GRAPH, "--data", spec["data"], "--data-sha256", spec["data_sha256"],
            "--compiler-sha256", host.COMPILER_SHA, "--tokenizer", str(host.BASE), "--upstream-root", str(host.UPSTREAM),
            "--vllm-python", str(host.VENV / "bin/python"), "--model", str(host.BASE if desc["kind"] == "lora" else model),
            "--candidate", name, "--output", spec["candidates"][name]["evaluation"], "--frozen-final-spec", str(FINAL / "frozen-spec.json"),
            "--frozen-final-spec-sha256", spec_sha, "--max-wall-seconds", str(intent["model_projection"][name]["max_wall_per_invocation_seconds"])] \
           + adapter_args(desc, model)


def verify_completed_final(evidence, intent, name, spec_sha, completion_sha):
    receipt = pinned(evidence / "complete.json", completion_sha)
    require(receipt["status"] == "complete_verified_final_candidate" and receipt["candidate"] == name
            and receipt["frozen_spec_sha256"] == spec_sha and receipt["attempts"][-1]["returncode"] == 0,
            "Invalid final candidate completion receipt")
    result = final_completed(Path(intent["spec"]["candidates"][name]["evaluation"]), name, intent, spec_sha)
    require(result == receipt["evaluation"], "Final completion evidence was modified")
    fixed(evidence / "evaluation.tar.gz", receipt["archive_sha256"])
    desc = intent["descriptions"][name]
    target = intent["spec"]["candidates"][name]
    if desc["kind"] != "baseline":
        require(desc["pack_sha256"] == target["archive_receipt_sha256"] and desc["pack"] == target["archive_receipt"],
                "Archived final model no longer matches the frozen whole roster")
        fixed(Path(target["validation"]), target["validation_sha256"])
        for path, sha in desc["pins"].items():
            fixed(Path(path), sha)
        fixed(Path(desc["archive"]), desc["archive_sha256"], x.BOUND[desc["kind"]])
        cleanup = pinned(evidence / "scratch-cleanup.json", receipt["cleanup_sha256"])
        require(cleanup["status"] == "removed_only_verified_private_tmpfs" and cleanup["retained_archive"] == desc["archive"]
                and cleanup["archive_sha256"] == desc["archive_sha256"] and not present(Path(cleanup["scratch"])),
                "Final cleanup receipt differs")
    else:
        require(receipt["cleanup_sha256"] is None, "Unexpected baseline restore custody")
        verify_model_files(Path(desc["model"]), target)
    return receipt


def reverify_final_cohort(intent, spec_sha, results):
    require(tuple(results) == tuple(intent["order"]), "No report or publication before every frozen finalist is complete")
    require(intent["source_pins"] == dependency_pins(), "Final cohort source changed during final evaluation")
    x.r3_plan()
    checked, prior_plan = {}, None
    for name in intent["order"]:
        recorded = results[name]
        require(recorded["status"] == "complete", "Incomplete finalist cannot enter report")
        item = verify_completed_final(FINAL / "custody" / name, intent, name, spec_sha, recorded["complete_sha256"])
        artifact = item["evaluation"]["request_plan_sha256"]
        require(recorded["request_plan_sha256"] == artifact and (prior_plan is None or prior_plan == artifact),
                "Final cohort request plan changed since launch")
        prior_plan = artifact
        checked[name] = item
    return checked


def run_final_candidate(intent, spec_sha, name, prior_plan, continuation=None):
    spec = intent["spec"]
    target = spec["candidates"][name]
    desc = intent["descriptions"][name]
    evidence = FINAL / "custody" / name
    output = Path(target["evaluation"])
    wall = intent["model_projection"][name]["max_wall_per_invocation_seconds"]
    tr_start = time.monotonic()
    phases = {}
    attempts = [] if continuation is None else [continuation["attempt"]]
    scratch = None
    with host.lease() as gpu_fd:
        if continuation is not None:
            with final_phase("continuation_custody", phases):
                require(verify_pause(output, name, intent, spec_sha) == continuation["interruption"],
                        "Committed pieces changed since the reviewed pause")
                output_manifest = c.read_json(output / "manifest.json")
                model, scratch = verify_continuation_files(evidence, desc, target, output_manifest, continuation)
        else:
            require(not present(output), "Preexisting final output; unaccounted attempts cannot restart")
            fresh_root(evidence)
            x.write_pin(evidence / "launch.json", {"candidate": name, "frozen_spec_sha256": spec_sha, "max_wall_seconds": wall})
            with final_phase("restore_or_model_verification", phases):
                if desc["kind"] == "baseline":
                    model = Path(desc["model"])
                    verify_model_files(model, target)
                else:
                    scratch = restore(evidence, desc)
                    _, model, validation = scratch
                    fixed(validation, target["validation_sha256"])
        args = final_args(intent, spec_sha, name, model, desc)
        if continuation is None:
            with final_phase("prepare_only", phases):
                host.run_tool(args + ["--prepare-only"], evidence / "prepare.log", cpu=True, timeout=FINAL_LIMITS["prepare_only"])
        with final_phase("manifest_and_source_check", phases):
            manifest = evaluator_manifest(output, name, "final", spec_sha, spec, spec["protocol_sha256"])
            final_plan_geometry(c.validate_plan(c.read_json(output / "request-plan.json"), manifest))
            require(prior_plan is None or manifest["request_plan_sha256"] == prior_plan, "Final cohort request plans differ before GPU generation")
            x.r3_plan()
        attempt_log = evidence / f"attempt-{len(attempts)+1}.log"
        invoke_start = time.monotonic()

        def record_pause(attempt):
            with final_phase("interruption_attestation", phases):
                stopped = verify_pause(output, name, intent, spec_sha)
                paused_files = snapshot_pause_files(evidence, target, scratch, attempt_log, attempt)
            attempt = attempt | {"log_sha256": paused_files["attempt_log_sha256"]}
            return pause_candidate(evidence, name, spec_sha, attempt, stopped, paused_files, phases,
                                   time.monotonic() - tr_start, continuation)

        try:
            attempt = host.invoke(args + ["--resume"], attempt_log, output, wall, gpu_fd=gpu_fd)
        except BaseException as error:
            attempt = {"returncode": None, "wall_seconds": time.monotonic() - invoke_start,
                       "wrapper_stop_type": type(error).__name__, "log_sha256": fixed(attempt_log) if present(attempt_log) and attempt_log.stat().st_size else None}
            try:
                return record_pause(attempt)
            except (OSError, ValueError, KeyError, TypeError):
                raw.atomic(evidence / "failed-attempt.json", attempt)
                raise error
        if attempt["returncode"] == 2:
            return record_pause(attempt)
        attempts.append(attempt)
        if attempt["returncode"] != 0:
            raw.atomic(evidence / "failed-attempt.json", attempt)
            raise ValueError("Final model failed without an evaluator-recognized bounded interruption")
        with final_phase("completion_verification", phases):
            completed = final_completed(output, name, intent, spec_sha)
            if continuation is not None:
                require(all(completed["artifacts"].get(path) == digest for path, digest in continuation["interruption"]["raw_chunks"].items()),
                        "Continuation re-generated a committed final chunk")
        with final_phase("backup_and_cleanup", phases):
            backup, cleanup = backup_and_remove(evidence, output, scratch, desc)
        path = evidence / "complete.json"
        active_wall = time.monotonic() - tr_start
        prior_wall = 0.0 if continuation is None else continuation["wrapper_wall_including_prior_pause_seconds"]
        digest = x.write_pin(path, dict(status="complete_verified_final_candidate", candidate=name, frozen_spec_sha256=spec_sha,
            attempts=attempts, attempt_wall_seconds=sum(item["wall_seconds"] for item in attempts),
            current_wrapper_wall_seconds=active_wall, wrapper_wall_including_prior_pause_seconds=active_wall + prior_wall,
            outside_evaluator_phase_wall_seconds=phases,
            prior_pause_outside_evaluator_phase_wall_seconds=None if continuation is None else continuation["outside_evaluator_phase_wall_seconds"],
            boundary_interruptions=len(attempts)-1,
            evaluation=completed, archive_sha256=backup, cleanup_sha256=cleanup))
        return {"status": "complete", "complete_sha256": digest, "request_plan_sha256": completed["request_plan_sha256"]}


def pause_candidate(evidence, name, spec_sha, attempt, interruption, paused_files, phases, wrapper_wall, continuation):
    path = evidence / f"pause-{1 if continuation is None else 2}.json"
    prior_wall = 0.0 if continuation is None else continuation["wrapper_wall_including_prior_pause_seconds"]
    sha = x.write_pin(path, {"status": "interrupted_manual_review_no_auto_retry", "candidate": name,
        "frozen_spec_sha256": spec_sha, "attempt": attempt, "interruption": interruption, "paused_files": paused_files,
        "outside_evaluator_phase_wall_seconds": phases, "wrapper_wall_including_prior_pause_seconds": wrapper_wall + prior_wall,
        "continuation_already_consumed": continuation is not None})
    return {"status": "interrupted", "candidate": name, "pause_sha256": sha, "pause_receipt": str(path)}


@contextmanager
def cohort_lock():
    fd = os.open(FINAL / ".operation.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def publish_final_report(pending, intent, spec_sha, certified):
    digest = fixed(pending)
    report = pinned(pending, digest, 32 * MIB)
    require(report["stage"] == "final" and report["spec_sha256"] == spec_sha
            and report["comparison_protocol_sha256"] == intent["spec"]["protocol_sha256"]
            and report["runtime_sha256"] == intent["spec"]["runtime_sha256"] and set(report["results"]) == set(intent["order"])
            and report["dev_rank_by_domain_mean"] is None and set(report["strata"]) == set(BENCH),
            "Final reporter did not analyze the whole frozen comparison")
    for name, item in certified.items():
        require(all(report["results"][name][key] == item["evaluation"][key] for key in
                    ("manifest_sha256", "responses_sha256", "request_plan_sha256")),
                "Final reporter read a manifest or responses not pinned in whole-roster evidence")
    for arm in ARMS:
        require(any(row["candidate"] == intent["selection_winner"] and row["reference"] == f"Arm-{arm}"
                    and {"math", "if", "domain_mean"} <= set(row["difference"]) for row in report["paired"]),
                "Missing prespecified selected-C minus matched-control intervals")
    dest = FINAL / "paired-final-report.json"
    pending.chmod(0o400)
    fixed(pending, digest)
    os.link(pending, dest, follow_symlinks=False)
    fixed(dest, digest)
    pending.unlink()
    fd = os.open(FINAL, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return dest


def run_final(intent_sha, freeze_sha, spec_sha, pause_sha=None):
    invocation_start = time.monotonic()
    cohort_phases, history = {}, []
    with final_phase("authorization", cohort_phases):
        intent = authorized(intent_sha, freeze_sha, spec_sha)
    operation = {"intent_sha256": intent_sha, "freeze_sha256": freeze_sha, "frozen_spec_sha256": spec_sha, "order": intent["order"]}

    def active_history():
        return history + [{"execution": "resume" if pause_sha else "initial", "active_wall_seconds": time.monotonic() - invocation_start,
                          "outside_model_phase_wall_seconds": dict(cohort_phases)}]

    with cohort_lock():
        marker, progress = (FINAL / name for name in ("run-started.json", "progress.json"))
        results = {}
        prior_plan, continuation, starting_at = None, None, 0
        if pause_sha is None:
            require(not present(progress) and not present(FINAL / "custody") and not present(FINAL / "results"),
                    "Existing final custody or outputs; no unreviewed restart")
            host.disk(FINAL, intent["projected_durable_bytes"])
            x.write_pin(marker, operation)
        else:
            require(c.read_json(marker) == operation, "Continuation does not bind the initial whole-roster final authorization")
            state = c.read_json(progress)
            require(state["status"] == "interrupted" and state["operation"] == operation and state["pause_sha256"] == pause_sha,
                    "Continuation requires the exact reported interruption SHA")
            name = state["candidate"]
            starting_at = intent["order"].index(name)
            evidence = FINAL / "custody" / name
            continuation = pinned(evidence / "pause-1.json", pause_sha)
            require(continuation["frozen_spec_sha256"] == spec_sha and continuation["candidate"] == name
                    and continuation["continuation_already_consumed"] is False, "Continuation is limited to one separately reviewed boundary")
            require(set(state["results"]) == set(intent["order"][:starting_at]), "Prior completed final roster differs")
            history = state["wrapper_invocations"]
            require(len(history) == 1 and history[0]["execution"] == "initial", "Missing bounded initial execution wall record")
            prior_times = {}
            with final_phase("cohort_reverification_pass", prior_times):
                for earlier in intent["order"][:starting_at]:
                    prior = FINAL / "custody" / earlier
                    previous = state["results"][earlier]
                    verified = verify_completed_final(prior, intent, earlier, spec_sha, previous["complete_sha256"])
                    artifact = verified["evaluation"]["request_plan_sha256"]
                    require(previous["request_plan_sha256"] == artifact and (prior_plan is None or artifact == prior_plan),
                            "Prior completed final plan changed")
                    prior_plan = artifact
                    results[earlier] = previous
            cohort_phases["resume_prior_roster_reverification"] = prior_times["cohort_reverification_pass"]
            x.write_pin(FINAL / "continuation-started.json", operation | {"candidate": name, "pause_sha256": pause_sha})
        try:
            for i, name in enumerate(intent["order"][starting_at:], starting_at):
                remaining = sum(intent["model_projection"][n]["durable_estimate_bytes"] for n in intent["order"][i:]) + GIB
                if continuation is not None:
                    current_output = Path(intent["spec"]["candidates"][name]["evaluation"])
                    retained = sum(path.stat().st_size for path in current_output.iterdir() if path.is_file())
                    remaining -= min(retained, intent["model_projection"][name]["durable_estimate_bytes"] // 2)
                host.disk(FINAL, remaining)
                receipt = run_final_candidate(intent, spec_sha, name, prior_plan, continuation)
                continuation = None
                if receipt["status"] == "interrupted":
                    raw.atomic(progress, {"operation": operation, "results": results, "wrapper_invocations": active_history(), **receipt})
                    print(f"{receipt['pause_sha256']}  {receipt['pause_receipt']}")
                    return 2
                prior_plan = receipt["request_plan_sha256"]
                results[name] = receipt
                raw.atomic(progress, {"status": "running", "operation": operation, "results": results, "wrapper_invocations": active_history()})
            before = {}
            with final_phase("cohort_reverification_pass", before):
                fixed(FINAL / "frozen-spec.json", spec_sha)
                certified = reverify_final_cohort(intent, spec_sha, results)
            cohort_phases["before_report_roster_reverification"] = before["cohort_reverification_pass"]
            pending_report = FINAL / ".paired-final-report.pending.json"
            with final_phase("paired_reporter", cohort_phases):
                host.run_tool([str(host.HF), str(ROOT / "scripts/report_results.py"), "--spec", str(FINAL / "frozen-spec.json"),
                      "--frozen-final-spec-sha256", spec_sha, "--output", str(pending_report)], FINAL / "paired-final-report.log",
                      cpu=True, timeout=FINAL_LIMITS["paired_reporter"])
            after = {}
            with final_phase("cohort_reverification_pass", after):
                fixed(FINAL / "frozen-spec.json", spec_sha)
                require(reverify_final_cohort(intent, spec_sha, results) == certified,
                        "Completed finalist evidence changed while the final report was being produced")
            cohort_phases["before_publication_roster_reverification"] = after["cohort_reverification_pass"]
            with final_phase("report_verification_and_publication", cohort_phases):
                report_path = publish_final_report(pending_report, intent, spec_sha, certified)
            target = FINAL / "complete.json"
            invocations = active_history()
            completed = {"status": "complete_verified_frozen_final_report", "operation": operation,
                "results": results, "report_sha256": fixed(report_path), "questions_per_model": 901, "responses_per_model": 1321,
                "wrapper_invocations": invocations, "active_wrapper_wall_seconds": sum(item["active_wall_seconds"] for item in invocations)}
            digest = x.write_pin(target, completed)
            raw.atomic(progress, completed | {"completion_sha256": digest})
            print(f"{digest}  {target}")
        except BaseException as error:
            raw.atomic(progress, {"status": "failed_manual_review_no_retry", "operation": operation, "results": results,
                                  "wrapper_invocations": active_history(), "error": f"{type(error).__name__}: {error}"})
            raise
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    arm_plan = sub.add_parser("prepare-ab-dev", help="Pin one independently backed-up exact matched control")
    arm_run = sub.add_parser("run-ab-dev", help="Run one separately reviewed matched development control in host tmux")
    plan = sub.add_parser("plan-final", help="No final input access. Assemble metadata-only whole-roster proposal and projection.")
    preview = sub.add_parser("preview-final", help="Separately reviewed CPU protocol-only preview, never opens any scored input")
    freeze_parser = sub.add_parser("freeze-final", help="Freeze exact whole roster, after separate review and protocol preview")
    final = sub.add_parser("run-final", help="Only after independent whole-roster authorization, execute all frozen finalists")
    continuation = sub.add_parser("continue-final", help="Explicitly continue one evaluator-recognized clean interruption")
    sub.add_parser("check-core", help="CPU-only R3 production and source integrity check, no final input access")
    for p in (arm_plan, arm_run):
        p.add_argument("--arm", choices=ARMS, required=True)
    for p in (arm_plan, plan):
        p.add_argument("--selection-sha256", required=True)
        p.add_argument("--matched-plan-sha256", required=True)
    arm_plan.add_argument("--arm-end-sha256", required=True)
    arm_run.add_argument("--reviewed-release-sha256", required=True)
    for flag in ("full-dev", "arm-a-dev", "arm-b-dev", "dataset-metadata"):
        plan.add_argument(f"--{flag}-sha256", required=True)
    for p in (preview, freeze_parser, final, continuation):
        p.add_argument("--reviewed-intent-sha256", required=True)
    freeze_parser.add_argument("--reviewed-preview-sha256", required=True)
    for p in (final, continuation):
        p.add_argument("--reviewed-freeze-sha256", required=True)
        p.add_argument("--externally-reviewed-spec-sha256", required=True)
    continuation.add_argument("--reviewed-interruption-sha256", required=True)
    args = parser.parse_args()

    def stop(*_):
        raise KeyboardInterrupt("Operator stopped; no automatic retry")

    if args.mode in {"run-ab-dev", "run-final", "continue-final"}:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, stop)
    if args.mode == "check-core":
        cohort_context()
        dependency_pins()
        print("CPU-only matched/final wrapper dependency and production R3 checks passed")
    elif args.mode == "prepare-ab-dev":
        release = arm_release(args.arm, args.selection_sha256, args.matched_plan_sha256, args.arm_end_sha256)
        host.disk(OUT.parent, GIB)
        evidence = CONTROL / f"Arm-{args.arm}"
        fresh_root(evidence)
        path = evidence / "release.json"
        print(f"{x.write_pin(path, release)}  {path}")
    elif args.mode == "run-ab-dev":
        run_ab(args.arm, args.reviewed_release_sha256)
    elif args.mode == "plan-final":
        intent = final_intent(args.selection_sha256, args.matched_plan_sha256, args.full_dev_sha256,
                              {"A": args.arm_a_dev_sha256, "B": args.arm_b_dev_sha256}, args.dataset_metadata_sha256)
        fresh_root(FINAL)
        path = FINAL / "freeze-intent.json"
        print(f"{x.write_pin(path, intent)}  {path}")
    elif args.mode == "preview-final":
        run_preview(args.reviewed_intent_sha256)
    elif args.mode == "freeze-final":
        freeze(args.reviewed_intent_sha256, args.reviewed_preview_sha256)
    else:
        return run_final(args.reviewed_intent_sha256, args.reviewed_freeze_sha256, args.externally_reviewed_spec_sha256,
                         getattr(args, "reviewed_interruption_sha256", None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
