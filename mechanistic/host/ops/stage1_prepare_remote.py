"""Prepare initial Stage 1 prerequisites after GPU bootstrap, without running probes."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path("/content/mopd-mechanistic")
OVERLAY = Path("/content/stage2-a10040-configs.tar.gz")
OVERLAY_SHA = "84597eb81da6638f9bf66a98d89eeecb064b5f0d4ca812a6204cf9e27daf4c01"
PILOT_SHA = "385e1324c88f4d3a1dd4e622903fa0ca6139d81e0370d6615169f15c99854d27"
OVERLAY_PREFIX = "configs/stage2-a10040-cpu/"
GIB = 2**30


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def guarded(path, root=ROOT):
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError(f"Unexpected symlink or path outside runtime: {path}")
    return path


def publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def publish_json(path, value):
    publish(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def install_overlay(root, overlay):
    digest = sha256(overlay)
    if digest != OVERLAY_SHA:
        raise ValueError(f"CPU fallback overlay checksum mismatch: {digest}")
    members = {}
    with tarfile.open(overlay, "r:gz") as archive:
        for member in archive:
            key = member.name.removeprefix(OVERLAY_PREFIX)
            if (not member.name.startswith(OVERLAY_PREFIX) or not member.isfile()
                    or not re.fullmatch(r"[a-zA-Z0-9-]+\.json", key) or key in members
                    or member.size > 100_000):
                raise ValueError(f"Unexpected CPU fallback overlay member: {member.name}")
            members[key] = archive.extractfile(member).read()
    manifests = {"roster.json": 10, "pilot-roster.json": 1}
    configs = {}
    for name, expected in manifests.items():
        rows = json.loads(members[name])["runs"]
        if len(rows) != expected:
            raise ValueError(f"Unexpected size of {name}: {len(rows)}")
        for record in rows:
            config = record["config"]
            if config in configs or config != record["run_id"] + ".json":
                raise ValueError(f"Duplicate or mismatched roster config: {config}")
            if hashlib.sha256(members[config]).hexdigest() != record["sha256"]:
                raise ValueError(f"Roster checksum mismatch: {config}")
            configs[config] = record["sha256"]
    if set(members) != set(manifests) | set(configs):
        raise ValueError("Unexpected files outside CPU fallback rosters")
    destination = guarded(root / OVERLAY_PREFIX, root)
    destination.mkdir(exist_ok=True)
    for key, data in members.items():
        path = guarded(destination / key, root)
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite a different CPU fallback config: {path}")
    for key, data in members.items():
        path = guarded(destination / key, root)
        if not path.exists():
            publish(path, data)
    return {"sha256": digest, "files": {key: hashlib.sha256(data).hexdigest() for key, data in members.items()}}


def read_or_none(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def cgroup_snapshot():
    membership = Path("/proc/self/cgroup").read_text().splitlines()
    own = next((line.split(":", 2)[2] for line in membership if line.startswith("0::")), None)
    mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    locations = {}
    if own is not None:
        for line in mounts:
            fields, _, kind = line.partition(" - ")
            fields = fields.split()
            if not kind.startswith("cgroup2 "):
                continue
            mount_root, mountpoint = PurePosixPath(fields[3]), Path(fields[4])
            group = PurePosixPath(own)
            if group.is_relative_to(mount_root):
                current = mountpoint / group.relative_to(mount_root)
            elif group == PurePosixPath("/"):
                current = mountpoint  # namespace exposes the mounted group's own files
            else:
                continue
            while current.is_relative_to(mountpoint):
                values = {name: read_or_none(current / name)
                          for name in ("memory.max", "memory.current", "memory.events", "cpu.max")}
                if any(value is not None for value in values.values()):
                    locations[str(current)] = values
                if current == mountpoint:
                    break
                current = current.parent
    # The mounted cgroup root is still useful if ancestor paths are hidden by a namespace.
    if not locations and Path("/sys/fs/cgroup/cgroup.controllers").exists():
        base = Path("/sys/fs/cgroup")
        locations[str(base)] = {name: read_or_none(base / name)
                                for name in ("memory.max", "memory.current", "memory.events", "cpu.max")}
    meminfo = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemAvailable", "MemTotal"}:
            meminfo[key + "_bytes"] = int(value.split()[0]) * 1024
    limits = [int(row["memory.max"]) for row in locations.values()
              if (row.get("memory.max") or "").isdigit()]
    remaining = [int(row["memory.max"]) - int(row["memory.current"]) for row in locations.values()
                 if (row.get("memory.max") or "").isdigit() and (row.get("memory.current") or "").isdigit()]
    return {"proc_self_cgroup": membership, "cgroup_v2": locations or None, **meminfo,
            "effective_visible_memory_limit_bytes": min(limits, default=None),
            "visible_cgroup_headroom_bytes_before_reclaim": min(remaining, default=None)}


def run_child(argv, log):
    print(json.dumps({"running_child": argv}), flush=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False, text=True)
    output = log.read_text()
    print(output, end="", flush=True)
    return result.returncode, output


def main():
    if not (ROOT / "bootstrap-complete.json").is_file():
        raise FileNotFoundError("GPU bootstrap has not published bootstrap-complete.json")
    preflight_path = guarded(ROOT / "stage1-preflight.json")
    preflight_log = guarded(ROOT / "stage1-preflight.log")
    preflight = {"schema_version": 1, "before_gpu_check": cgroup_snapshot(),
                 "epoch_seconds": time.time()}
    publish_json(preflight_path, preflight)
    status, output = run_child([sys.executable, "scripts/preflight.py", "--root", str(ROOT),
                                "--require-gpu", "--min-vram-gib", "22", "--min-available-ram-gib",
                                "55", "--min-disk-gib", "40"], preflight_log)
    preflight["child_returncode"] = status
    try:
        preflight["child_inventory"] = json.loads(output)
    except ValueError:
        preflight["child_log"] = preflight_log.name
    preflight["after_gpu_check"] = cgroup_snapshot()
    publish_json(preflight_path, preflight)
    if status:
        raise RuntimeError(f"Runtime preflight failed, rc={status}. See {preflight_log}")

    config_overlay = install_overlay(ROOT, OVERLAY)
    status, _ = run_child([sys.executable, "-u", "scripts/stage1_prepare_artifacts.py", "--adapters-only"],
                          guarded(ROOT / "stage1-adapters.log"))
    if status:
        raise RuntimeError(f"Stage 1 adapter preparation failed, rc={status}")
    source = guarded(ROOT / "host/queues/full-C100-pilot-dev-responses.jsonl")
    destination = guarded(ROOT / "artifacts/full-C100-pilot-dev-responses.jsonl")
    if sha256(source) != PILOT_SHA:
        raise ValueError("Bundled Full C100 pilot response hash mismatch")
    if not destination.exists():
        publish(destination, source.read_bytes())
    if sha256(destination) != PILOT_SHA:
        raise ValueError("Runtime Full C100 pilot response hash mismatch")

    result = {"schema_version": 1, "status": "initial_stage1_inputs_ready",
              "full_C000_not_required_for_initial_queue": True,
              "preflight": preflight_path.name, "preflight_sha256": sha256(preflight_path),
              "artifacts_receipt": "stage1-preparation-receipt.json",
              "artifacts_receipt_sha256": sha256(ROOT / "stage1-preparation-receipt.json"),
              "pilot_responses": str(destination.relative_to(ROOT)), "pilot_responses_sha256": PILOT_SHA,
              "config_overlay": config_overlay}
    publish_json(guarded(ROOT / "stage1-initial-ready.json"), result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
