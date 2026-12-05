#!/usr/bin/env python3
"""Write a verified source-free archive of one completed local vLLM evaluation."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import tarfile
import tempfile

if __package__:
    from . import vllm_stage3_contract as c
else:
    import vllm_stage3_contract as c

hf, raw = c.hf, c.raw


def backup(source, output):
    source, output = source.resolve(), output.absolute()
    c.require(not output.exists() and not output.is_symlink() and source not in output.resolve().parents,
              "Backup must be a fresh file outside the evaluation")
    with hf.output_lock(source):
        manifest = c.read_json(source / "manifest.json")
        protocol = manifest["protocol"]
        c.validate_protocol(protocol, protocol["stage"], protocol["data_sha256"])
        runtime = c.validate_runtime(c.read_json(source / "runtime.json"), protocol)
        mhash, rhash = hf.object_hash(manifest), hf.object_hash(runtime)
        if protocol["stage"] == "final":
            c.require(rhash == manifest["expected_runtime_sha256"], "Final backup runtime differs from freeze")
        summary, state = (c.read_json(source / name) for name in ("summary.json", "state.json"))
        c.require(state["manifest_sha256"] == summary["manifest_sha256"] == mhash
                  and state["phase"] == summary["status"] == "complete" and summary["runtime_sha256"] == rhash
                  and summary["responses_sha256"] == hf.file_hash(source / "responses.jsonl"), "Cannot archive an incomplete or changed evaluation")
        plan = c.validate_plan(c.read_json(source / "request-plan.json"), manifest)
        names = {"manifest.json", "request-plan.json", "runtime.json", "summary.json", "responses.jsonl", "state.json"}
        for index, chunk in c.committed(source, manifest, runtime, plan, complete=True):
            names.add(raw.chunk_path(source, index).name)
            names.add(chunk["evidence"]["name"])
        names.update(p.name for p in source.glob("interrupt-*.json"))
        inventory = {}
        for name in sorted(names):
            path = source / name
            c.require(path.is_file() and not path.is_symlink(), "Invalid backup source entry")
            inventory[name] = {"bytes": path.stat().st_size, "sha256": hf.file_hash(path)}
        receipt = hf.canonical(dict(schema_version=1, engine_profile=protocol["engine"]["profile"], manifest_sha256=mhash,
                                   runtime_sha256=rhash, inventory=inventory)).encode() + b"\n"
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", suffix=".tmp", delete=False) as dest:
            temp = Path(dest.name)
            with tarfile.open(fileobj=dest, mode="w:gz", compresslevel=3) as archive:
                for name in inventory:
                    archive.add(source / name, arcname=name, recursive=False)
                item = tarfile.TarInfo("backup-inventory.json")
                item.size = len(receipt)
                archive.addfile(item, io.BytesIO(receipt))
            dest.flush()
            os.fsync(dest.fileno())
        # Verify the transferred payload, not just source file hashes.
        with tarfile.open(temp, "r:gz") as archive:
            member_names = set()
            for member in archive:
                c.require(member.isfile() and member.name not in member_names, "Malformed backup member")
                member_names.add(member.name)
                with archive.extractfile(member) as stream:
                    if member.name == "backup-inventory.json":
                        c.require(stream.read() == receipt, "Backup inventory mismatch")
                    else:
                        expect = inventory[member.name]
                        c.require(member.size == expect["bytes"] and
                                  hashlib.file_digest(stream, "sha256").hexdigest() == expect["sha256"], "Backup payload mismatch")
            c.require(member_names == set(inventory) | {"backup-inventory.json"}, "Backup inventory coverage differs")
        os.link(temp, output)
        temp.unlink()
        fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return hf.file_hash(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(backup(args.evaluation, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
