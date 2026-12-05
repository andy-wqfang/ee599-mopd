"""Validate the portable mechanistic bundle on the existing CPU Colab runtime."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def archive_hash(path):
    sidecar = path.with_name(path.name + ".sha256")
    expected = sidecar.read_text(encoding="utf-8").split()[0].lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or sha256(path) != expected:
        raise ValueError(f"Archive SHA-256 mismatch: {path.name}")
    return expected


def verify_spec(path, expected):
    if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch: {path.name}")


def safe_extract(path, output, max_bytes):
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        seen = set()
        size = 0
        for member in members:
            relative = PurePosixPath(member.name)
            if (relative.is_absolute() or ".." in relative.parts or relative in seen
                    or not (member.isfile() or member.isdir())):
                raise ValueError(f"Unexpected archive entry: {member.name}")
            seen.add(relative)
            size += member.size
        if size > max_bytes:
            raise ValueError(f"Archive exceeds CPU validation input limit: {path.name}")
        archive.extractall(output, members=members, filter="data")


def verify_source(root):
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    expected = manifest["files"]
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*")
              if path.is_file() and path != root / "SOURCE_MANIFEST.json"}
    if not expected or actual != set(expected):
        raise ValueError(f"Source manifest coverage mismatch. Absent={set(expected) - actual}, extra={actual - set(expected)}")
    for relative, spec in expected.items():
        verify_spec(root / relative, spec)
    return len(expected)


def verify_fixtures(root, fixtures):
    lock = json.loads((root / "configs/model-lock.json").read_text())
    metadata = lock["student"]["metadata"]
    model = fixtures / "student"
    if set(os.listdir(model)) != set(metadata):
        raise ValueError("Student fixture does not contain exactly pinned model/tokenizer metadata")
    for name, spec in metadata.items():
        verify_spec(model / name, spec)
    archive_manifest = json.loads((root / "stage1-artifact-manifest.json").read_text())
    responses = fixtures / "full-C100-dev-responses.jsonl"
    verify_spec(responses, archive_manifest["artifacts/full-C100-dev-responses.jsonl"])
    actual = {path.relative_to(fixtures).as_posix() for path in fixtures.rglob("*") if path.is_file()}
    if actual != {f"student/{name}" for name in metadata} | {responses.name}:
        raise ValueError("CPU fixture contains extra files")
    return model, responses


TEST_RUNNER = """
import json
from pathlib import Path
import sys
import unittest

suite = unittest.defaultTestLoader.discover('tests')
result = unittest.TextTestRunner(verbosity=2).run(suite)
counts = dict(tests_run=result.testsRun,
              tests_passed=result.testsRun - len(result.skipped) - len(result.failures) - len(result.errors) -
                           len(result.expectedFailures) - len(result.unexpectedSuccesses),
              skipped=len(result.skipped), failures=len(result.failures), errors=len(result.errors),
              expected_failures=len(result.expectedFailures), unexpected_successes=len(result.unexpectedSuccesses))
Path(sys.argv[1]).write_text(json.dumps(counts) + '\\n')
raise SystemExit(0 if result.wasSuccessful() and result.testsRun > 0 and counts['tests_passed'] == result.testsRun else 1)
"""


def atomic_copy(path, target):
    temporary = target.with_name(f".{target.name}.partial")
    shutil.copyfile(path, temporary)
    if sha256(path) != sha256(temporary):
        temporary.unlink()
        raise IOError(f"Drive copy verification failed: {target.name}")
    temporary.replace(target)


def main():
    content = Path("/content")
    mount = content / "drive"
    source = content / "mopd-mechanistic-source.tar.gz"
    fixture = content / "mopd-mechanistic-cpu-fixtures.tar.gz"
    target = mount / "MyDrive/ee599-mopd/mechanistic/setup-validation"
    log = content / "mechanistic-cpu-validation.log"
    report_path = content / "mechanistic-cpu-validation.json"
    report = {"status": "failed", "validation_kind": "CPU fixtures only",
              "gpu_training_run": False, "model_weights_loaded": False,
              "python": sys.version.split()[0], "drive_path": str(target)}
    start = time.monotonic()
    error = None
    with tempfile.TemporaryDirectory(prefix="mechanistic-cpu-validation-", dir=content) as tmp:
        temp = Path(tmp)
        root = temp / "mopd-mechanistic"
        with log.open("w", encoding="utf-8", buffering=1) as stream:
            try:
                if not mount.is_mount() or not (mount / "MyDrive").is_dir():
                    raise RuntimeError("Google Drive is not mounted")
                report["source_archive_sha256"] = archive_hash(source)
                report["fixture_archive_sha256"] = archive_hash(fixture)
                source_hash = report["source_archive_sha256"]
                print(f"Verified source archive {source_hash}", flush=True)
                stream.write(f"Verified source archive {source_hash}\n")
                fixture_root = temp / "fixtures"
                fixture_root.mkdir()
                safe_extract(source, temp, 100_000_000)
                safe_extract(fixture, fixture_root, 32_000_000)
                report["verified_source_files"] = verify_source(root)
                model, responses = verify_fixtures(root, fixture_root)
                report["fixture_responses_sha256"] = sha256(responses)
                report["dependencies"] = {name: importlib.metadata.version(name)
                                          for name in ("torch", "transformers", "peft", "accelerate")}
                env = os.environ | {"TEST_STUDENT_TOKENIZER": str(model),
                                    "TEST_C100_RESPONSES": str(responses),
                                    "CUDA_VISIBLE_DEVICES": "",
                                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                    "PYTHONDONTWRITEBYTECODE": "1"}
                counts_path = temp / "test-counts.json"
                with subprocess.Popen([sys.executable, "-u", "-c", TEST_RUNNER, str(counts_path)],
                                      cwd=root, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True) as process:
                    for line in process.stdout:
                        stream.write(line)
                        print(line, end="", flush=True)
                    report["test_exit_code"] = process.wait()
                if counts_path.is_file():
                    report.update(json.loads(counts_path.read_text()))
                if report["test_exit_code"]:
                    raise RuntimeError("Expected the complete discovered suite to pass without skips")
                target.mkdir(parents=True, exist_ok=True)
                atomic_copy(source, target / source.name)
                atomic_copy(source.with_name(source.name + ".sha256"), target / (source.name + ".sha256"))
                handoff = root / "AGY_HANDOFF.md"
                if handoff.is_file():
                    atomic_copy(handoff, target / handoff.name)
                report["handoff_copied"] = handoff.is_file()
                report["status"] = "passed"
            except Exception as exc:
                error = exc
                report["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc(file=stream)

        report["elapsed_seconds"] = round(time.monotonic() - start, 2)
        if mount.is_mount() and (mount / "MyDrive").is_dir():
            try:
                target.mkdir(parents=True, exist_ok=True)
                atomic_copy(log, target / log.name)
                report["drive_log_verified"] = True
            except Exception as exc:
                error = error or exc
                report["status"] = "failed"
                report["drive_log_error"] = str(exc)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if report.get("drive_log_verified"):
            atomic_copy(report_path, target / report_path.name)
        print(report_path.read_text(), flush=True)
        if error is not None:
            raise RuntimeError("CPU validation did not complete. See the report and log.") from error


main()
