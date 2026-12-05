import contextlib
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from host import download_evaluation as download
from scripts.emit_evaluation_backup_receipt import emit_receipt, FILES, RECEIPT
from scripts.evaluate_domains import object_hash, output_lock


class FakeFiles:
    def __init__(self, runtime, disconnect_once=False):
        self.runtime = runtime
        self.disconnect_once = disconnect_once
        self.requests = []

    @contextlib.contextmanager
    def stream(self, remote, offset):
        name = Path(remote).name
        self.requests.append((name, offset))
        path = self.runtime / name
        size = path.stat().st_size
        headers = {"Content-Length": str(size - offset)}
        if offset:
            headers["Content-Range"] = f"bytes {offset}-{size - 1}/{size}"

        def packets(chunk_size, decode_content=False):
            with path.open("rb") as stream:
                stream.seek(offset)
                while chunk := stream.read(chunk_size):
                    yield chunk
                    if name == "responses.jsonl" and self.disconnect_once:
                        self.disconnect_once = False
                        raise OSError("simulated socket interruption")

        yield SimpleNamespace(status_code=206 if offset else 200, headers=headers,
                              raw=SimpleNamespace(stream=packets))


def fixture(directory, *, large=False):
    directory.mkdir()
    manifest = {"protocol": {"fixture": True}}
    sha = object_hash(manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    (directory / "runtime.json").write_text("{}")
    (directory / "summary.json").write_text(json.dumps({
        "status": "complete", "resolved_responses": 1, "expected_responses": 1, "manifest_sha256": sha,
    }))
    interrupted = {"request_id": "q", "attempt": 1, "manifest_sha256": sha,
                   "request_status": "interrupted", "verification": {"status": "interrupted"}}
    resolved = interrupted | {"attempt": 2, "request_status": "resolved", "verification": {"status": "pass"},
                              "raw_response": "a" * (11 * 1024**2 if large else 24)}
    (directory / "responses.jsonl").write_text("\n".join(map(json.dumps, (interrupted, resolved))) + "\n")


class EvaluationBackupTests(unittest.TestCase):
    def test_large_resumed_download_matches_actual_emitter(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(download.time, "sleep"):
            root = Path(temp)
            runtime = root / "simulated-runtime"
            fixture(runtime, large=True)
            receipt = emit_receipt(runtime)
            self.assertGreater(receipt["files"]["responses.jsonl"]["bytes"], 10_000_000)
            self.assertEqual(receipt, emit_receipt(runtime))
            fake = FakeFiles(runtime, disconnect_once=True)
            target = root / "new-host-backup"
            result = download.sync_evaluation(fake, "/content/evals/fixture", target, "gpu")
            self.assertEqual(result["resolved_responses"], 1)
            self.assertIn(("responses.jsonl", 1024**2), fake.requests)
            self.assertEqual((target / RECEIPT).read_bytes(), (runtime / RECEIPT).read_bytes())
            for filename in FILES:
                self.assertEqual(hashlib.sha256((target / filename).read_bytes()).hexdigest(),
                                 receipt["files"][filename]["sha256"])
            fake.requests.clear()
            self.assertEqual(download.sync_evaluation(fake, "/content/evals/fixture", target, "gpu"), result)
            self.assertEqual(fake.requests, [(RECEIPT, 0)])

    def test_tampered_remote_responses_never_publish_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime, target = root / "runtime", root / "new-host-backup"
            fixture(runtime)
            emit_receipt(runtime)
            original = (runtime / "responses.jsonl").read_bytes()
            (runtime / "responses.jsonl").write_bytes(b"x" + original[1:])
            with self.assertRaisesRegex(download.BackupError, "SHA-256"):
                download.sync_evaluation(FakeFiles(runtime), "/content/evals/fixture", target, "gpu")
            self.assertFalse(target.exists())
            self.assertFalse(any(path.is_dir() and path.name.startswith(".evaluation-download-")
                                 for path in root.iterdir()))

    def test_incomplete_responses_not_sealed(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = Path(temp) / "runtime"
            fixture(runtime)
            raw = runtime / "responses.jsonl"
            raw.write_bytes(raw.read_bytes().splitlines()[0] + b"\n")
            with self.assertRaisesRegex(ValueError, "unfinished"):
                emit_receipt(runtime)
            self.assertFalse((runtime / RECEIPT).exists())

    def test_active_evaluator_lock_prevents_sealing(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = Path(temp) / "runtime"
            fixture(runtime)
            with output_lock(runtime), self.assertRaisesRegex(RuntimeError, "still owns"):
                emit_receipt(runtime)
            self.assertFalse((runtime / RECEIPT).exists())


if __name__ == "__main__":
    unittest.main()
