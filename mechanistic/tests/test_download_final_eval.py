import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "host"))
import download_final_eval as backup


def spec(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def receipt(data):
    identity = {"name": "final-eval.delta.gz", **spec(data)}
    value = {"format": 1, "run_id": "r1", "parameterization": "full",
             "purpose": "weights-only evaluation backup", "exact_resume_supported": False,
             "codec": "MOPD-checkpoint-delta-v1+gzip", "archive": identity,
             "base": {"repo_id": "base", "revision": "locked",
                      "model_lock_sha256": "a" * 64, "files": {"model.safetensors": spec(b"base")}},
             "checkpoint_identity": {"completed_rollout_batches": 2, "student_sha256": "b" * 64},
             "reconstructed_files": {"checkpoint_receipt.json": spec(b"{}"), "model.safetensors": spec(b"trained")}}
    return json.dumps(value).encode()


@contextlib.contextmanager
def response(*chunks, status=200, headers=None, interrupt=False):
    def stream(_chunk, **_options):
        yield from chunks
        if interrupt:
            raise OSError("transport exception containing private URL must not leak")
    yield SimpleNamespace(status_code=status, headers=headers or {}, raw=SimpleNamespace(stream=stream))


class BackupTests(unittest.TestCase):
    def setUp(self):
        self.runtime = "/content/mopd-mechanistic/runs/r1"
        self.archive = self.runtime + "/final-eval.delta.gz"
        self.data = b"full-archive"
        self.packed = receipt(self.data)

    def test_stream_recovers_from_partial_via_exact_range(self):
        cli = Mock()
        cli.stream.side_effect = [response(self.packed), response(self.data[:4], interrupt=True),
                                  response(self.data[4:], status=206,
                                           headers={"Content-Range": "bytes 4-11/12", "Content-Length": "8"})]
        with tempfile.TemporaryDirectory() as temp, patch.object(backup.time, "sleep"):
            directory = Path(temp)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                result = backup.sync_archive(cli, self.runtime, directory, "gpu")
            self.assertNotIn("private URL", log.getvalue())
            self.assertEqual((directory / "final-eval.delta.gz").read_bytes(), self.data)
            self.assertEqual((directory / backup.RECEIPT).read_bytes(), self.packed)
            self.assertEqual(json.loads((directory / backup.VERIFICATION).read_text()), result)
            self.assertEqual(result["archive"]["sha256"], spec(self.data)["sha256"])
            self.assertEqual(result["source_base_revision"], "locked")
            self.assertEqual([item.args for item in cli.stream.call_args_list], [
                (self.runtime + "/" + backup.RECEIPT, 0), (self.archive, 0), (self.archive, 4),
            ])

    def test_disk_floor_blocks_archive_before_transfer(self):
        cli = Mock()
        cli.stream.side_effect = [response(self.packed)]
        with tempfile.TemporaryDirectory() as temp, patch.object(backup.shutil, "disk_usage",
                 return_value=SimpleNamespace(free=backup.MIN_RESERVE + len(self.data) - 1)):
            output = Path(temp)
            with self.assertRaisesRegex(backup.BackupError, "4 GiB reserve"):
                backup.sync_archive(cli, self.runtime, output, "gpu")
            cli.stream.assert_called_once()
            self.assertFalse((output / "final-eval.delta.gz").exists())

    def test_bad_hash_never_publishes_archive_or_receipts(self):
        cli = Mock()
        cli.stream.side_effect = [response(self.packed), response(b"x" * len(self.data))]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            with self.assertRaisesRegex(backup.BackupError, "SHA-256"):
                backup.sync_archive(cli, self.runtime, output, "gpu")
            self.assertEqual([p.name for p in output.iterdir()], [".final-eval-download.lock"])

    def test_filesystem_partial_removed_on_terminal_transfer_failure(self):
        cli = Mock()
        cli.stream.side_effect = [response(self.packed), response(b"part", interrupt=True),
                                  response(status=503), response(status=503)]
        with tempfile.TemporaryDirectory() as temp, patch.object(backup.time, "sleep"):
            output = Path(temp)
            with self.assertRaisesRegex(backup.TransferError, "HTTP 503"):
                backup.sync_archive(cli, self.runtime, output, "gpu")
            self.assertEqual([p.name for p in output.iterdir()], [".final-eval-download.lock"])

    def test_existing_verified_archive_does_not_redownload(self):
        cli = Mock()
        cli.stream.side_effect = [response(self.packed)]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            (output / "final-eval.delta.gz").write_bytes(self.data)
            result = backup.sync_archive(cli, self.runtime, output, "gpu")
            self.assertEqual(result["status"], "verified")
            cli.stream.assert_called_once()

    def test_missing_verified_reconstruction_blocks_archive_request(self):
        packed = json.loads(self.packed)
        del packed["reconstructed_files"]
        cli = Mock()
        cli.stream.side_effect = [response(json.dumps(packed).encode())]
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(backup.BackupError, "reconstruction evidence"):
                backup.sync_archive(cli, self.runtime, Path(temp), "gpu")
            cli.stream.assert_called_once()


if __name__ == "__main__":
    unittest.main()
