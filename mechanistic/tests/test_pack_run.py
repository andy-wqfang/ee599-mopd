import json
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from scripts import pack_run as p


def write_json(path, value):
    path.write_text(json.dumps(value))


def bf16(path, words):
    header = json.dumps({"weight": {"dtype": "BF16", "shape": [len(words)],
                                    "data_offsets": [0, len(words) * 2]}}, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack(f"<{len(words)}H", *words))


class PackRunTests(unittest.TestCase):
    def fixture(self, root, kind):
        base = root / "base"
        base.mkdir()
        bf16(base / "model.safetensors", [0x3f80, 0x3f80, 0x3f80, 0xbf80])
        write_json(base / "config.json", {})
        lock = root / "lock.json"
        identity = {x.name: {"bytes": x.stat().st_size, "sha256": p.sha_file(x)} for x in base.iterdir()}
        write_json(lock, {"student": {"repo_id": "test/student", "revision": "test-revision",
                                     "weights": {"model.safetensors": identity["model.safetensors"]},
                                     "metadata": {"config.json": identity["config.json"]}}})
        run = root / "run"
        label = "final" if kind == "full" else "batch-00002"
        final = run / "checkpoints" / label
        final.mkdir(parents=True)
        if kind == "lora":
            (final / "training_state.pt").write_bytes(b"Not evaluation state")
        weight_name = "model.safetensors" if kind == "full" else "adapter_model.safetensors"
        config_name = "config.json" if kind == "full" else "adapter_config.json"
        bf16(final / weight_name, [0x3f80, 0x3f81, 0x3f80, 0xbf83])
        for member in (config_name, "tokenizer.json", "tokenizer_config.json"):
            write_json(final / member, {})
        digest_key = "student_sha256" if kind == "full" else "adapter_sha256"
        receipt = {"run_id": "test-run", "checkpoint_format": 1, "exact_resume": kind == "lora",
                   "completed_rollout_batches": 2, "optimizer_steps": 8, "partial_batch": None,
                   digest_key: "a" * 64}
        write_json(final / "checkpoint_receipt.json", receipt)
        write_json(run / "resolved_config.json", {"run_id": "test-run", "output_dir": str(run),
                                                 "parameterization": kind, "max_rollout_batches": 2,
                                                 "model_revisions": {"student": "test-revision"}})
        write_json(run / "status.json", {"run_id": "test-run", "status": "complete", "parameterization": kind,
                                        "latest_checkpoint": str(final), "completed_rollout_batches": 2,
                                        "optimizer_steps": 8, "partial_batch": None,
                                        f"final_{digest_key}": "a" * 64})
        (run / "training.jsonl").write_text("source log\n")
        return run, base, lock, final, weight_name

    def test_round_trip_full_and_lora_with_original_files_intact(self):
        for kind in ("full", "lora"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                run, base, lock, final, weight_name = self.fixture(root, kind)
                result = p.pack_run(run, base, lock, 1)
                archive = run / result["archive"]["name"]
                self.assertEqual(result["archive"]["sha256"], p.sha_file(archive))
                self.assertEqual(result["archive"]["bytes"], archive.stat().st_size)
                self.assertEqual(result["reconstructed_files"][weight_name]["sha256"],
                                 p.sha_file(final / weight_name))
                self.assertFalse(result["exact_resume_supported"])
                self.assertEqual(result, p.read_json(run / "final-eval-archive.json"))
                self.assertEqual((run / "training.jsonl").read_text(), "source log\n")
                if kind == "full":
                    restored = root / "restored"
                    subprocess.run([sys.executable, str(p.ROOT / "scripts/delta.py"), "restore",
                                    "--base", str(base), "--archive", str(archive), "--output", str(restored)],
                                   check=True, capture_output=True)
                    self.assertEqual(p.sha_file(restored / weight_name), p.sha_file(final / weight_name))
                else:
                    with tarfile.open(archive, mode="r:gz") as tar:
                        self.assertCountEqual(tar.getnames(), result["reconstructed_files"])
                    self.assertNotIn(p.RESUME_STATE, result["reconstructed_files"])
                    self.assertTrue((final / p.RESUME_STATE).is_file())
                with self.assertRaises(FileExistsError):
                    p.pack_run(run, base, lock, 1)

    def test_pinned_base_mismatch_and_disk_reserve_do_not_publish(self):
        with tempfile.TemporaryDirectory() as temp:
            run, base, lock, _, _ = self.fixture(Path(temp), "lora")
            (base / "config.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "Pinned student base identity mismatch"):
                p.pack_run(run, base, lock, 1)
            self.assertFalse((run / "final-eval-archive.json").exists())
            with patch.object(p.shutil, "disk_usage") as stat:
                stat.return_value.free = p.MIN_RESERVE - 1
                with self.assertRaisesRegex(OSError, "4 GiB reserve"):
                    p.pack_run(run, base, lock, 1)
            self.assertFalse((run / "final-eval.tar.gz").exists())


if __name__ == "__main__":
    unittest.main()
