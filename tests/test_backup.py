import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import backup


class BackupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.run = base / "local"
        self.run.mkdir()
        self.target = base / "drive"

    def checkpoint(self, index):
        cp = self.run / "checkpoints" / f"batch-{index:05}"
        cp.mkdir(parents=True)
        (self.run / "training.jsonl").write_bytes(b"committed\nmore bytes\n")
        (cp / "checkpoint_receipt.json").write_text(json.dumps({
            "completed_rollout_batches": index, "optimizer_steps": index,
            "exact_resume": True, "log_offsets": {"training.jsonl": 10, "rollouts.jsonl": 0},
        }))
        (cp / "training_state.pt").write_bytes(f"state-{index}".encode())
        return cp

    def test_publish_restore_records_exact_prefix(self):
        source = self.checkpoint(1)
        (source.parent / ".batch-00002.partial").mkdir()
        backup.backup(self.run, self.target)
        published = self.target / "checkpoints" / source.name
        self.assertEqual(backup.verify(published), published)
        self.assertFalse((published.parent / ".batch-00002.partial").exists())
        fresh = self.run.with_name("fresh")
        restored = backup.restore(self.target, fresh)
        self.assertEqual((fresh / "training.jsonl").read_bytes(), b"committed\n")
        self.assertFalse((restored / backup.MARKER).exists())
        self.assertFalse((restored / backup.LOG_DIR).exists())
        with self.assertRaises(FileExistsError):
            backup.restore(self.target, fresh)

    def test_interrupted_copy_never_publishes(self):
        self.checkpoint(1)
        backup.backup(self.run, self.target)
        self.checkpoint(2)
        with patch.object(backup.shutil, "copyfile", side_effect=OSError("simulated interruption")):
            # Do not fail in the optional small-file sync.
            with patch.object(backup, "copy_small"):
                self.assertIn("deferred", backup.backup(self.run, self.target)[0])
        root = self.target / "checkpoints"
        self.assertEqual([p.name for p in root.iterdir()], ["batch-00001"])
        backup.verify(root / "batch-00001")

    def test_corrupt_newest_falls_back_and_preserves_originals(self):
        local = [self.checkpoint(i) for i in (1, 2, 3)]
        backup.backup(self.run, self.target)
        root = self.target / "checkpoints"
        (root / "batch-00003" / "training_state.pt").write_bytes(b"broken!")
        dest = backup.restore(self.target, self.run.with_name("fresh"))
        self.assertEqual(dest.name, "batch-00002")
        self.assertTrue(all(p.exists() for p in local))

    def test_prunes_backups_only_after_new_pair_validates(self):
        local = [self.checkpoint(i) for i in (1, 2)]
        backup.backup(self.run, self.target)
        local.append(self.checkpoint(3))
        backup.backup(self.run, self.target)
        root = self.target / "checkpoints"
        self.assertEqual(sorted(p.name for p in root.iterdir()), ["batch-00002", "batch-00003"])
        self.assertTrue(all(p.exists() for p in local))

    def test_existing_log_conflict_is_never_overwritten(self):
        local = self.checkpoint(1)
        backup.backup(self.run, self.target)
        fresh = self.run.with_name("fresh")
        fresh.mkdir()
        (fresh / "training.jsonl").write_bytes(b"another run\n")
        with self.assertRaisesRegex(ValueError, "Existing log differs"):
            backup.restore(self.target, fresh, label=local.name)
        self.assertEqual((fresh / "training.jsonl").read_bytes(), b"another run\n")
        self.assertFalse((fresh / "checkpoints" / local.name).exists())


if __name__ == "__main__":
    unittest.main()
