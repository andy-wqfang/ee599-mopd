import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from scripts import delta, stage1_prepare_artifacts as prepare


class Stage1ArtifactTests(unittest.TestCase):
    def test_full_delta_restore_with_approved_models_root_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            root = scratch / "runtime"
            root.mkdir()
            models = scratch / "model-cache"
            models.mkdir()
            (root / "models").symlink_to(models, target_is_directory=True)
            base = models / "student"
            expected = scratch / "expected-full"
            for directory, value in ((base, 0.3), (expected, 0.4)):
                directory.mkdir()
                save_file({"weights": torch.tensor([value], dtype=torch.bfloat16)}, directory / "model.safetensors")
            archive = scratch / "full.delta.gz"
            with archive.open("wb") as stream:
                delta.pack(base, expected, stream, 1)
            lock = {"revision": "test", "weights": {"model.safetensors": prepare.fingerprint(base / "model.safetensors")},
                    "metadata": {}}
            destination = prepare.checked_local((root / "models").resolve(), "full-C000")
            with patch.object(prepare, "DISK_RESERVE", 0):
                receipt = prepare.restore_full(archive, base, destination, None, lock)
                self.assertEqual(receipt, prepare.restore_full(archive, base, destination, receipt, lock))
            self.assertEqual((destination / "model.safetensors").read_bytes(),
                             (expected / "model.safetensors").read_bytes())
            (destination / "model.safetensors").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "differs from verified receipt"):
                prepare.restore_full(archive, base, destination, receipt, lock)
            (base / "model.safetensors").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "differs from pinned revision"):
                prepare.restore_full(archive, base, destination, receipt, lock)
            (models / "outside").symlink_to(scratch, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                prepare.checked_local(models, "outside")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                prepare.checked_local(models, "../escape")

    def test_small_archive_rejects_links_and_capacity_shortfall(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "upload.tar"
            member_name = "artifacts/file"
            with tarfile.open(archive, "w") as stream:
                file = tarfile.TarInfo(member_name)
                file.type = tarfile.SYMTYPE
                file.linkname = "/etc/passwd"
                stream.addfile(file, io.BytesIO())
            lock = {member_name: {"bytes": 0, "sha256": "unused"}}
            with patch.object(prepare, "DISK_RESERVE", 0):
                with self.assertRaisesRegex(ValueError, "Unexpected or duplicate"):
                    prepare.restore_small(archive, root, lock)
            self.assertFalse((root / "artifacts").exists())
            with patch.object(prepare, "DISK_RESERVE", 2**100):
                with self.assertRaisesRegex(OSError, "Insufficient space"):
                    prepare.restore_small(archive, root, lock)


if __name__ == "__main__":
    unittest.main()
