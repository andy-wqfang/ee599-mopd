"""CPU-only subprocess coverage of supervisor completion and backup reporting."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_supervised


class SupervisorTests(unittest.TestCase):
    def test_success_requires_verified_backup_when_requested(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "local"
            run.mkdir()
            config = root / "config.json"
            config.write_text(json.dumps({"output_dir": str(run)}))
            fake = root / "train.py"
            fake.write_text(textwrap.dedent("""
                import json, sys
                from pathlib import Path

                config = json.loads(Path(sys.argv[sys.argv.index("--config") + 1]).read_text())
                run = Path(config["output_dir"])
                cp = run / "checkpoints" / "batch-00001"
                if not cp.exists():
                    cp.mkdir(parents=True)
                    (cp / "training_state.pt").write_bytes(b"test checkpoint")
                    (cp / "checkpoint_receipt.json").write_text(json.dumps({
                        "completed_rollout_batches": 1, "optimizer_steps": 1,
                        "exact_resume": True, "log_offsets": {},
                    }))
            """))
            args = SimpleNamespace(resume=False, interval=1, grace_seconds=1, keep=2)
            with (patch.object(run_supervised, "__file__", str(root / "run_supervised.py")),
                  patch.object(run_supervised.signal, "signal"),
                  contextlib.redirect_stdout(io.StringIO()) as out,
                  contextlib.redirect_stderr(io.StringIO()) as err,
                  (root / "trainer.lock").open("a") as lock):
                common = (args, config, {"max_wall_seconds": 15}, run)
                good = root / "drive"
                self.assertEqual(run_supervised.launch(*common, good, run / "STOP", lock), 0)
                self.assertIn("Verified Drive backup", out.getvalue())
                broken = root / "not-a-directory"
                broken.touch()
                self.assertEqual(run_supervised.launch(*common, broken, run / "STOP", lock), 2)
                self.assertIn("No verified Drive copy", err.getvalue())


if __name__ == "__main__":
    unittest.main()
