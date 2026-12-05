import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "host"))
import controller
import remote_job


def job(**fields):
    return controller.validate_job({
        "job_id": "arm-A", "argv": ["python", "-u", "scripts/train.py", "--config", "run.json"],
        "cwd": "/content/mopd-mechanistic", "run_dir": "/content/mopd-mechanistic/runs/arm-A",
        **fields,
    })


class ControllerTests(unittest.TestCase):
    def test_command_is_explicit_argv(self):
        self.assertEqual(controller.Colab("ee599-gpu").exec_command(Path("with spaces.py")), [
            "colab", "--auth", "adc", "exec", "-s", "ee599-gpu", "--timeout", "600",
            "-f", "with spaces.py",
        ])
        with self.assertRaises(ValueError):
            job(argv="python scripts/train.py")
        with self.assertRaises(ValueError):
            job(metadata=["checkpoints/final.bin"])
        with self.assertRaises(ValueError):
            job(expected_cost_cu=float("nan"))

    def test_actual_usage_format_and_reserve(self):
        usage = controller.parse_usage("Current balance: 79.15 compute units\n"
                                       "Usage rate: 10.32/hr\nActive assignments: 2\n")
        self.assertEqual(usage, controller.Usage(79.15, 10.32, 2))
        self.assertTrue(controller.can_start(usage, 50, 20, 60, 180))
        self.assertFalse(controller.can_start(usage, 60, 20, 60, 180))
        self.assertFalse(controller.can_start(controller.Usage(21, 0, 1), 0, 20, 60, 180))
        self.assertGreater(controller.stop_floor(controller.Usage(100, 30, 3), 20, 60, 180), 21)
        with self.assertRaises(ValueError):
            controller.parse_usage("usage unknown")

    def test_missing_mismatched_failed_and_stopped_receipt(self):
        receipt = {"job_id": "A", "attempt": "x", "phase": "finished", "returncode": 0}
        self.assertEqual(controller.classify_receipt(None, "A", "x"), "uncertain")
        self.assertEqual(controller.classify_receipt(receipt, "A", "y"), "uncertain")
        self.assertEqual(controller.classify_receipt(receipt, "A", "x"), "success")
        self.assertEqual(controller.classify_receipt(receipt | {"returncode": 1}, "A", "x"), "failed")
        self.assertEqual(controller.classify_receipt(receipt | {"stop_reason": "STOP"}, "A", "x"), "stopped")
        self.assertEqual(controller.classify_receipt(receipt | {"returncode": None}, "A", "x"), "uncertain")

    def test_missing_receipt_prevents_duplicate_on_restart(self):
        cli = Mock(session="test")
        cli.usage.return_value = controller.Usage(100, 10, 1)
        args = SimpleNamespace(reserve_cu=20, poll_seconds=60, grace_seconds=180)
        with tempfile.TemporaryDirectory() as temp, patch.object(controller, "launch") as launch, \
                patch.object(controller.Active, "reconcile", return_value=None):
            state = Path(temp)
            self.assertEqual(controller.run_queue(cli, [job()], state, args), 2)
            self.assertEqual(controller.run_queue(cli, [job()], state, args), 2)
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(json.loads((state / "arm-A/ledger.json").read_text())["state"], "uncertain")

    def test_budget_cutoff_uploads_only_job_scoped_stop(self):
        cli = Mock(session="test")
        cli.usage.return_value = controller.Usage(20.9, 10, 1)
        cli.upload.return_value = True
        args = SimpleNamespace(reserve_cu=20, poll_seconds=60, grace_seconds=180)
        with tempfile.TemporaryDirectory() as temp:
            state = Path(temp)
            active = controller.Active(cli, job() | {"attempt": "x"}, state, args, None)
            active.control_file = Mock(return_value={"phase": "running", "job_id": "arm-A", "attempt": "x"})
            active.poll()
            active.poll()
            cli.upload.assert_called_once_with(
                state / "STOP", "/content/mopd-mechanistic/runs/arm-A/control/arm-A/STOP"
            )

    def test_real_wrapper_receipt_and_claim_without_colab(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(temp)
            payload = {"job_id": "A", "attempt": "x", "run_dir": temp, "cwd": temp,
                       "argv": [sys.executable, "-c", "print('child output'); raise SystemExit(7)"],
                       "metadata": ["summary.json"], "grace_seconds": 1}
            (path / "summary.json").write_text("{}")
            remote_job.run_remote(payload)
            control = path / "control/A"
            self.assertIn("child output", (control / "remotejob.log").read_text())
            receipt = json.loads((control / "receipt.json").read_text())
            self.assertEqual(controller.classify_receipt(receipt, "A", "x"), "failed")
            self.assertEqual(receipt["metadata"], [{"path": "summary.json", "bytes": 2}])
            with self.assertRaises(FileExistsError):
                remote_job.run_remote(payload)


if __name__ == "__main__":
    unittest.main()
