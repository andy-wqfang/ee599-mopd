"""CPU-only admission-integrity and end-to-end inherited flock tests."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import unittest

from host import local_stage3_3090 as launcher
from scripts import vllm_stage3_lease as gpu

ROOT = Path(__file__).resolve().parents[1]


class Stage3Release(unittest.TestCase):
    def test_production_evaluator_and_worker_keep_lease_after_ancestors_die(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            lock = temp / "lease"
            wrapper = temp / "fake_evaluator.py"
            worker = temp / "fake_worker.py"
            venv = temp / "venv"
            (venv / "bin").mkdir(parents=True)
            (venv / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
            (venv / "bin/python").symlink_to(Path(sys.executable).resolve())
            worker.write_text("""
import argparse, fcntl, os, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--output', type=Path)
p.add_argument('--gpu-lease-fd', type=int)
a=p.parse_args()
fcntl.flock(a.gpu_lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
(a.output/'worker-pid').write_text(str(os.getpid()))
while not (a.output/'worker-stop').exists():
    time.sleep(.05)
""")
            wrapper.write_text(f"""
import argparse, functools, os, sys, time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, {str(ROOT)!r})
from scripts import evaluate_vllm_stage3 as e
p=argparse.ArgumentParser()
p.add_argument('--gpu-lease-fd', type=int)
a=p.parse_args()
root=Path({str(temp)!r})
e.lease.gpu_lease=functools.partial(e.lease.gpu_lease, path=root/'lease')
e.worker.__file__=str(root/'fake_worker.py')
(root/'evaluator-pid').write_text(str(os.getpid()))
e.run_worker(SimpleNamespace(gpu_lease_fd=a.gpu_lease_fd, vllm_python=root/'venv/bin/python',
                             output=root, max_wall_seconds=30), time.monotonic()+30)
""")
            start = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
from host import local_stage3_3090 as l
root=Path({str(temp)!r})
l.LOCK=root/'lease'
with l.lease() as fd:
    l.invoke([sys.executable, str(root/'fake_evaluator.py')], root/'supervisor.log', root, 30, gpu_fd=fd)
"""
            supervisor = subprocess.Popen([sys.executable, "-c", start], start_new_session=True)
            worker_pid = evaluator_pid = None
            try:
                def wait_pid(name):
                    path = temp / name
                    deadline = time.monotonic() + 8
                    while time.monotonic() < deadline:
                        if path.is_file() and path.read_text():
                            return int(path.read_text())
                        if supervisor.poll() is not None:
                            self.fail(f"Supervisor stopped before {name}: {supervisor.returncode}")
                        time.sleep(.03)
                    self.fail(f"Missing fixture PID: {name}")

                evaluator_pid = wait_pid("evaluator-pid")
                worker_pid = wait_pid("worker-pid")

                def held():
                    fd = os.open(lock, os.O_RDWR)
                    try:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    finally:
                        os.close(fd)

                held()
                supervisor.kill()
                supervisor.wait(timeout=3)
                held()
                os.kill(evaluator_pid, signal.SIGKILL)
                held()
                (temp / "worker-stop").touch()
                deadline = time.monotonic() + 5
                while True:
                    try:
                        with gpu.gpu_lease(path=lock):
                            break
                    except BlockingIOError:
                        self.assertLess(time.monotonic(), deadline, "Lock did not release after the actual worker exited")
                        time.sleep(.03)
                worker_pid = evaluator_pid = None
            finally:
                if supervisor.poll() is None:
                    supervisor.kill()
                    supervisor.wait()
                for pid in (evaluator_pid, worker_pid):
                    if pid is not None:
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_queue_rejects_any_baseline_handoff_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "results/MixSFT"
            output.mkdir(parents=True)
            stop = output / "interrupt-1.json"
            stop.write_text("bounded interruption\n")
            summary = root / "proof-interruption.json"
            archive = root / "MixSFT-dev-evaluation.tar.gz"
            archive.write_bytes(b"verified archive")
            sha = launcher.checked_file
            result = {"manifest_sha256": "m", "runtime_sha256": "r", "protocol_sha256": "p",
                      "request_plan_sha256": "q", "responses_sha256": "g", "first_chunk_sha256": "f",
                      "graded_requests": 256, "artifact_sha256": {"raw-chunk-01.json": "raw1", "evidence-2.json": "proof2"}}
            launcher.raw.atomic(summary, {"interruption_receipt": str(stop), "interruption_receipt_sha256": sha(stop),
                           "first_chunk_sha256": "f", "manifest_sha256": "m"})
            proof = result | {"status": "complete_verified_controlled_restart", "first_chunk_preserved": True,
                             "interruption_summary_sha256": sha(summary), "interruption_receipt_sha256": sha(stop),
                             "archive": str(archive), "archive_sha256": sha(archive)}
            with patch.object(launcher, "completed", return_value=result):
                launcher.verify_queue_baseline(root, proof)
                for name in ("manifest_sha256", "responses_sha256", "artifact_sha256"):
                    with self.subTest(name=name), patch.object(launcher, "completed", return_value=result | {name: "changed"}):
                        with self.assertRaisesRegex(ValueError, "differ from reviewed proof"):
                            launcher.verify_queue_baseline(root, proof)
                for path in (stop, summary, archive):
                    with self.subTest(path=path):
                        before = path.read_bytes()
                        path.write_bytes(b"modified")
                        with self.assertRaisesRegex(ValueError, "File hash changed"):
                            launcher.verify_queue_baseline(root, proof)
                        path.write_bytes(before)


if __name__ == "__main__":
    unittest.main()
