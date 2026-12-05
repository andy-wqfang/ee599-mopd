import copy
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import random
import tempfile
import time
import unittest
from pathlib import Path

import torch

from src.checkpoint import capture_rng, fingerprint, latest_boundary, restore_rng, rollback_logs
from src.full_optimizer import MasterAdamW
from src.trainer import PromptSchedule, Recorder, parameter_layout, save_checkpoint, trainable_digest


class TinyModel(torch.nn.Module):
    def __init__(self, full):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2, dtype=torch.bfloat16 if full else torch.float32)

    def forward(self, value):
        return self.linear(value)

    def save_pretrained(self, output, **kwargs):
        torch.save(self.state_dict(), output / "weights.pt")


class TinyTokenizer:
    def save_pretrained(self, output):
        (output / "tokenizer.json").write_text("{}")


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.data = self.root / "prompts.jsonl"
        self.data.write_text("".join(json.dumps({"id": f"{domain}-{index}", "domain": domain,
            "prompt": [{"role": "user", "content": str(index)}]}) + "\n"
            for domain, count in (("math", 3), ("if", 5)) for index in range(count)))

    def new_objects(self, full, seed):
        random.seed(seed)
        torch.manual_seed(seed)
        schedule = PromptSchedule(self.data, seed)
        model = TinyModel(full)
        optimizer = (MasterAdamW(model.parameters(), lr=0.02, placement="cpu",
                                 parameter_names=[name for name, _ in model.named_parameters()])
                     if full else torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.0))
        return schedule, model, optimizer

    def batch(self, schedule, model, optimizer):
        ids = [row["id"] for row in schedule.next_batch(8)]
        features = torch.randn(2, 2) + random.random() + sum(int(i[-1]) for i in ids)
        output = model(features.to(model.linear.weight.dtype))
        optimizer.zero_grad(set_to_none=True)
        output.float().square().sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return ids, features

    def assert_nested_equal(self, x, y):
        if isinstance(x, torch.Tensor):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        elif isinstance(x, dict):
            self.assertEqual(list(x), list(y))
            for key in x:
                self.assert_nested_equal(x[key], y[key])
        elif isinstance(x, (tuple, list)):
            self.assertEqual(len(x), len(y))
            for a, b in zip(x, y):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(x, y)

    def test_two_batch_resume(self):
        for full in (True, False):
            with self.subTest(full=full):
                schedule, model, optimizer = self.new_objects(full, 123)
                self.batch(schedule, model, optimizer)
                expected = self.batch(schedule, model, optimizer)
                expected_weights = copy.deepcopy(model.state_dict())
                expected_optimizer = copy.deepcopy(optimizer.state_dict())
                expected_schedule = schedule.state_dict()
                expected_rng = capture_rng()

                schedule, model, optimizer = self.new_objects(full, 123)
                output = self.root / ("full" if full else "lora")
                output.mkdir()
                kind = "student" if full else "adapter"
                rec = Recorder(output, {"run_id": kind, "max_wall_seconds": 100,
                    "checkpoint_reserve_seconds": 10, "parameterization": "full" if full else "lora",
                    "optimizer_placement": "cpu", "save_full_optimizer": full})
                rec.status[f"initial_{kind}_sha256"] = trainable_digest(model)
                self.batch(schedule, model, optimizer)
                rec.status.update(completed_rollout_batches=1, optimizer_steps=1)
                rec.log("rollout_batch_complete", batch=0)
                (output / "rollouts.jsonl").write_bytes(b'{"batch":0}\n')
                save_checkpoint(model, TinyTokenizer(), optimizer, schedule, rec, "batch-00001",
                                identity={"fixture": 1})
                (output / "checkpoints" / ".batch-00002.partial-orphan").mkdir()
                rec.log("torn_batch", batch=1)
                with (output / "rollouts.jsonl").open("ab") as stream:
                    stream.write(b'{"partial":')
                (output / "peer_contexts.jsonl").write_text("uncommitted")
                path, receipt = latest_boundary(output)
                state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=True, mmap=True)
                self.assertEqual(state["identity"], {"fixture": 1})
                self.assertEqual(state["status"]["optimizer_steps"], 1)
                self.assertEqual(receipt["log_offsets"], state["log_offsets"])

                schedule, model, optimizer = self.new_objects(full, 999)
                model.load_state_dict(torch.load(path / "weights.pt", weights_only=True))
                self.assertEqual(receipt[f"{kind}_sha256"], trainable_digest(model))
                self.assertEqual(state["parameter_layout"], parameter_layout(model))
                optimizer.load_state_dict(state["optimizer"])
                schedule.load_state_dict(state["schedule"])
                restore_rng(state["rng"])
                rollback_logs(output, state["log_offsets"])
                self.assertNotIn("torn_batch", (output / "training.jsonl").read_text())
                self.assertEqual((output / "rollouts.jsonl").read_bytes(), b'{"batch":0}\n')
                self.assertEqual((output / "peer_contexts.jsonl").stat().st_size, 0)
                self.assert_nested_equal(expected, self.batch(schedule, model, optimizer))
                self.assert_nested_equal(expected_weights, model.state_dict())
                self.assert_nested_equal(expected_optimizer, optimizer.state_dict())
                self.assertEqual(expected_schedule, schedule.state_dict())
                self.assert_nested_equal(expected_rng, capture_rng())

    def test_prune_only_after_next_checkpoint_commits(self):
        schedule, model, optimizer = self.new_objects(True, 4)
        rec = Recorder(self.root, {"run_id": "prune", "max_wall_seconds": 100,
            "checkpoint_reserve_seconds": 10, "parameterization": "full",
            "optimizer_placement": "cpu", "save_full_optimizer": True})
        rec.status["initial_student_sha256"] = trainable_digest(model)
        self.batch(schedule, model, optimizer)
        rec.status.update(completed_rollout_batches=1, optimizer_steps=1)
        save_checkpoint(model, TinyTokenizer(), optimizer, schedule, rec, "batch-00001",
                        identity={}, keep_last=1)
        first, _ = latest_boundary(self.root)
        rec.status.update(completed_rollout_batches=2, optimizer_steps=2)
        self.batch(schedule, model, optimizer)

        class BrokenTokenizer:
            def save_pretrained(self, output):
                raise OSError("simulated write error")

        with self.assertRaisesRegex(OSError, "write error"):
            save_checkpoint(model, BrokenTokenizer(), optimizer, schedule, rec, "batch-00002",
                            identity={}, keep_last=1)
        self.assertEqual(latest_boundary(self.root)[0], first)
        with ThreadPoolExecutor(max_workers=1) as executor:
            with (first.parent / ".prune.lock").open("a") as reader:
                fcntl.flock(reader, fcntl.LOCK_SH)
                task = executor.submit(save_checkpoint, model, TinyTokenizer(), optimizer, schedule, rec,
                                       "batch-00002", identity={}, keep_last=1)
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if '"event": "checkpoint_prune_wait"' in (self.root / "training.jsonl").read_text():
                        break
                    time.sleep(0.01)
                else:
                    self.fail("Trainer did not report waiting for the reader lock")
                self.assertTrue(first.exists(), "The backup reader's source must remain available")
                self.assertEqual(latest_boundary(self.root)[0].name, "batch-00002")
                self.assertFalse(task.done(), "Pruning must wait for the reader lock")
            task.result(timeout=5)
        self.assertFalse(first.exists())
        second, _ = latest_boundary(self.root)
        self.assertEqual(second.name, "batch-00002")
        (second / "training_state.pt").unlink()
        with self.assertRaisesRegex(ValueError, "exact resume"):
            latest_boundary(self.root)

    def test_partial_batch_is_not_an_exact_checkpoint(self):
        schedule, model, optimizer = self.new_objects(True, 5)
        rec = Recorder(self.root, {"run_id": "partial", "max_wall_seconds": 100,
            "checkpoint_reserve_seconds": 10, "parameterization": "full",
            "optimizer_placement": "cpu", "save_full_optimizer": True})
        rec.status["initial_student_sha256"] = trainable_digest(model)
        self.batch(schedule, model, optimizer)
        rec.status.update(optimizer_steps=1, partial_batch={"index": 0, "completed_minibatches": 1})
        save_checkpoint(model, TinyTokenizer(), optimizer, schedule, rec, "final", identity={})
        partial = self.root / "checkpoints" / "final"
        self.assertFalse(json.loads((partial / "checkpoint_receipt.json").read_text())["exact_resume"])
        self.assertFalse((partial / "training_state.pt").exists())
        with self.assertRaisesRegex(FileNotFoundError, "committed batch-boundary"):
            latest_boundary(self.root)

    def test_master_optimizer_rejects_incompatible_layout(self):
        _, model, optimizer = self.new_objects(True, 11)
        optimizer2 = MasterAdamW(reversed(list(model.parameters())), lr=0.02, placement="cpu",
                                 parameter_names=["linear.bias", "linear.weight"])
        with self.assertRaisesRegex(ValueError, "order"):
            optimizer2.load_state_dict(optimizer.state_dict())
        state = optimizer.state_dict()
        state["placement"] = "cuda"
        with self.assertRaisesRegex(ValueError, "placement"):
            optimizer.load_state_dict(state)

    def test_resume_identity_includes_model_train_and_scientific_config(self):
        model = self.root / "model"
        model.mkdir()
        (model / "weights").write_bytes(b"original")
        cfg = {"training": {"lr": 1, "checkpoint_every_batches": 1},
               "extensions": {"rollouts_per_prompt": 1},
               "models": {"student": str(model)}, "max_wall_seconds": 100}
        original = fingerprint(cfg, train_hash="original", versions={})
        cfg["max_wall_seconds"] = 200
        cfg["training"]["checkpoint_every_batches"] = 2
        self.assertEqual(original, fingerprint(cfg, train_hash="original", versions={}))
        self.assertNotEqual(original, fingerprint(cfg, train_hash="changed", versions={}))
        cfg["training"]["lr"] = 2
        self.assertNotEqual(original, fingerprint(cfg, train_hash="original", versions={}))
        cfg["training"]["lr"] = 1
        (model / "weights").write_bytes(b"changed")
        self.assertNotEqual(original, fingerprint(cfg, train_hash="original", versions={}))


if __name__ == "__main__":
    unittest.main()
