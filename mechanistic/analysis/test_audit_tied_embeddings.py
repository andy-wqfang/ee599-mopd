"""Synthetic-only tests for the standalone tied embedding audit."""
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import audit_tied_embeddings as audit


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def identity(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class AuditTests(unittest.TestCase):
    def fixture(self, *, frozen=False, changed=False, shape_mismatch=False, bad_alias=False, sharded=False):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name)
        base, checkpoint = root / "base", root / "checkpoint"
        base.mkdir()
        checkpoint.mkdir()
        shape = (128013, 3)
        model = {"tie_word_embeddings": True, "model_type": "smollm3", "vocab_size": shape[0], "hidden_size": shape[1]}
        for directory in (base, checkpoint):
            write_json(directory / "config.json", model)
        embedding = torch.ones(shape, dtype=torch.bfloat16)
        embedding[198, 1] = 0.0
        output_alias = embedding.clone()
        if bad_alias:
            output_alias[7, 0] = 3.0
        save_file({audit.ALIASES[0]: embedding, audit.ALIASES[1]: output_alias}, base / "model.safetensors")
        updated = embedding.clone()
        if changed:
            updated[128002, 0] = 2.0
            updated[198, 1] = -0.0
        if shape_mismatch:
            updated = updated[:-1].contiguous()
        if sharded:
            first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
            key = "model.norm.weight"
            save_file({audit.ALIASES[0]: updated}, checkpoint / first)
            save_file({key: torch.ones(3, dtype=torch.bfloat16)}, checkpoint / second)
            write_json(checkpoint / audit.INDEX, {"weight_map": {audit.ALIASES[0]: first, key: second}})
        else:
            save_file({audit.ALIASES[0]: updated}, checkpoint / "model.safetensors")
        student = {"repo_id": "synthetic/st-model", "revision": "synthetic-v1",
                   "metadata": {"config.json": identity(base / "config.json")},
                   "weights": {"model.safetensors": identity(base / "model.safetensors")}}
        lock = root / "model-lock.json"
        write_json(lock, {"student": student})
        lock_sha = identity(lock)["sha256"]
        revision = student["revision"]
        metadata = root / "resolved_config.json"
        run_id = "synthetic-full"
        write_json(metadata, {"freeze_embeddings": frozen, "run_id": run_id, "parameterization": "full",
                              "model_revisions": {"student": revision}})
        terminal = {"checkpoint_format": 1, "student_sha256": "a" * 64,
                    "completed_rollout_batches": 8, "optimizer_steps": 32}
        write_json(checkpoint / "checkpoint_receipt.json", {"run_id": run_id, "partial_batch": None, **terminal})
        pack = root / "final-eval-archive.json"
        write_json(pack, {"format": 1, "run_id": run_id, "parameterization": "full",
                          "codec": "MOPD-checkpoint-delta-v1+gzip", "checkpoint_identity": terminal,
                          "base": {"revision": revision, "repo_id": student["repo_id"], "model_lock_sha256": lock_sha,
                                   "files": student["weights"] | student["metadata"]},
                          "reconstructed_files": {file.name: identity(file) for file in checkpoint.iterdir()},
                          "run_metadata_sha256": {"resolved_config.json": identity(metadata)["sha256"]}})
        lock_patch = patch.multiple(audit, MODEL_LOCK=lock, MODEL_LOCK_SHA256=lock_sha)
        lock_patch.start()
        self.addCleanup(lock_patch.stop)
        return base, checkpoint, pack, identity(pack)["sha256"], metadata

    def test_reports_bitwise_and_relative_updates(self):
        result = audit.audit(*self.fixture(changed=True, sharded=True), chunk_rows=2048)
        whole = result["whole_matrix"]
        self.assertEqual(result["outcome"], "descriptive_only")
        self.assertEqual(whole["bitwise_changed_elements"], 2)
        self.assertEqual(whole["changed_element_fraction"], 2 / (128013 * 3))
        self.assertEqual(whole["update_l2"], 1)
        self.assertAlmostEqual(whole["relative_update_l2"], 1 / math.sqrt(128013 * 3 - 1))
        self.assertEqual(result["token_rows"]["128002"]["bitwise_changed_elements"], 1)
        self.assertEqual(result["token_rows"]["198"]["bitwise_changed_elements"], 1)
        self.assertEqual(result["token_rows"]["198"]["update_l2"], 0)
        self.assertEqual(result["token_rows"]["128012"]["bitwise_changed_elements"], 0)
        self.assertEqual(set(result["base_serialized_names"]), set(audit.ALIASES))

    def test_frozen_match(self):
        report = audit.audit(*self.fixture(frozen=True), chunk_rows=2048)
        self.assertEqual(report["outcome"], "frozen_exact_match")
        self.assertTrue(report["whole_matrix"]["bitwise_equal"])

    def test_frozen_mismatch_has_failure_exit_and_report(self):
        base, checkpoint, pack, sha, resolved = self.fixture(frozen=True, changed=True)
        output = checkpoint.parent / "audit.json"
        args = ["--base", str(base), "--checkpoint", str(checkpoint), "--pack-receipt", str(pack),
                "--pack-receipt-sha256", sha, "--resolved-config", str(resolved), "--output-json", str(output),
                "--chunk-rows", "2048"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(audit.main(args), 2)
        self.assertEqual(json.loads(output.read_text())["outcome"], "frozen_matrix_violation")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(audit.main(args), 1)

    def test_wrong_independent_receipt_digest_fails_before_comparison(self):
        base, checkpoint, pack, _, resolved = self.fixture()
        with patch.object(audit, "compare") as compare, self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            audit.audit(base, checkpoint, pack, "0" * 64, resolved)
        compare.assert_not_called()

    def test_shorter_tied_matrix_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Wrong tied tensor shape"):
            audit.audit(*self.fixture(shape_mismatch=True), chunk_rows=2048)

    def test_disagreeing_tied_aliases_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Base duplicate tied tensors disagree bitwise"):
            audit.audit(*self.fixture(bad_alias=True), chunk_rows=2048)

    def test_config_and_weight_mutations_are_rejected(self):
        base, checkpoint, pack, sha, resolved = self.fixture()
        original = resolved.read_bytes()
        resolved.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            audit.audit(base, checkpoint, pack, sha, resolved)
        resolved.write_bytes(original)
        with (checkpoint / "model.safetensors").open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"\x00")
        with self.assertRaisesRegex(ValueError, "Verified file identity mismatch"):
            audit.audit(base, checkpoint, pack, sha, resolved)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
