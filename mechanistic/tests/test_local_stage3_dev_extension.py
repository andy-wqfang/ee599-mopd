"""Local CPU fixtures for the separately released Graph R2 development follow-ups."""
import contextlib
import hashlib
import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

from host import local_stage3_dev_extension as x


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def fake_report(grades, legacy=False, pending=()):
    rows = {name: {} for name in ("MixSFT", *x.TEACHERS) if name not in pending}
    for run, (math, following, fmt) in grades.items():
        name = x.LEGACY.get(run, run) if legacy else run
        rows[name] = {"domains": {"math": {"questions": 128, "responses": 128, "correct_responses": math},
                                  "if": {"questions": 128, "responses": 128, "correct_responses": following,
                                         "think_format_ok": {"n": 128, "count": fmt}}}}
    return {"stage": "dev", "results": rows}


class SelectionTests(unittest.TestCase):
    def test_exact_gate_both_ties_and_optional_baselines(self):
        low, refresh, control, high, frozen, lora = x.RANK_ORDER
        grades = {low: (71, 59, 120), refresh: (64, 66, 120), control: (66, 64, 127),
                  high: (125, 125, 119), frozen: (65, 64, 128), lora: (64, 64, 128)}
        result = x.select(fake_report(grades, pending=x.TEACHERS), pending=x.TEACHERS)
        self.assertEqual(result["winner"], refresh)
        self.assertEqual(result["eligible_rank_order"][:3], [refresh, control, low])
        self.assertEqual(result["pending_teacher_baselines"], list(x.TEACHERS))
        self.assertFalse(result["complete_nine_model_comparison"])
        self.assertEqual([r["run_id"] for r in result["candidates"]], list(x.RANK_ORDER))
        self.assertFalse(result["candidates"][3]["eligible"])
        complete = x.select(fake_report(grades, legacy=True), legacy=True)
        self.assertEqual(complete["winner"], refresh)
        self.assertTrue(complete["complete_nine_model_comparison"])

    def test_no_eligible_result_and_missing_required_cell(self):
        grades = dict.fromkeys(x.RANK_ORDER, (128, 128, 119))
        result = x.select(fake_report(grades))
        self.assertIsNone(result["winner"])
        self.assertEqual(result["outcome"], "no stabilized candidate under the prespecified rule")
        del grades[x.C101]
        with self.assertRaisesRegex(ValueError, "exact six"):
            x.select(fake_report(grades))
        with self.assertRaisesRegex(ValueError, "Only the two"):
            x.select(fake_report(grades), pending=(x.C101,))

    def test_full_report_and_six_candidate_selection_have_distinct_pins(self):
        scientific = dict.fromkeys(x.CELLS, "a" * 64)
        with self.assertRaisesRegex(ValueError, "RL-Math"):
            x.report_cohort("b" * 64, None, scientific, False)
        with self.assertRaisesRegex(ValueError, x.C101):
            x.report_cohort("b" * 64, None, {k: v for k, v in scientific.items() if k != x.C101},
                            True, selection_only=True)
        with patch.object(x, "r3_plan", side_effect=RuntimeError("complete pin inventory accepted")):
            with self.assertRaisesRegex(RuntimeError, "accepted"):
                x.report_cohort("b" * 64, None, scientific, True, selection_only=True)
            with self.assertRaisesRegex(RuntimeError, "accepted"):
                x.report_cohort("b" * 64, None, scientific | dict.fromkeys(x.TEACHERS, "d" * 64), False)
            with self.assertRaisesRegex(RuntimeError, "accepted"):
                x.report_cohort("b" * 64, "c" * 64, {k: v for k, v in scientific.items() if k not in x.LEGACY}, False)


class ArchiveTests(unittest.TestCase):
    @staticmethod
    def archive(path, entries):
        with tarfile.open(path, "w:gz") as stream:
            for name, payload, kind in entries:
                info = tarfile.TarInfo(name)
                info.type = kind
                info.size = len(payload)
                stream.addfile(info, io.BytesIO(payload))

    def test_lo_ra_restore_exact_flat_bounded_payload(self):
        inputs = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"synthetic weight bytes" * 10000}
        inventory = {name: {"bytes": len(data), "sha256": sha(data)} for name, data in inputs.items()}
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            source = directory / "small.tar.gz"
            self.archive(source, [(n, d, tarfile.REGTYPE) for n, d in inputs.items()])
            target = directory / "new"
            x.extract_lora(source, target, inventory)
            self.assertEqual({p.name: p.read_bytes() for p in target.iterdir()}, inputs)
            with self.assertRaises(FileExistsError):
                x.extract_lora(source, target, inventory)

    def test_adapter_rejects_link_traversal_duplicate_trailer_and_bad_digest(self):
        data = b"{}"
        inventory = {"adapter_config.json": {"bytes": 2, "sha256": sha(data)}}
        cases = (("link", [("adapter_config.json", data, tarfile.SYMTYPE)], "Unsafe"),
                 ("path", [("../adapter_config.json", data, tarfile.REGTYPE)], "Unsafe"),
                 ("duplicate", [("adapter_config.json", data, tarfile.REGTYPE)] * 2, "trailing"),
                 ("digest", [("adapter_config.json", b"[]", tarfile.REGTYPE)], "digest"))
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for name, entries, message in cases:
                with self.subTest(name=name):
                    source = directory / (name + ".tar.gz")
                    self.archive(source, entries)
                    with self.assertRaisesRegex(ValueError, message):
                        x.extract_lora(source, directory / name, inventory)
            self.assertFalse((directory / "adapter_config.json").exists())


class DispatchTests(unittest.TestCase):
    def test_proof_only_context_adds_both_hashes_and_refuses_running_old_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            source = stage / "spec.json"
            proof = {"launch_plan_sha256": x.R3_SHA, "sealed_inputs": False, "cohort_gate_sha256": "gate",
                     "runtime_sha256": "runtime", "protocol_sha256": "protocol"}
            proof_sha = x.write_pin(stage / "proof-completion.json", proof)
            initial = {"stage": "dev", "candidates": {"MixSFT": {}, "RL-Math": {}, "RL-IF": {}}}
            plan = {"dev_spec": str(source), "dev_spec_sha256": x.write_pin(source, initial)}
            with patch.multiple(x, R3=stage, check_graph_gate=Mock(return_value="gate"), verify_queue_baseline=Mock()):
                found, spec = x.r3_context(plan, proof_sha, None)
                self.assertEqual(found, proof)
                self.assertEqual(spec, initial | {"runtime_sha256": "runtime", "protocol_sha256": "protocol"})
                (stage / "run-queue-started.json").touch()
                with self.assertRaisesRegex(ValueError, "queue started"):
                    x.r3_context(plan, proof_sha, None)

    def test_separate_baseline_cpu_prepare_one_matches_and_forwards_inherited_fd(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            evidence = stage / "RL-Math"
            evidence.mkdir()
            result = evidence / "result"
            proof = dict(runtime_sha256="r", protocol_sha256="p", request_plan_sha256="q")
            cohort = {"stage": "dev", "candidates": {"RL-Math": {"kind": "baseline", "model_files": {}}}}
            release = {"source": {"run": "RL-Math", "kind": "baseline", "model": str(stage / "model")}}
            argv = ["fake-evaluator"]
            protocol = {"fake": "protocol"}
            proof["protocol_sha256"] = x.hf.object_hash(protocol)
            calls = []

            def tool(command, log, cpu=False, timeout=None):
                self.assertTrue(cpu)
                calls.append(command)
                if command[-1] == "--prepare-only":
                    result.mkdir()
                    x.raw.atomic(result / "manifest.json", {"protocol": protocol,
                        "comparison_protocol_sha256": proof["protocol_sha256"], "request_plan_sha256": "q",
                        "expected_runtime_sha256": "r", "candidate": "RL-Math", "artifacts": {},
                        "dev_spec_sha256": x.checked_file(evidence / "dev-spec.json")})
                else:
                    (evidence / "evaluation.tar.gz").write_bytes(b"verified fixture")

            worker = Mock(return_value={"returncode": 0, "sigterm_requested": False})
            with patch.dict(os.environ, TMUX="fixture"), patch.multiple(x, R3=stage,
                        lease=lambda: contextlib.nullcontext(42), r3_plan=Mock(return_value={}),
                        r3_context=Mock(return_value=(proof, cohort)), verify_release=Mock(return_value=(evidence, release)),
                        verify_sources=Mock(), command=Mock(return_value=argv), run_tool=tool, invoke=worker,
                        completed=Mock(return_value=proof), disk=Mock()), patch.object(x.c, "validate_protocol"), \
                        patch.object(x.signal, "signal"):
                x.run_candidate("RL-Math", "release", "proof", None)
                worker.assert_called_once_with(argv + ["--resume"], evidence / "run.log", result, x.WALL, gpu_fd=42)
                self.assertEqual(calls[0], argv + ["--prepare-only"])
                receipt = x.c.read_json(evidence / "complete.json")
                self.assertEqual(receipt["status"], x.COMPLETE)
                self.assertIsNone(receipt["scratch_cleanup_sha256"])
                self.assertIsNone(receipt["r3_queue_sha256"])
                with self.assertRaisesRegex(ValueError, "Existing development output"):
                    x.run_candidate("RL-Math", "release", "proof", None)
                self.assertEqual(worker.call_count, 1)


if __name__ == "__main__":
    unittest.main()
