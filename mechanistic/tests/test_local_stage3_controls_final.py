"""CPU-only fixtures. All 901 final-shaped questions here are synthetic."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from host import local_stage3_controls_final as f


def synthetic():
    rows = []
    for (domain, question_set), n in f.reporter.FINAL_SPLITS.items():
        for index in range(n):
            rows.append({"id": f"synthetic-{question_set}-{index}", "domain": domain, "dataset": question_set,
                         "prompt": [{"role": "user", "content": "Synthetic nonstudy question"}]})
    tasks = f.hf.make_tasks(rows, 8)
    enc = {row["id"]: ([130, 42], "", "") for row in rows}
    plan = f.c.build_plan(tasks, enc)
    return rows, plan


class FinalGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.plan = synthetic()

    def test_exact_four_synthetic_benchmarks_901_1321_and_42(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in self.rows) + "\n")
            cases = f.reporter.read_inputs(path, f.hf.file_hash(path), "final")
        self.assertEqual(len(cases), 901)
        self.assertEqual(len(self.plan), 42)
        inventory = f.final_plan_geometry(self.plan)
        self.assertEqual(len(inventory), 1321)
        self.assertEqual(sum(domain == "math" for _, domain, _, _ in inventory.values()), 480)
        self.assertEqual(sum(domain == "if" for _, domain, _, _ in inventory.values()), 841)
        manifest = {"request_plan_sha256": f.hf.object_hash(self.plan)}
        self.assertEqual(f.c.validate_plan(self.plan, manifest), self.plan)

    def test_reject_duplicate_and_missing_draws_without_grading(self):
        mutated = [list(chunk) for chunk in self.plan]
        mutated[0][1] = mutated[0][0]
        with self.assertRaisesRegex(ValueError, "duplicates"):
            f.final_plan_geometry(mutated)
        mutated = [list(chunk) for chunk in self.plan]
        mutated[0][1] = mutated[0][1] | {"sample_index": 19}
        with self.assertRaisesRegex(ValueError, "901 questions"):
            f.final_plan_geometry(mutated)
        with self.assertRaisesRegex(ValueError, "42 exact chunks"):
            f.final_plan_geometry(self.plan[:-1])

    def test_total_synthetic_response_coverage_rejects_duplicates_and_checker_errors(self):
        expected = f.final_plan_geometry(self.plan)
        records = [dict(request_id=k, chunk_index=item[0], domain=item[1], row_sha256=item[2], sample_index=item[3],
                        request_status="resolved", attempt=1, verification={"status": "pass"}) for k, item in expected.items()]
        def stream(items):
            return io.StringIO("\n".join(map(json.dumps, items)))
        self.assertEqual(f.final_response_coverage(stream(records), expected), 1321)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            f.final_response_coverage(stream(records[:-1]), expected)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            f.final_response_coverage(stream([records[0], *records]), expected)
        with self.assertRaisesRegex(ValueError, "ungraded"):
            f.final_response_coverage(stream([records[0] | {"verification": {"status": "error"}}, *records[1:]]), expected)

    def test_only_clean_evaluator_interruption_is_resumable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = {"stage": "final"}
            protocol_sha = f.hf.object_hash(protocol)
            spec_sha = "a" * 64
            manifest = {"protocol": protocol, "candidate": "MixSFT", "comparison_protocol_sha256": protocol_sha,
                        "expected_runtime_sha256": "runtime", "frozen_final_spec_sha256": spec_sha,
                        "dev_spec_sha256": None, "request_plan_sha256": f.hf.object_hash(self.plan)}
            manifest_sha = f.hf.object_hash(manifest)
            f.raw.atomic(root / "manifest.json", manifest)
            f.raw.atomic(root / "request-plan.json", self.plan)
            inner = root / "interrupt-1.json"
            digest = f.x.write_pin(inner, {"type": "TimeoutExpired", "manifest_sha256": manifest_sha})
            state = {"phase": "interrupted", "receipt": inner.name, "receipt_sha256": digest, "manifest_sha256": manifest_sha}
            f.raw.atomic(root / "state.json", state)
            intent = {"spec": {"runtime_sha256": "runtime", "protocol_sha256": protocol_sha}}
            observed = f.verify_pause(root, "MixSFT", intent, spec_sha)
            self.assertEqual(observed["committed_requests"], 0)
            self.assertEqual(observed["phase_receipt_sha256"], digest)
            f.raw.atomic(root / "state.json", state | {"phase": "failed"})
            with self.assertRaisesRegex(ValueError, "did not record"):
                f.verify_pause(root, "MixSFT", intent, spec_sha)


class FreezeContracts(unittest.TestCase):
    def test_rule_retains_nine_and_only_adds_missing_selected_h2(self):
        nine = f.finalists(f.x.C101)
        self.assertEqual(len(nine), 9)
        self.assertEqual(set(nine), {*f.BASELINES, *f.STANDARD, "Arm-A", "Arm-B"})
        for candidate in f.EXTRA:
            ten = f.finalists(candidate)
            self.assertEqual(len(ten), 10)
            self.assertEqual(set(ten) - set(nine), {candidate})
            self.assertLess(ten.index(candidate), ten.index("Arm-A"))
        with self.assertRaisesRegex(ValueError, "Missing stabilized"):
            f.finalists(None)

    def test_custodian_identity_treats_scored_location_as_opaque(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "metadata.json"
            missing = directory / "never-opened-and-does-not-exist.jsonl"
            digest = f.x.write_pin(path, {"schema": "stage3-final-dataset-metadata-v1", "stage": "final",
                  "path": str(missing), "sha256": "1" * 64, "questions": 901, "responses": 1321,
                  "benchmark_questions": f.BENCH})
            with patch.object(f, "IDENTITY", path):
                self.assertEqual(f.dataset_manifest(digest)["path"], str(missing))
                with self.assertRaisesRegex(ValueError, "File hash changed"):
                    f.dataset_manifest("2" * 64)
            self.assertFalse(missing.exists())

    def test_protocol_preview_receives_digest_and_not_the_data_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            protocol = {"stage": "final", "data_sha256": "1" * 64}
            sha = f.hf.object_hash(protocol)
            unseen = directory / "must-not-pass-to-evaluator.jsonl"
            intent = {"spec": {"data": str(unseen), "data_sha256": "1" * 64, "protocol_sha256": sha}, "predicted_protocol": protocol}
            def cpu_command(args, log, cpu=False):
                self.assertTrue(cpu)
                self.assertIn("--protocol-preview", args)
                self.assertNotIn("--data", args)
                self.assertNotIn(str(unseen), args)
                log.write_text(json.dumps({"protocol": protocol, "protocol_sha256": sha}) + "\n")
            with patch.object(f, "FINAL", directory), patch.object(f, "check_intent", return_value=intent), \
                    patch.object(f.host, "run_tool", side_effect=cpu_command):
                f.run_preview("0" * 64)
            self.assertIs(f.c.read_json(directory / "protocol-preview.json")["opened_final_input"], False)

    def test_projected_budget_floor_grows_on_slow_development_and_stops_at_ceiling(self):
        measured = {"slowest_dev_chunk_tokens_per_s": {"math": 1000, "if": 1000}, "dev_overhead_seconds": 60,
                    "dev_grading_seconds": 10, "observed_raw_prompt_graded_bytes": 8e6, "dev_generated_tokens": 500000}
        fast = f.estimate(measured)
        self.assertEqual(fast["max_wall_per_invocation_seconds"], 10800)
        self.assertGreaterEqual(fast["durable_estimate_bytes"], f.GIB)
        slow = f.estimate(measured | {"slowest_dev_chunk_tokens_per_s": {"math": 400, "if": 300}})
        self.assertGreater(slow["max_wall_per_invocation_seconds"], fast["max_wall_per_invocation_seconds"])
        with self.assertRaisesRegex(ValueError, "exceeds 12 hours"):
            f.estimate(measured | {"slowest_dev_chunk_tokens_per_s": {"math": 10, "if": 10}})

    def test_model_and_cohort_clock_scope_include_every_external_phase(self):
        measured = {"slowest_dev_chunk_tokens_per_s": {"math": 800, "if": 800}, "dev_overhead_seconds": 60,
                    "dev_grading_seconds": 10, "observed_raw_prompt_graded_bytes": 8e6, "dev_generated_tokens": 500000}
        model = f.estimate(measured)
        phases = model["outside_evaluator_phase_limits_seconds"]
        self.assertEqual(phases["evaluator_watchdog_reserve"], 120)
        self.assertGreaterEqual(phases["prepare_only"], 1800)
        self.assertGreaterEqual(phases["backup_and_cleanup"], 1800)
        self.assertGreater(phases["restore_or_model_verification"], 0)
        self.assertEqual(model["primary_model_operational_bound_seconds"],
                         model["max_wall_per_invocation_seconds"] + sum(phases.values()))
        cohort = f.cohort_projection({"A": model, "B": model})
        self.assertGreater(cohort["primary_end_to_end_operational_bound_seconds"], 2 * model["primary_model_operational_bound_seconds"])
        self.assertEqual(cohort["cohort_outside_model_phase_limits_seconds"]["paired_reporter"], 3600)
        self.assertGreater(cohort["one_reviewed_continuation_additional_end_to_end_bound_seconds"],
                           cohort["one_reviewed_continuation_additional_evaluator_limit_seconds"])
        observed = {}
        with patch.dict(f.FINAL_LIMITS, authorization=.01):
            with self.assertRaisesRegex(TimeoutError, "exceeded"):
                with f.final_phase("authorization", observed):
                    time.sleep(.1)
        self.assertGreater(observed["authorization"], 0)

    def test_pause_stops_the_sequence_and_fresh_run_cannot_relaunch(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            names = ["MixSFT", "RL-Math"]
            intent = {"order": names, "projected_durable_bytes": f.GIB,
                      "model_projection": {name: {"durable_estimate_bytes": f.GIB} for name in names}}
            notice = {"status": "interrupted", "candidate": names[0], "pause_sha256": "c" * 64,
                      "pause_receipt": str(directory / "pause-1.json")}
            with patch.object(f, "FINAL", directory), patch.object(f, "authorized", return_value=intent), \
                    patch.object(f, "cohort_lock", contextlib.nullcontext), patch.object(f.host, "disk"), \
                    patch.object(f, "run_final_candidate", return_value=notice) as launch:
                self.assertEqual(f.run_final("intent", "freeze", "spec"), 2)
                state = f.c.read_json(directory / "progress.json")
                self.assertEqual(state["candidate"], "MixSFT")
                self.assertEqual(state["results"], {})
                with self.assertRaisesRegex(ValueError, "unreviewed restart"):
                    f.run_final("intent", "freeze", "spec")
            self.assertEqual(launch.call_count, 1)


class MatchedControl(unittest.TestCase):
    def test_all_allowed_trainable_scopes_preserve_recipe(self):
        for run in f.x.CELLS:
            path = f.x.CONFIG_ROOT / f"{run}.json"
            winner = f.resolve_config(f.c.read_json(path))
            for arm in f.ARMS:
                with self.subTest(run=run, arm=arm):
                    run_id = f.control_name(run, arm)
                    ctl = winner | {"arm": arm, "run_id": run_id, "output_dir": f"runs/{run_id}",
                                    "matched_arm_c": {"run_id": run, "config_sha256": "a" * 64}}
                    f.validate_control(winner, "a" * 64, ctl, arm)
                    mutant = ctl | {"training": ctl["training"] | {"lr": 1.0}}
                    with self.assertRaisesRegex(ValueError, "changed a non-routing"):
                        f.validate_control(winner, "a" * 64, mutant, arm)
                    mutant = ctl | {"matched_arm_c": {"run_id": run, "config_sha256": "b" * 64}}
                    with self.assertRaisesRegex(ValueError, "changed a non-routing"):
                        f.validate_control(winner, "a" * 64, mutant, arm)


class ContinuationCustody(unittest.TestCase):
    def test_exact_paused_pins_reject_changed_log_validation_custody_and_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = root / "evidence"
            evidence.mkdir()
            run = "fixture-A100"
            parent = root / f"ee599-stage3-{run}-fixture"
            model = parent / run / "checkpoints/final"
            model.mkdir(parents=True)
            weights = model / "toy.safetensors"
            weights.write_bytes(b"toy checkpoint")
            pack = evidence / "pack.json"
            pack_digest = f.x.write_pin(pack, {"checkpoint_relative_path": "checkpoints/final",
                    "reconstructed_files": {weights.name: {"bytes": weights.stat().st_size, "sha256": f.fixed(weights)}}})
            desc = {"kind": "full", "run": run, "pack": str(pack), "pack_sha256": pack_digest,
                    "archive": str(root / "durable-fixture.delta.gz"), "archive_sha256": "1" * 64}
            validation = evidence / "validation.json"
            vald = f.x.write_pin(validation, {"status": "complete"})
            target = {"validation_sha256": vald}
            log = evidence / "attempt-1.log"
            log.write_text("A bounded evaluator interruption\n")
            attempt = {"returncode": 2, "log_sha256": f.fixed(log)}
            custody = evidence / "scratch-custody.json"
            f.raw.atomic(custody, {"status": "validated_read_only", "scratch": str(parent), "model": str(model),
                                  "validation_sha256": vald, "archive": desc["archive"], "archive_sha256": desc["archive_sha256"]})
            tree = [parent, *parent.rglob("*")]
            for path in tree:
                path.chmod(0o500 if path.is_dir() else 0o400)
            artifact = {"model": {"path": str(model)}, "adapter": None}
            manifest = {"artifacts": artifact, "artifact_load_snapshot": {"model": f.c.load_snapshot(model), "adapter": None}}
            try:
                files = f.snapshot_pause_files(evidence, target, (parent, model, validation), log, attempt)
                pause = {"paused_files": files, "attempt": attempt}
                with patch.object(f, "RESTORE_ROOT", root):
                    observed = f.verify_continuation_files(evidence, desc, target, manifest, pause)
                    self.assertEqual(observed, (model, (parent, model, validation)))
                    for path in (log, validation, custody):
                        saved = path.read_bytes()
                        path.chmod(0o600)
                        path.write_bytes(saved + b" ")
                        with self.subTest(path=path), self.assertRaisesRegex(ValueError, "File hash changed"):
                            f.verify_continuation_files(evidence, desc, target, manifest, pause)
                        path.write_bytes(saved)
                    different = root / "different"
                    different.mkdir()
                    coherent_wrong = {"artifacts": {"model": {"path": str(different)}, "adapter": None},
                                      "artifact_load_snapshot": {"model": f.c.load_snapshot(different), "adapter": None}}
                    with self.assertRaisesRegex(ValueError, "exact manifest artifact path"):
                        f.verify_continuation_files(evidence, desc, target, coherent_wrong, pause)
            finally:
                for path in tree:
                    path.chmod(0o700 if path.is_dir() else 0o600)


class FinalPublication(unittest.TestCase):
    def scenario(self, missing_when):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["Selected-C", "Arm-A", "Arm-B"]
            spec = {"protocol_sha256": "protocol", "runtime_sha256": "runtime",
                    "candidates": {n: {"evaluation": str(root / "results" / n)} for n in names}}
            spec_sha = f.x.write_pin(root / "frozen-spec.json", spec)
            fingerprint = {name: {"request_plan_sha256": "plan", "manifest_sha256": name, "responses_sha256": "response"}
                           for name in names}
            intent = {"order": names, "selection_winner": names[0], "projected_durable_bytes": f.GIB,
                      "source_pins": {"fixture": True}, "model_projection": {name: {"durable_estimate_bytes": f.GIB} for name in names},
                      "spec": spec, "descriptions": {n: {"kind": "baseline", "model": str(root / n)} for n in names}}
            calls = []
            earliest = root / "custody" / names[0] / "evaluation.tar.gz"

            def run_candidate(context, frozen_sha, name, prev, continuation):
                evidence = root / "custody" / name
                evidence.mkdir(parents=True)
                archive = evidence / "evaluation.tar.gz"
                archive.write_bytes(b"synthetic verified backup")
                digest = f.x.write_pin(evidence / "complete.json", {"candidate": name, "status": "complete_verified_final_candidate",
                    "evaluation": fingerprint[name], "attempts": [{"returncode": 0}], "archive_sha256": f.fixed(archive),
                    "cleanup_sha256": None, "frozen_spec_sha256": frozen_sha})
                if name == names[-1] and missing_when == "before-report":
                    earliest.unlink()
                return {"status": "complete", "complete_sha256": digest, "request_plan_sha256": "plan"}

            def reporter(args, log, cpu, timeout):
                calls.append("reporter")
                pending = Path(args[args.index("--output") + 1])
                self.assertTrue(pending.name.startswith("."))
                f.raw.atomic(pending, {"stage": "final", "spec_sha256": spec_sha, "runtime_sha256": "runtime",
                    "comparison_protocol_sha256": "protocol", "results": fingerprint, "dev_rank_by_domain_mean": None,
                    "strata": f.BENCH, "paired": [{"candidate": names[0], "reference": arm,
                         "difference": {"math": {}, "if": {}, "domain_mean": {}}} for arm in names[1:]]})
                if missing_when == "during-report":
                    earliest.unlink()

            with patch.object(f, "FINAL", root), patch.object(f, "authorized", return_value=intent), \
                    patch.object(f, "cohort_lock", contextlib.nullcontext), patch.object(f.host, "disk"), \
                    patch.object(f, "run_final_candidate", side_effect=run_candidate), \
                    patch.object(f, "final_completed", side_effect=lambda output, name, *_: fingerprint[name]), \
                    patch.object(f, "verify_model_files"), patch.object(f.x, "r3_plan"), \
                    patch.object(f, "dependency_pins", return_value=intent["source_pins"]), patch.object(f.host, "run_tool", side_effect=reporter):
                if missing_when:
                    with self.assertRaises(FileNotFoundError):
                        f.run_final("intent", "freeze", spec_sha)
                    self.assertFalse((root / "paired-final-report.json").exists())
                    self.assertFalse((root / "complete.json").exists())
                    self.assertEqual(f.c.read_json(root / "progress.json")["status"], "failed_manual_review_no_retry")
                else:
                    self.assertEqual(f.run_final("intent", "freeze", spec_sha), 0)
                    self.assertTrue((root / "paired-final-report.json").is_file())
                    final = f.c.read_json(root / "complete.json")
                    self.assertEqual(f.c.read_json(root / "progress.json"), final | {"completion_sha256": f.fixed(root / "complete.json")})
                    self.assertGreater(final["active_wrapper_wall_seconds"], 0)
            return calls

    def test_missing_earlier_archive_blocks_before_report_and_again_before_publication(self):
        self.assertEqual(self.scenario("before-report"), [])
        self.assertEqual(self.scenario("during-report"), ["reporter"])

    def test_complete_roster_has_terminal_progress_and_wall_record(self):
        self.assertEqual(self.scenario(None), ["reporter"])


if __name__ == "__main__":
    unittest.main()
