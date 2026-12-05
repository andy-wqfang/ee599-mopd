"""Synthetic-only training identity and reporting checks; no benchmark assets."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.evaluate_domains import artifact_identity, file_hash, make_tasks, object_hash, planned_batches
from scripts.report_results import build_report, cluster_strata, interval, paired_scores
from scripts.train import resolve_config
from scripts.validate_run import check_inventory, validate_run
from src.trainer import PromptSchedule, expand_rollout_rows
from safetensors.numpy import save_file
import numpy as np


def dump(path, obj):
    path.write_text(json.dumps(obj) + "\n", encoding="utf-8")


def dump_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def write_checkpoint(root, kind):
    root.mkdir(parents=True)
    subtype = "model" if kind == "full" else "adapter_model"
    save_file({"tiny.weight": np.array([1, 2], dtype=np.float32)}, root / f"{subtype}.safetensors")
    dump(root / ("config.json" if kind == "full" else "adapter_config.json"), {})


class TrainingValidationTests(unittest.TestCase):
    def setup_case(self, root, kind):
        raw = {"run_id": f"{kind}-fixture", "output_dir": f"runs/{kind}-fixture",
               "train_jsonl": "data/train.jsonl", "arm": "C", "seed": 29,
               "max_rollout_batches": 1, "max_wall_seconds": 300, "parameterization": kind,
               "model_revisions": {"student": "a" * 40}}
        config = resolve_config(raw)
        cfg, train, run = root / "config.json", root / "train.jsonl", root / "run"
        dump(cfg, raw)
        training = [{"id": f"{d}-{i}", "domain": d, "prompt": [{"role": "user", "content": f"{d}-{i}"}]}
                    for d in ("math", "if") for i in range(4)]
        dump_rows(train, training)
        checkpoint = run / "checkpoints" / ("final" if kind == "full" else "batch-00001")
        write_checkpoint(checkpoint, kind)
        dump(run / "resolved_config.json", config)
        subtype = "student" if kind == "full" else "adapter"
        updates = config["optimizer_updates_per_rollout"]
        boundary = {"run_id": config["run_id"], "optimizer_steps": updates,
                    "completed_rollout_batches": 1, "partial_batch": None}
        checkpoint_receipt = {**boundary, f"{subtype}_sha256": "a" * 64, "checkpoint_format": "fixture"}
        dump(checkpoint / "checkpoint_receipt.json", checkpoint_receipt)
        dump(run / "status.json", {**boundary, "status": "complete", "parameterization": kind,
            "generated_tokens": 8, "teacher_scored_tokens": 8, "optimizer_tokens": 8,
            "train_file_sha256": file_hash(train), "teacher_by_prompt_domain": {"math": "math_teacher", "if": "if_teacher"},
            "hardware": {"gpu": "fixture", "memory_gib": 40}, "versions": {
                **dict.fromkeys(("torch", "transformers", "peft", "accelerate", "cuda"), "fixture"), "hip": None},
            "freeze_embeddings": False, "optimizer_placement": config["optimizer_placement"], "attention_backend": config["attention_backend"],
            "allocator_backend": "native", "allocator_environment": {},
            "trainable_parameters": 3_075_098_624 if kind == "full" else 30_228_480,
            "optimizer": "AdamW with FP32 master weights and moments, BF16 working weights and gradients",
            "latest_checkpoint": f'/content/work/{raw["output_dir"]}/checkpoints/{checkpoint.name}',
            f"initial_{subtype}_sha256": "b" * 64, f"final_{subtype}_sha256": "a" * 64, f"{subtype}_changed": True})
        selected = expand_rollout_rows(PromptSchedule(train, 29).next_batch(8), 1, 0)
        rollouts = [{"batch": 0, "domain": row["domain"], "id": row["id"], "group_id": row["_group_id"],
                     "rollout_id": row["_rollout_id"], "prompt": row["prompt"],
                     "teacher": row["domain"] + "_teacher", "response_tokens": 1, "prompt_tokens": 5,
                     "termination": "eos", "generated_token_ids": [3]}
                    for domain in ("math", "if") for row in selected if row["domain"] == domain]
        dump_rows(run / "rollouts.jsonl", rollouts)
        events = [{"event": "rollout_batch_start", "batch": 0, "rollout_seed": 1000032,
                   "rollouts_per_prompt": 1, "trajectory_batch_size": 8}]
        events.extend({"event": "rollout", **row} for row in rollouts)
        events.extend({"event": "phase", "phase": "teacher_candidate_scores", "domain": r["domain"],
                       "teacher": r["teacher"], "success": True, "tokens": 1, "context_tokens": 6}
                      for r in sorted(rollouts, key=lambda row: row["teacher"]))
        for i, (m, f) in enumerate(zip(rollouts[:4], rollouts[4:], strict=True)):
            events.append({"event": "optimizer_step", "optimizer_step": i + 1, "batch": 0, "step_in_batch": i + 1,
                           "loss": .01, "gradient_norm": .1, "gradient_clipped": False, "learning_rate": 1e-5,
                           "valid_tokens": 2, "samples": [{**r, "loss": .005} for r in (m, f)]})
        events.append({"event": "rollout_batch_complete", "batch": 0, "optimizer_steps": 4,
                       "generated_tokens": 8, "termination_counts": {"eos": 8}})
        dump_rows(run / "training.jsonl", [{**event, "run_id": config["run_id"]} for event in events])
        archive_receipt = root / "final-eval-archive.json"
        dump(archive_receipt, {"format": 1, "run_id": config["run_id"], "parameterization": kind,
                               "base": {"revision": "a" * 40},
                               "checkpoint_relative_path": checkpoint.relative_to(run).as_posix(),
                               "checkpoint_identity": {k: checkpoint_receipt[k] for k in
                                    ("checkpoint_format", "optimizer_steps", "completed_rollout_batches", f"{subtype}_sha256")},
                               "run_metadata_sha256": {k: file_hash(run / k) for k in ("resolved_config.json", "status.json")},
                               "reconstructed_files": {f.name: {"sha256": file_hash(f), "bytes": f.stat().st_size}
                                                       for f in checkpoint.iterdir()}})
        return checkpoint, (run, cfg, file_hash(cfg), file_hash(train), train, archive_receipt, file_hash(archive_receipt))

    def test_full_and_adapter_receipts_and_inventory(self):
        for kind, dig in [("full", "student_sha256"), ("lora", "adapter_sha256")]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                checkpoint, args = self.setup_case(Path(tmp), kind)
                expected = artifact_identity(checkpoint, adapter=kind == "lora")["files"]
                done = validate_run(*args)
                self.assertEqual(done["parameter_identity"], {dig: "a" * 64})
                self.assertEqual(done["checkpoint_files"], expected)

    def test_missing_weights_wrong_digest_and_incomplete_optimizer(self):
        for failure in ("missing", "other_digest", "steps", "bad shard", "substituted tensor", "wrong routing", "wrong schedule", "substituted logs"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                checkpoint, args = self.setup_case(Path(tmp), "full")
                if failure == "missing":
                    (checkpoint / "model.safetensors").unlink()
                elif failure == "other_digest":
                    file = checkpoint / "checkpoint_receipt.json"
                    receipt = json.loads(file.read_text())
                    receipt["student_sha256"] = "c" * 64
                    dump(file, receipt)
                elif failure == "steps":
                    dump_rows(args[0] / "training.jsonl", [{"event": "rollout_batch_complete", "batch": 0}])
                elif failure == "substituted tensor":
                    save_file({"tiny.weight": np.array([3, 4], dtype=np.float32)}, checkpoint / "model.safetensors")
                elif failure == "substituted logs":
                    path = args[0] / "training.jsonl"
                    path.write_text(path.read_text().replace('"run_id": "full-fixture"', '"run_id": "same-seed-different-run"'))
                elif failure in {"wrong routing", "wrong schedule"}:
                    rows = [json.loads(line) for line in (args[0] / "rollouts.jsonl").read_text().splitlines()]
                    if failure == "wrong routing":
                        rows[0]["teacher"] = "if_teacher"
                    else:
                        rows[0], rows[1] = rows[1], rows[0]
                    dump_rows(args[0] / "rollouts.jsonl", rows)
                else:
                    (checkpoint / "model.safetensors").rename(checkpoint / "model-00001-of-00002.safetensors")
                with self.assertRaises(ValueError):
                    validate_run(*args)

    def test_fixed_probe_checks_real_producer_shape_and_coverage(self):
        from scripts.validate_run import check_probe, read_rows
        from src.fixed_probe import CONTROLS, KL_DEFINITION, PREFIX, select_rows

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, args = self.setup_case(root, "full")
            run, _, _, _, train, *_ = args
            dev = root / "probe-dev.jsonl"
            dump_rows(dev, [{"id": f"probe-{domain}-{i}", "domain": domain,
                             "prompt": [{"role": "user", "content": f"dev-{domain}-{i}"}]}
                            for domain in ("math", "if") for i in range(16)])
            chosen = select_rows(dev, read_rows(train), 29)
            mapping = {"math": "math_teacher", "if": "if_teacher"}
            config = {"fixed_probe": {"seed": 29}, "max_rollout_batches": 1}
            dump(run / "fixed_probe_manifest.json", {"dev_sha256": file_hash(dev), "sampling_seed": 29,
                "prefix_token_ids": PREFIX, "control_token_ids": CONTROLS, "kl_definition": KL_DEFINITION,
                "teacher_mapping": mapping,
                "rows": [{"id": r["id"], "domain": r["domain"], "input_tokens": 5, "input_ids_sha256": "a" * 64}
                         for r in chosen]})
            metrics = dict.fromkeys(("teacher_top16_kl_nats", "teacher_top16_plus_tail_kl_nats", "log_p_think_close",
                                     "log_p_okay", "log_p_im_end", "teacher_top16_mass", "student_mass_on_teacher_top16"), .2)
            values = [{"id": r["id"], "domain": r["domain"], "teacher": mapping[r["domain"]], **metrics}
                      for r in chosen]
            events = [{"event": "fixed_position2_probe", "batch": i, "rows": values,
                       "domains": {d: {"teacher": mapping[d], "n": 16, **metrics} for d in mapping}}
                      for i in (-1, 0)]
            result = check_probe(run, config, train, events, mapping, dev, file_hash(dev))
            self.assertEqual((result["questions"], result["boundaries"]), (32, 2))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                check_probe(run, config, train, events[:-1], mapping, dev, file_hash(dev))
            events[-1]["domains"]["if"]["log_p_okay"] += 1
            with self.assertRaisesRegex(ValueError, "domain means"):
                check_probe(run, config, train, events, mapping, dev, file_hash(dev))

    def test_shards_need_index_and_have_exact_cardinality(self):
        record = {"bytes": 1, "sha256": "a" * 64}
        file_names = ("config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
        files = dict.fromkeys(file_names, record)
        with self.assertRaisesRegex(ValueError, "Missing index"):
            check_inventory(files, "full")
        files["model.safetensors.index.json"] = record
        self.assertEqual(len(check_inventory(files, "full")), 2)


class ReportTests(unittest.TestCase):
    def make_eval(self, root, name, model, adapter, rows, data_sha, good):
        directory = root / name
        directory.mkdir()
        protocol = {"data_sha256": data_sha, "math_samples_per_prompt": 1,
                    "if_samples_per_prompt": 1, "math_max_new_tokens": 8192, "if_max_new_tokens": 1024,
                    "seed": 1701, "batch_sizes": {"math": 4, "if": 4}, "max_prompt_tokens": 2048,
                    "math_temperature": .6, "if_temperature": 1., "top_k": 20, "top_p": .95,
                    "enable_thinking": True, "thinking_prefix_policy": "test", "evaluation_code_sha256": "a" * 64,
                    "verifier_code_sha256": "b" * 64, "tokenizer_identity": {}, "scorer_identity": {},
                    "stop_token_ids": [3], "attention_backend_policy": "auto", "allocator_environment": {},
                    "checker_input": "fixture", "resume_policy": "fixture"}
        manifest = {"schema_version": 1, "protocol": protocol, "comparison_protocol_sha256": object_hash(protocol),
                    "artifacts": {"model": artifact_identity(model),
                                  "adapter": artifact_identity(adapter, True) if adapter else None}}
        mhash = object_hash(manifest)
        dump(directory / "manifest.json", manifest)
        dump(directory / "runtime.json", {"gpu": "synthetic GPU", "cuda": "0", "hip": None,
             "versions": dict.fromkeys(["torch", "transformers", "peft"], "fake"),
             "allowed_sdpa_backends": None, "resolved_stop_token_ids": [3], "pad_token_id": 0,
             "tokenizer_vocab_sha256": "a" * 64, "chat_template_sha256": "b" * 64})
        items = []
        tasks = make_tasks(rows, 1)
        batch_info = {task["request_id"]: (seed, [item["request_id"] for item in batch])
                      for batch, seed in planned_batches(tasks, protocol["batch_sizes"], 1701) for task in batch}
        for task in tasks:
            row = task["row"]
            domain = row["domain"]
            prefix = "<think>\n</think>" if good else "<think>\n"
            verdict = {"status": "pass" if good else "fail", "score": int(good),
                       "evaluator": "math_verify" if domain == "math" else "nemotron_if",
                       "details": None, "constraint_results": []}
            if domain == "if":
                verdict.update({"details": {"content_ok": good, "think_format_ok": good}, "constraint_results": [good]})
            items.append({**{k: task[k] for k in ("request_id", "row_sha256", "sample_index")},
                          "manifest_sha256": mhash, "attempt": 1, "id": row["id"], "domain": domain,
                          "prompt": row["prompt"], "request_status": "resolved", "verification": verdict,
                          "batch_seed": batch_info[task["request_id"]][0],
                          "batch_request_ids": batch_info[task["request_id"]][1],
                          "prompt_token_ids_sha256": "a" * 64, "checker_prefix": "",
                          "response_without_terminal_eos": prefix,
                          "finish_reason": "eos", "generated_tokens": 1, "generated_token_ids": [3],
                          "max_new_tokens": protocol[f"{domain}_max_new_tokens"], "checker_response": prefix})
        dump_rows(directory / "responses.jsonl", items)
        counts = {f"{d}/{e}": {"expected_responses": 128, "resolved_responses": 128, "scored_responses": 128,
                              "missing_responses": 0, "unscored_responses": 0, "correct_responses": 128 if good else 0}
                  for d, e in (("math", "math_verify"), ("if", "nemotron_if"))}
        dump(directory / "summary.json", {"manifest_sha256": mhash, "status": "complete",
             "expected_responses": 256, "resolved_responses": 256, "datasets": counts})
        return directory, items

    def create_roster(self, root):
        data = root / "dev.jsonl"
        rows = [{"id": f"{domain}-{i}", "domain": domain,
                 "evaluator": "math_verify" if domain == "math" else "nemotron_if",
                 "metadata": {"instruction_id_list": ["x"], "kwargs": [{}]} if domain == "if" else {},
                 "prompt": [{"role": "user", "content": f"{domain} question {i}"}]}
                for domain in ("math", "if") for i in range(128)]
        dump_rows(data, rows)
        model, adapter = root / "full", root / "adapter"
        write_checkpoint(model, "full")
        write_checkpoint(adapter, "lora")
        files = artifact_identity(model)["files"]
        directories = {}
        spec = {"stage": "dev", "data": data.name, "data_sha256": file_hash(data), "bootstrap_draws": 30,
                "candidates": {}}
        for kind in ("full", "lora"):
            path = root / f"{kind}-validation.json"
            is_full = kind == "full"
            receipt = {"schema_version": 2, "completed_rollout_batches": 8, "optimizer_steps": 32, "partial_batch": None,
                       "schedule": {"trajectories_per_batch": 32, "ordered_trajectories": 256}, "seed": 29,
                       "probe": {"questions": 32, "boundaries": 9, "dev_sha256": "a" * 64}, "archive_receipt_sha256": "a" * 64,
                       "frozen_config_sha256": "a" * 64,
                       "runtime": {"fixture": True}, "training_data_sha256": "b" * 64,
                       "base_identity": {"files": files}, "status": "complete", "run_id": f"{kind}-run", "parameterization": kind,
                       "parameter_identity": {"student_sha256" if is_full else "adapter_sha256": "b" * 64},
                       "checkpoint_files": files if is_full else artifact_identity(adapter, True)["files"]}
            dump(path, receipt)
            directories[kind] = self.make_eval(root, f"{kind}-eval", model, None if is_full else adapter,
                                                rows, file_hash(data), is_full)
            expected = {"kind": kind, "run_id": f"{kind}-run", "evaluation": f"{kind}-eval",
                        "validation": path.name, "validation_sha256": file_hash(path), "frozen_config_sha256": "a" * 64}
            if not is_full:
                expected["model_files"] = files
            spec["candidates"][kind] = expected
        spec_path = root / "spec.json"
        dump(spec_path, spec)
        return spec_path, directories

    def test_dev_report_has_paired_scores_and_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec, _ = self.create_roster(Path(tmp))
            result = build_report(spec)
        self.assertEqual(result["dev_rank_by_domain_mean"], ["full", "lora"])
        self.assertEqual(result["results"]["full"]["domains"]["if"]["content_ok"], {"n": 128, "count": 128, "rate": 1})
        self.assertEqual(result["results"]["lora"]["domains"]["if"]["unclosed_think"]["count"], 128)
        self.assertEqual(result["paired"][0]["difference"]["domain_mean"], {"estimate": 1, "ci95": [1, 1]})

    def test_missing_corrupt_and_wrong_checkpoint_bytes_fail_closed(self):
        for failure in ("missing response", "malformed response", "full weight substitution", "wrong grader", "invented constraints"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                spec, dirs = self.create_roster(Path(tmp))
                path, items = dirs["full"]
                if failure == "missing response":
                    dump_rows(path / "responses.jsonl", items[:-1])
                elif failure == "malformed response":
                    items[-1]["verification"]["details"]["think_format_ok"] = False
                    dump_rows(path / "responses.jsonl", items)
                elif failure in {"wrong grader", "invented constraints"}:
                    if failure == "wrong grader":
                        items[-1]["verification"]["evaluator"] = "ifbench"
                    else:
                        items[-1]["verification"]["constraint_results"] = [True, True, True]
                    dump_rows(path / "responses.jsonl", items)
                else:
                    manifest_path = path / "manifest.json"
                    m = json.loads(manifest_path.read_text())
                    m["artifacts"]["model"]["files"]["model.safetensors"]["sha256"] = "d" * 64
                    dump(manifest_path, m)
                with self.assertRaises(ValueError):
                    build_report(spec)

    def test_two_batch_resource_pilot_is_ineligible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec, _ = self.create_roster(root)
            receipt = root / "full-validation.json"
            payload = json.loads(receipt.read_text())
            payload.update(completed_rollout_batches=2, optimizer_steps=8)
            dump(receipt, payload)
            revised = json.loads(spec.read_text())
            revised["candidates"]["full"]["validation_sha256"] = file_hash(receipt)
            dump(spec, revised)
            with self.assertRaisesRegex(ValueError, "eight-batch"):
                build_report(spec)

    def test_final_benchmark_equal_weights_not_if_pool(self):
        rows, scores = {}, {}
        for domain, benchmark, n, score in (("math", "aime24", 30, .125), ("math", "aime25", 30, .125),
                                            ("if", "ifeval", 541, 1), ("if", "ifbench", 300, 0)):
            for i in range(n):
                key = f"{benchmark}-{i}"
                rows[key] = {"domain": domain, "dataset": benchmark, "prompt": [key]}
                scores[key] = score
        exact, boot, _ = paired_scores(rows, {"candidate": scores}, 20, 7, "final")
        self.assertEqual(exact["if"], [.5])
        self.assertEqual(exact["domain_mean"], [.3125])
        self.assertEqual(interval(exact["domain_mean"][0], boot["domain_mean"][0])["ci95"], [.3125, .3125])

    def test_final_refuses_to_read_input_without_frozen_spec_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = Path(tmp) / "spec.json"
            dump(spec, {"stage": "final", "data": "missing-file", "data_sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "externally frozen"):
                build_report(spec)

    def test_clustered_math_mean_and_pairing(self):
        rows = {key: {"domain": domain, "prompt": [prompt], "dataset": name}
                for key, domain, prompt, name in (("a", "math", "a", "m"), ("a-duplicate", "math", "a", "m"),
                                                  ("b", "math", "b", "m"), ("c", "if", "c", "i"))}
        # a=one of eight correct, a-duplicate=three of eight, and b=all eight.
        # The cluster of length two is never split during resampling.
        mean8 = {"a": 1 / 8, "a-duplicate": 3 / 8, "b": 1, "c": 1}
        exact, boot, sizes = paired_scores(rows, {"x": mean8, "y": mean8.copy()}, 100, 4)
        self.assertEqual(sizes["math/m"], {"questions": 3, "clusters": 2})
        self.assertAlmostEqual(exact["math"][0], .5)
        self.assertEqual(set(boot["math"][0]), {.25, .5, 1.0})
        self.assertEqual(interval(0, (x - y for x, y in zip(*boot["domain_mean"])))["ci95"], [0, 0])
        invalid = deepcopy(rows)
        invalid["a-duplicate"]["dataset"] = "separate"
        with self.assertRaisesRegex(ValueError, "spans benchmark"):
            cluster_strata(invalid)


if __name__ == "__main__":
    unittest.main()
