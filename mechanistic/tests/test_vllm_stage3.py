"""Stage 3 contract tests using only synthetic records and token streams."""
import copy
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import backup_vllm_stage3 as archive, evaluate_vllm_stage3 as execute, report_results as report, vllm_stage3_contract as c

hf, raw = c.hf, c.raw
SHA = "a" * 64


def make_rows(stage):
    shapes = report.FINAL_SPLITS if stage == "final" else {("math", "math_dev"): 128, ("if", "if_dev"): 128}
    rows = {}
    for (domain, dataset), n in shapes.items():
        for i in range(n):
            key = f"{dataset}:{i}"
            evaluator = ("math_verify" if domain == "math" else "ifbench" if "ifbench" in dataset else "ifeval")
            rows[key] = dict(id=key, domain=domain, dataset=dataset, evaluator=evaluator,
                             metadata={"instruction_id_list": ["synthetic"], "kwargs": [{}]} if domain == "if" else {},
                             prompt=[{"role": "user", "content": key}])
    return rows


def protocol(stage, data_sha):
    p = c.decoder_fields(stage)
    return p | dict(data_sha256=data_sha, compiler_sha256=SHA, tokenizer_identity={}, scorer_identity={},
                    tokenizer_vocab_sha256=SHA, chat_template_sha256=SHA, sources=execute.source_hashes(),
                    evaluation_code_sha256=execute.source_hashes()["orchestrator"],
                    verifier_code_sha256=execute.source_hashes()["grader"])


def runtime():
    return dict(engine_profile=c.PROFILE, gpu="NVIDIA GeForce RTX 3090", capability=[8, 6], gpu_total_bytes=24*2**30,
                cuda="13.0", packages={"vllm": c.local.VERSION, "torch": c.local.TORCH_VERSION},
                compiler_sha256=SHA, resolved_stop_token_ids=[raw.EOS], driver="test", gpu_uuid="gpu-test",
                python="synthetic", executable="synthetic", install_receipt_sha256=SHA,
                torch_record_sha256=SHA, vllm_record_sha256=SHA, environment=c.COMMON_ENV,
                chat_template_sha256=SHA, tokenizer_vocab_sha256=SHA)


class Tokenizer:
    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens is False
        return "".join({raw.EOS: "<eos>", 1: "1", 2: "2"}[token] for token in tokens)


class Verifier:
    def verify(self, row, text):
        good = text.endswith("1")
        is_if = row["domain"] == "if"
        result = dict(status="pass" if good else "fail", score=int(good), evaluator=row["evaluator"],
                      constraint_results=[good] if is_if else [],
                      details={"think_format_ok": True, "content_ok": good} if is_if else None)
        return SimpleNamespace(to_dict=lambda: result)


def make_manifest(directory, p, rows, name="baseline", freeze=None, prompt_offset=1):
    tasks = hf.make_tasks(list(rows.values()), p["math_samples_per_prompt"])
    plan = c.build_plan(tasks, {key: ([128000, i + prompt_offset], "<think>\n</think>", "<think>\n</think>") for i, key in enumerate(rows)})
    files = {"config.json": {"bytes": 12, "sha256": SHA}, "model.safetensors": {"bytes": 40, "sha256": SHA}}
    m = dict(schema_version=1, protocol=p, comparison_protocol_sha256=hf.object_hash(p),
             artifacts={"model": {"files": files}, "model_content_sha256": hf.object_hash(files), "adapter": None,
                        "evaluated_adapter_policy": None},
             request_plan_sha256=hf.object_hash(plan), frozen_final_spec_sha256=freeze, candidate=name,
             expected_runtime_sha256=hf.object_hash(runtime()) if freeze else None)
    if directory is not None:
        raw.atomic(directory / "manifest.json", m)
        raw.atomic(directory / "request-plan.json", plan)
        raw.atomic(directory / "runtime.json", runtime())
    return m, tasks, plan


def write_chunks(directory, manifest, plan, count=None):
    mhash, rhash = hf.object_hash(manifest), hf.object_hash(runtime())
    proof = directory / "evidence-1.json"
    raw.atomic(proof, dict(manifest_sha256=mhash, runtime_sha256=rhash, resolved_kv_dtype="torch.bfloat16",
               max_num_seqs=16, native_adapter=False, effective_stop_token_ids=[raw.EOS], smoke_prompt_token_ids=c.SMOKE_IDS,
               smoke_rows=[{"ids": [token], "engine_finish": "stop" if finish == "eos" else "length",
                            "engine_stop": token if finish == "eos" else None} for token, cap, finish in raw.STOP_SMOKE]))
    for i, batch in enumerate(plan[:count]):
        rows = [dict(request_id=r["request_id"], seed=r["seed"], prompt_token_ids_sha256=r["prompt_token_ids_sha256"],
                     generated_token_ids=[1 if r["sample_index"] == 0 else 2, raw.EOS], engine_request_id=str(j),
                     engine_finish_reason="stop", engine_stop_reason=raw.EOS, finish_reason="eos")
                for j, r in enumerate(batch)]
        content = dict(index=i, rows=rows, generation_seconds=1.0, manifest_sha256=mhash, runtime_sha256=rhash,
                       evidence={"name": proof.name, "sha256": hf.file_hash(proof)})
        raw.atomic(raw.chunk_path(directory, i), {"content": content, "content_sha256": hf.object_hash(content)})


class Stage3Vllm(unittest.TestCase):
    def test_complete_synthetic_901_with_all_draws_and_final_freeze(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            rows = make_rows("final")
            self.assertEqual(len(rows), 901)
            data = root / "synthetic.jsonl"
            data.write_text("".join(json.dumps(row) + "\n" for row in rows.values()))
            p = protocol("final", hf.file_hash(data))
            dummy, _, _ = make_manifest(None, p, rows)
            candidates = {name: {"kind": "baseline", "evaluation": name,
                            "model_files": dummy["artifacts"]["model"]["files"]} for name in ("one", "two")}
            spec = dict(stage="final", data=data.name, data_sha256=p["data_sha256"], candidates=candidates,
                        protocol_sha256=hf.object_hash(p), runtime_sha256=hf.object_hash(runtime()),
                        engine_profile=c.PROFILE, bootstrap_draws=10)
            spec_path = root / "synthetic-spec.json"
            raw.atomic(spec_path, spec)
            freeze = hf.file_hash(spec_path)
            for name in candidates:
                directory = root / name
                directory.mkdir()
                m, tasks, plan = make_manifest(directory, p, rows, name, freeze)
                self.assertEqual(len(tasks), 1321)
                self.assertEqual(len(plan), 42)
                write_chunks(directory, m, plan)
                self.assertEqual(execute.grade(directory, m, plan, tasks, Tokenizer(), Verifier()), "complete")
                raw.atomic(directory / "state.json", {"phase": "complete", "manifest_sha256": hf.object_hash(m)})
            result = report.build_report(spec_path, freeze)
            self.assertEqual(result["results"]["one"]["domains"]["math"]["responses"], 480)
            self.assertEqual(result["results"]["one"]["domains"]["math"]["accuracy"], .125)
            self.assertEqual(result["results"]["two"]["domains"]["if"]["responses"], 841)
            target = root / "one-evaluation.tar.gz"
            self.assertEqual(archive.backup(root / "one", target), hf.file_hash(target))
            with tarfile.open(target, "r:gz") as packaged:
                inventory = json.load(packaged.extractfile("backup-inventory.json"))["inventory"]
                self.assertTrue({"manifest.json", "request-plan.json", "runtime.json", "summary.json", "responses.jsonl",
                                 "state.json", "evidence-1.json", "raw-chunk-41.json"} <= inventory.keys())
                self.assertNotIn(data.name, inventory)
            directory = root / "two"
            changed, tasks, plan = make_manifest(directory, p, rows, "two", freeze, prompt_offset=2)
            write_chunks(directory, changed, plan)
            execute.grade(directory, changed, plan, tasks, Tokenizer(), Verifier())
            raw.atomic(directory / "state.json", {"phase": "complete", "manifest_sha256": hf.object_hash(changed)})
            with self.assertRaisesRegex(ValueError, "differing vLLM request plans"):
                report.build_report(spec_path, freeze)

    def test_adversarial_identity_and_coverage_rejections(self):
        rows = make_rows("dev")
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            p = protocol("dev", SHA)
            m, tasks, plan = make_manifest(directory, p, rows)
            write_chunks(directory, m, plan, count=2)
            self.assertEqual(len(list(c.committed(directory, m, runtime(), plan))), 2)
            with self.assertRaisesRegex(ValueError, "Missing committed"):
                list(c.committed(directory, m, runtime(), plan, complete=True))
            bad_engine = copy.deepcopy(p)
            bad_engine["engine"]["version"] = "0.34.0"
            with self.assertRaisesRegex(ValueError, "decoder freeze"):
                c.validate_protocol(bad_engine, "dev", SHA)
            impostor = runtime() | {"driver": "changed"}
            with self.assertRaisesRegex(ValueError, "Invalid committed chunk"):
                list(c.committed(directory, m, impostor, plan))
            for modified in (m | {"artifacts": m["artifacts"] | {"adapter": {"files": {}}}},
                             m | {"protocol": p | {"sources": p["sources"] | {"worker": "b" * 64}}}):
                with self.assertRaisesRegex(ValueError, "Invalid committed chunk"):
                    list(c.committed(directory, modified, runtime(), plan))
            bad_plan = copy.deepcopy(plan)
            bad_plan[0][1] = bad_plan[0][0]
            with self.assertRaisesRegex(ValueError, "duplicate"):
                c.validate_plan(bad_plan, m | {"request_plan_sha256": hf.object_hash(bad_plan)}, tasks)
            raw.chunk_path(directory, 0).unlink()
            with self.assertRaisesRegex(ValueError, "noncontiguous"):
                list(c.committed(directory, m, runtime(), plan))

    def test_only_recorded_timeout_restarts(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            p, rows = protocol("dev", SHA), make_rows("dev")
            m, tasks, plan = make_manifest(None, p, rows)
            args = SimpleNamespace(stage="dev", frozen_final_spec=None, frozen_final_spec_sha256=None, candidate=None,
                                   protocol_preview=False, prepare_only=False, grade_only=False, resume=False,
                                   output=directory, max_wall_seconds=30)
            def run_then_timeout(*_):
                raw.atomic(directory / "runtime.json", runtime())
                write_chunks(directory, m, plan, count=1)
                raise subprocess.TimeoutExpired("fixture", 30)
            with patch.object(execute, "prepare_protocol", return_value=(p, Tokenizer(), Verifier())), \
                 patch.object(execute, "prepare", return_value=(m, tasks, plan)), \
                 patch.object(execute, "frozen_authorization", return_value=(None, None)):
                with patch.object(execute, "run_worker", side_effect=run_then_timeout):
                    self.assertEqual(execute.execute(args), 2)
                state = c.read_json(directory / "state.json")
                self.assertEqual(state["phase"], "interrupted")
                self.assertTrue((directory / state["receipt"]).is_file())
                args.resume = True
                def resume(*_):
                    self.assertEqual(len(list(c.committed(directory, m, runtime(), plan))), 1)
                    write_chunks(directory, m, plan)
                with patch.object(execute, "run_worker", side_effect=resume):
                    self.assertEqual(execute.execute(args), 0)
                raw.atomic(directory / "state.json", state | {"phase": "failed"})
                with self.assertRaisesRegex(ValueError, "No bounded"):
                    execute.execute(args)

    def test_final_authorization_refuses_before_scored_data_access(self):
        args = SimpleNamespace(stage="final", frozen_final_spec=None, frozen_final_spec_sha256=None,
                               dev_spec=None, dev_spec_sha256=None)
        with self.assertRaisesRegex(ValueError, "external frozen"):
            execute.frozen_authorization(args, protocol("final", SHA))

    def test_malformed_inactive_candidate_and_duplicate_outputs_rejected_without_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "must-not-open.jsonl"
            p = protocol("final", SHA)
            m, _, _ = make_manifest(None, p, make_rows("dev"))
            baseline = dict(kind="baseline", evaluation="one", model_files=m["artifacts"]["model"]["files"])
            spec = dict(stage="final", engine_profile=c.PROFILE, data=data.name, data_sha256=SHA,
                        protocol_sha256=hf.object_hash(p), runtime_sha256=hf.object_hash(runtime()),
                        candidates={"one": baseline, "two": baseline | {"kind": "full", "evaluation": "two"}})
            path = root / "frozen.json"
            args = SimpleNamespace(stage="final", frozen_final_spec=path, dev_spec=None, dev_spec_sha256=None,
                        data=data, data_sha256=SHA, output=root / "one", candidate="one")
            for bad, error in ((spec, "trained finalist schema"), (spec | {"candidates": {"one": baseline,
                               "two": baseline | {"evaluation": "./one"}}}, "Duplicate or unsafe")):
                raw.atomic(path, bad)
                args.frozen_final_spec_sha256 = hf.file_hash(path)
                with self.assertRaisesRegex(ValueError, error):
                    execute.frozen_authorization(args, p)
                with self.assertRaisesRegex(ValueError, error):
                    report.build_report(path, args.frozen_final_spec_sha256)

    def test_canonical_dev_gate_precedes_file_open(self):
        args = SimpleNamespace(stage="dev", frozen_final_spec=None, frozen_final_spec_sha256=None,
                               data=Path("/does-not-exist"), data_sha256=c.DEV_SHA)
        with self.assertRaisesRegex(ValueError, "canonical dev"):
            execute.frozen_authorization(args, protocol("dev", c.DEV_SHA))

    def test_validate_inactive_archived_lora_without_restored_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sig = {"bytes": 1, "sha256": SHA}
            model_files = {"config.json": sig, "model.safetensors": sig, "tokenizer.json": sig}
            adapter_files = {"adapter_config.json": sig, "adapter_model.safetensors": sig}
            base = {"files": model_files, "revision": "pinned"}
            run_files = {"status.json": SHA, "resolved_config.json": SHA}
            proof = dict(format=1, run_id="trained", parameterization="lora", purpose="weights-only evaluation backup",
                         exact_resume_supported=False, base=base, checkpoint_relative_path="checkpoints/final",
                         checkpoint_identity={"completed_rollout_batches": 8, "optimizer_steps": 32, "adapter_sha256": SHA},
                         run_metadata_sha256=run_files, reconstructed_files=adapter_files | {"checkpoint_receipt.json": sig},
                         archive={"name": "not-restored.tar.gz", "bytes": 200, "sha256": SHA}, codec="tar+gzip")
            raw.atomic(root / "pack.json", proof)
            pack_sha = hf.file_hash(root / "pack.json")
            validation = dict(schema_version=2, status="complete", parameterization="lora", run_id="trained",
                seed=29, completed_rollout_batches=8, optimizer_steps=32, partial_batch=None,
                frozen_config_sha256=SHA, parameter_identity={"adapter_sha256": SHA}, checkpoint_files=adapter_files,
                base_identity=base, training_data_sha256=SHA, runtime={}, archive_receipt_sha256=pack_sha,
                schedule={"trajectories_per_batch": 32, "ordered_trajectories": 256},
                probe={"questions": 32, "boundaries": 9, "dev_sha256": SHA}, checkpoint_label="final",
                checkpoint_receipt_sha256=SHA, run_file_sha256=run_files)
            raw.atomic(root / "valid.json", validation)
            active = {"kind": "baseline", "evaluation": "one", "model_files": model_files}
            inactive = dict(kind="lora", evaluation="two", run_id="trained", validation="valid.json",
                validation_sha256=hf.file_hash(root / "valid.json"), frozen_config_sha256=SHA, model_files=model_files,
                archive_receipt="pack.json", archive_receipt_sha256=pack_sha)
            spec = dict(stage="final", engine_profile=c.PROFILE, data="unopened.jsonl", data_sha256=SHA,
                        protocol_sha256=SHA, runtime_sha256=SHA, candidates={"one": active, "two": inactive})
            report.validate_vllm_final_roster(spec, root)
            candidate_sha = report.vllm_dev_candidate_sha(inactive)
            self.assertEqual(candidate_sha, report.vllm_dev_candidate_sha(inactive | {"evaluation": "relocated"}))
            offspec = copy.deepcopy(model_files)
            offspec["config.json"] = {"bytes": 1, "sha256": "b" * 64}
            spec["candidates"]["two"] = inactive | {"model_files": offspec}
            with self.assertRaisesRegex(ValueError, "config/tokenizer"):
                report.validate_vllm_final_roster(spec, root)

    def test_unpinned_safetensors_and_shard_map_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("config.json", "model.safetensors"):
                (root / name).write_bytes(b"x")
            observed = hf.artifact_identity(root)
            c.validate_checkpoint_layout(observed, "full")
            (root / "old.safetensors").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "unpinned"):
                c.validate_checkpoint_layout(observed, "full")
            (root / "old.safetensors").unlink()
            (root / "model.safetensors").unlink()
            names = [f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)]
            for name in names:
                (root / name).write_bytes(b"x")
            raw.atomic(root / "model.safetensors.index.json", {"weight_map": {"a": names[0], "b": names[1]}})
            observed = hf.artifact_identity(root)
            c.validate_checkpoint_layout(observed, "full")
            raw.atomic(root / "model.safetensors.index.json", {"weight_map": {"a": names[0], "b": "unlisted"}})
            with self.assertRaisesRegex(ValueError, "index"):
                c.validate_checkpoint_layout(observed, "full")

    def test_graph_production_requires_exact_r2_runtime_replay_and_zero_preemptions(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            p = protocol("dev", SHA) | c.decoder_fields("dev", c.GRAPH_PROFILE)
            c.validate_protocol(p, "dev", SHA)
            dev = runtime() | {"engine_profile": c.GRAPH_PROFILE, "environment": c.engine_environment(c.GRAPH_PROFILE)}
            c.validate_runtime(dev, p)
            with self.assertRaisesRegex(ValueError, "runtime identity"):
                c.validate_runtime(runtime(), p)
            with self.assertRaisesRegex(ValueError, "decoder freeze"):
                bad = copy.deepcopy(p)
                bad["engine"]["settings"]["compilation_config"]["cudagraph_capture_sizes"] = [1, 2]
                c.validate_protocol(bad, "dev", SHA)
            manifest, tasks, plan = make_manifest(directory, p, make_rows("dev"))
            write_chunks(directory, manifest, plan, count=1)
            mhash, rhash = hf.object_hash(manifest), hf.object_hash(dev)
            evidence = directory / "evidence-1.json"
            proof = c.read_json(evidence)
            proof.update(runtime_sha256=rhash, graph_startup={"graph_config": c.graph.reference.GRAPH_CONFIG,
                         "captured": 5, "cache_capacity_tokens": 211040, "hook": c.graph.HOOK})
            raw.atomic(evidence, proof)
            path = raw.chunk_path(directory, 0)
            content = c.read_json(path)["content"]
            content.update(manifest_sha256=mhash, runtime_sha256=rhash, preemptions=0,
                           evidence={"name": evidence.name, "sha256": hf.file_hash(evidence)},
                           graph_replay={"hook": c.graph.HOOK, "full_replays": 16, "replay_sizes": {"8": 16}})
            def commit():
                raw.atomic(path, {"content": content, "content_sha256": hf.object_hash(content)})
            commit()
            self.assertEqual(len(list(c.committed(directory, manifest, dev, plan))), 1)
            content["graph_replay"]["full_replays"] = 0
            commit()
            with self.assertRaisesRegex(ValueError, "actual v2 FULL"):
                list(c.committed(directory, manifest, dev, plan))
            content["graph_replay"]["full_replays"] = 16
            content["preemptions"] = 1
            commit()
            with self.assertRaisesRegex(ValueError, "zero-preemption"):
                list(c.committed(directory, manifest, dev, plan))

    def test_model_fingerprint_detects_scratch_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            file = path / "model.safetensors"
            file.write_bytes(b"original")
            artifacts = {"model": {"path": str(path)}, "adapter": None}
            snapshot = {"model": c.load_snapshot(path), "adapter": None}
            c.verify_load_snapshot(artifacts, snapshot)
            staged = path / "replacement.tmp"
            staged.write_bytes(b"replaced")
            staged.replace(file)
            with self.assertRaisesRegex(ValueError, "between validation and model load"):
                c.verify_load_snapshot(artifacts, snapshot)



if __name__ == "__main__":
    unittest.main()
