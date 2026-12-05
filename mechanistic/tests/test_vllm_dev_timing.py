"""CPU-only contract tests for the optional development timing pilot."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts import vllm_dev_timing as pilot, vllm_token_worker as worker


class PilotContract(unittest.TestCase):
    def plan(self):
        plan = []
        for domain in worker.DOMAIN:
            batch = []
            for i in range(32):
                ids = [23, 512, i]
                key = worker.object_hash([domain, i])
                batch.append(dict(domain=domain, request_id=key, prompt_token_ids=ids,
                                  prompt_token_ids_sha256=worker.object_hash(ids), seed=worker.request_seed(key)))
            plan.append(batch)
        protocol = dict(purpose=worker.PURPOSE, data_sha256=worker.PILOT_SHA,
                        engine=dict(name="vllm", version=worker.VERSION, settings=worker.SETTINGS),
                        sampling=worker.SAMPLING, stop_smoke=worker.STOP_SMOKE,
                        per_domain={k: list(v) for k, v in worker.DOMAIN.items()}, plan=plan)
        return dict(protocol=protocol, protocol_sha256=worker.object_hash(protocol))

    def test_pinned_dev_bytes_and_plan(self):
        self.assertEqual(worker.file_hash(pilot.DATA), worker.PILOT_SHA)
        good = self.plan()
        self.assertEqual([len(b) for b in worker.check_plan(good)], [32, 32])
        for change in ("seed", "data_sha256", "duplicate", "prompt", "cap"):
            with self.subTest(change=change):
                manifest = copy.deepcopy(good)
                proto = manifest["protocol"]
                if change == "seed":
                    proto["plan"][0][0]["seed"] = 1
                elif change == "data_sha256":
                    proto["data_sha256"] = "0" * 64
                elif change == "duplicate":
                    proto["plan"][0][1] = proto["plan"][0][0]
                elif change == "prompt":
                    proto["plan"][0][0]["prompt_token_ids"][0] = 999
                else:
                    proto["per_domain"]["math"][0] = 8191
                manifest["protocol_sha256"] = worker.object_hash(proto)
                with self.assertRaises(ValueError):
                    worker.check_plan(manifest)

    def test_raw_stop_semantics(self):
        self.assertEqual(worker.stop_classification([worker.EOS], 2, "stop", worker.EOS), "eos")
        self.assertEqual(worker.stop_classification([worker.EOS], 1, "stop", None), "eos")
        self.assertEqual(worker.stop_classification([128002], 1, "length", None), "token_cap")
        self.assertEqual(worker.stop_classification([128002], 2, "stop", worker.EOS), "engine_disagrees")
        self.assertEqual(worker.stop_classification([worker.EOS, 3], 2, "length", None), "engine_disagrees")
        with self.assertRaises(ValueError):
            worker.stop_classification([], 1, "stop", worker.EOS)

    def test_completion_echo_and_lora(self):
        request = self.plan()["protocol"]["plan"][0][0]
        completion = SimpleNamespace()
        result = SimpleNamespace(prompt_token_ids=request["prompt_token_ids"], finished=True,
                                 outputs=[completion], lora_request=SimpleNamespace(lora_int_id=1))
        self.assertIs(worker.checked_completion(request, result, True), completion)
        result.lora_request = None
        with self.assertRaises(ValueError):
            worker.checked_completion(request, result, True)
        result.prompt_token_ids = [12]
        with self.assertRaises(ValueError):
            worker.checked_completion(request, result, False)

    def test_commit_replay_coverage_and_identity(self):
        manifest = self.plan()
        batch = manifest["protocol"]["plan"][0]
        manifest_id, runtime_id = worker.object_hash(manifest), "1" * 64
        rows = [dict(request_id=r["request_id"], seed=r["seed"], prompt_token_ids_sha256=r["prompt_token_ids_sha256"],
                     generated_token_ids=[worker.EOS], engine_finish_reason="stop",
                     engine_stop_reason=worker.EOS, finish_reason="eos") for r in batch]
        chunk = dict(index=0, rows=rows, manifest_sha256=manifest_id, runtime_sha256=runtime_id)
        with TemporaryDirectory() as root:
            path = worker.chunk_path(Path(root), 0)
            def write():
                worker.atomic(path, dict(content=chunk, content_sha256=worker.object_hash(chunk)))
            write()
            (Path(root) / (path.name + ".interrupted.tmp")).write_text('{"partial":')
            self.assertEqual(worker.checked_chunk(path, 0, batch, manifest_id, runtime_id), chunk)
            with self.assertRaises(ValueError):
                worker.checked_chunk(path, 0, batch, manifest_id, "2" * 64)
            rows[0] = rows[1]
            write()
            with self.assertRaises(ValueError):
                worker.checked_chunk(path, 0, batch, manifest_id, runtime_id)


if __name__ == "__main__":
    unittest.main()
