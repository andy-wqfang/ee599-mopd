"""CPU contracts for local vLLM profile; does not import vLLM or torch."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import vllm_dev_timing_3090 as cli, vllm_token_worker_3090 as local
from scripts import vllm_dev_timing as shared, vllm_token_worker as a100


def manifest(worker):
    plan = []
    for domain in worker.DOMAIN:
        batch = []
        for i in range(32):
            key = worker.object_hash([domain, i])
            ids = [30, 31, i]
            batch.append(dict(domain=domain, request_id=key, prompt_token_ids=ids,
                              prompt_token_ids_sha256=worker.object_hash(ids), seed=worker.request_seed(key)))
        plan.append(batch)
    protocol = dict(purpose=worker.PURPOSE, data_sha256=worker.PILOT_SHA,
                    engine=dict(name="vllm", version=worker.VERSION, settings=worker.SETTINGS),
                    sampling=worker.SAMPLING, stop_smoke=worker.STOP_SMOKE,
                    per_domain={k: list(v) for k, v in worker.DOMAIN.items()}, plan=plan, sources={})
    return dict(protocol=protocol, protocol_sha256=worker.object_hash(protocol))


class LocalVllmProfile(unittest.TestCase):
    def test_exact_request_parity_and_separate_hardware_hash(self):
        local_plan, a100_plan = manifest(local), manifest(a100)
        self.assertEqual(local.check_plan(local_plan), a100.check_plan(a100_plan))
        self.assertNotEqual(local_plan["protocol_sha256"], a100_plan["protocol_sha256"])
        self.assertEqual(local.SETTINGS["max_num_seqs"], 16)
        self.assertEqual(a100.SETTINGS["max_num_seqs"], 32)
        self.assertNotIn("enable_extensible_kv_cache", local.SETTINGS)
        with self.assertRaises(ValueError):
            local.check_plan(a100_plan)
        with self.assertRaises(ValueError):
            a100.check_plan(local_plan)

    def test_wrong_dtype_or_scheduler_is_rejected(self):
        engine = SimpleNamespace(collective_rpc=lambda method: [{"layer.0": SimpleNamespace(dtype="bf16")}])
        torch = SimpleNamespace(bfloat16="bf16")
        cache = SimpleNamespace(cache_dtype="bfloat16", enable_prefix_caching=False)
        config = SimpleNamespace(cache_config=cache, scheduler_config=SimpleNamespace(max_num_seqs=16))
        local.verify_resolved_settings(engine, config, torch)
        engine.collective_rpc = lambda method: [{"layer.0": SimpleNamespace(dtype="fp8")}]
        with self.assertRaisesRegex(RuntimeError, "BF16 cache tensors"):
            local.verify_resolved_settings(engine, config, torch)
        config.scheduler_config.max_num_seqs = 32
        with self.assertRaisesRegex(RuntimeError, "scheduler"):
            local.verify_resolved_settings(engine, config, torch)

    def test_host_profile_binding_is_scoped_and_hashed(self):
        original_worker = shared.worker
        def prepare(_args):
            self.assertIs(shared.worker, local)
            return manifest(local), [], None, None

        def fake_main():
            selected, *_ = shared.load_context(None)
            protocol = selected["protocol"]
            self.assertEqual(protocol["hardware"], local.HARDWARE)
            self.assertEqual(protocol["sources"]["a100_worker_helpers"], local.file_hash(a100.__file__))
            self.assertEqual(protocol["sources"]["local_driver"], local.file_hash(cli.__file__))
            self.assertEqual(selected["protocol_sha256"], local.object_hash(protocol))
            return 0

        with patch.object(shared, "load_context", prepare), patch.object(shared, "main", fake_main):
            self.assertEqual(cli.main(), 0)
            self.assertIs(shared.worker, original_worker)
            self.assertIs(shared.load_context, prepare)


if __name__ == "__main__":
    unittest.main()
