"""CPU-only tests for the fixed-dev next-token effect comparison."""
import copy
import unittest

from scripts import check_vllm_lora_sanity as sanity


class LoRASanity(unittest.TestCase):
    def fixture(self):
        plan = {"top_k": 3, "contexts": [{"context_id": "context", "domain": "math"}]}
        def entry(values):
            pairs = sorted(values.items(), key=lambda item: -item[1])
            return [{"context_id": "context", "top": [list(p) for p in pairs], "greedy_token": pairs[0][0]}]
        def result(base, adapter):
            return {"plan_sha256": sanity.hf.object_hash(plan),
                    "scores": {"base": entry(base), "adapter": entry(adapter)}}
        hf = result({1: -.50, 2: -.92, 3: -2.}, {1: -.98, 2: -.51, 3: -1.8})
        hf["scores"]["adapter_fp32"] = hf["scores"].pop("adapter")
        hf["scores"]["adapter_bf16"] = entry({1: -.97, 2: -.51, 3: -1.81})
        native = result({1: -.55, 2: -.90, 3: -1.95}, {1: -.95, 2: -.52, 3: -1.7})
        return plan, hf, native

    def test_detects_same_direction_changes_and_disabled_native_adapter(self):
        plan, hf, native = self.fixture()
        metrics = sanity.compare(plan, hf, native)
        self.assertEqual(metrics["native_effect_contexts"], 1)
        self.assertEqual(metrics["adapted_top_token_matches"], 1)
        self.assertEqual(metrics["delta_sign_matches"], metrics["delta_pair_count"])
        self.assertGreater(metrics["rows"][0]["hf_cast_logprob_mae"], 0)
        native["scores"]["adapter"] = copy.deepcopy(native["scores"]["base"])
        self.assertEqual(sanity.compare(plan, hf, native)["native_effect_contexts"], 0)

    def test_refuses_wrong_plan_and_duplicate_context(self):
        plan, hf, native = self.fixture()
        native["scores"]["base"].append(native["scores"]["base"][0])
        with self.assertRaisesRegex(ValueError, "duplicated"):
            sanity.compare(plan, hf, native)
        native["plan_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Different fixed-dev"):
            sanity.compare(plan, hf, native)

    def test_graph_decode_compares_identical_prefix_only(self):
        plan, hf, native = self.fixture()
        plan["contexts"] = [{"context_id": "context", "domain": "math", "prompt_token_ids": [12]},
                            {"context_id": "other", "domain": "if", "prompt_token_ids": [13]}]
        g = sanity.contract.graph
        native["plan_sha256"] = sanity.hf.object_hash(plan)
        native["graph_startup"] = {"graph_config": g.reference.GRAPH_CONFIG, "captured": 5,
                                   "cache_capacity_tokens": 211040, "hook": g.HOOK}
        proof = {"hook": g.HOOK, "full_replays": 1, "replay_sizes": {"1": 1}}
        native["graph_decode"] = {}
        for mode, divergent in (("base", 7), ("adapter", 8)):
            score = native["scores"][mode][0]
            native["scores"][mode] = [score | {"greedy_token": 6}, score | {"context_id": "other", "greedy_token": divergent}]
            native["graph_decode"][mode] = [
                score | {"first_token": 6, "graph_proof": proof},
                score | {"context_id": "other", "first_token": divergent, "graph_proof": proof}]
        hf["graph_decode"] = hf["scores"]
        result = sanity.compare_graph(plan, hf, native)
        self.assertEqual(result["contexts"], 1)
        self.assertEqual(result["native_replay_verified_contexts"], 2)
        self.assertEqual(result["excluded_different_native_first_tokens"], ["other"])
        native["graph_decode"]["adapter"][0]["graph_proof"] = proof | {"full_replays": 0}
        with self.assertRaisesRegex(ValueError, "actual v2 FULL"):
            sanity.compare_graph(plan, hf, native)


if __name__ == "__main__":
    unittest.main()
