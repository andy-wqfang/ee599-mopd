import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import analyze_stage1 as a


def replay_row(key, offset, total, margin):
    return {"id": key, "completion_position": offset, "archived_response_tokens": total,
            "archived_finish_reason": "eos", "logp_close_minus_logp_eos": margin,
            "logp": {"</think>": -5 + margin, "<|im_end|>": -5}}


class Stage1AnalysisTests(unittest.TestCase):
    def test_ood_prompt_weighting_is_not_position_weighting(self):
        rows = [replay_row("short", 2, 3, -3)]
        rows.extend(replay_row("long", offset, 6, 1) for offset in range(2, 6))
        result = a.ood_summary(rows, ["short", "long"], 16)
        self.assertEqual(result["mean_of_prompt_means_nats"], -1)
        self.assertEqual(result["positions"], 5)
        self.assertEqual(result["prompts_eos_favored_on_average"], 1)

    def test_pair_math_and_missing_grades(self):
        rows = []
        for key, control, treat in [("a", False, True), ("b", True, False), ("c", True, True)]:
            for arm, value in zip(a.ARMS, (control, treat)):
                rows.append({"id": key, "arm": arm, "seed": 29, **dict.fromkeys(a.METRICS, value)})
        rows[-1]["content_ok"] = None
        result = a.paired_summary(rows, ["a", "b", "c"])
        self.assertEqual(result["content_ok"]["scored_pairs"], 2)
        self.assertEqual(result["content_ok"]["paired_denominator"], 3)
        self.assertIsNone(result["content_ok"]["paired_rate_delta_prefilled_minus_unprefilled"])
        self.assertEqual(result["token_cap"]["paired_rate_delta_prefilled_minus_unprefilled"], 0)
        self.assertEqual(result["token_cap"]["unprefilled_only"], 1)

    def test_controller_receipt_and_pilot_population_integration(self):
        root = Path(__file__).resolve().parents[1]
        queue = a.json_file(root / "host/queues/stage1a-pilot.json")
        job = next(x for x in queue if x["job_id"] == "stage1a-pilot-rl-math")
        data_path = root / "data/stage1-pilot.jsonl"
        data = {r["id"]: r["domain"] for r in a.jsonl_file(data_path)}
        manifest = {"data": "data/stage1-pilot.jsonl", "data_sha256": a.sha256(data_path),
                    "prompt_count": len(data), "runtime": {"gpu": "synthetic"}, "model": "RL-Math",
                    "references": {"RL-IF": {}, "RL-Math": {}}}
        items = [{"id": key, "domain": domain, "completion_position": 2, "model": "RL-Math",
                  "logp": {"</think>": -1, "Okay": -2, "<|im_end|>": -3}, "entropy_nats": 4,
                  "reference_kl": {k: dict(zip(a.KL_FIELDS, (2.0, 0.0, .8, .4), strict=True))
                                   for k in manifest["references"]}} for key, domain in data.items()]
        with TemporaryDirectory() as temp:
            state = Path(temp)
            folder = state / job["job_id"]
            metadata = folder / "metadata"
            metadata.mkdir(parents=True)
            files = {"manifest.json": json.dumps(manifest),
                     "summary.json": json.dumps({"status": "complete", "position2_rows": len(data), "ood_rows": 0}),
                     "position2.jsonl": "\n".join(map(json.dumps, items))}
            for name, contents in files.items():
                (metadata / name).write_text(contents)
            receipt = {"job_id": job["job_id"], "attempt": "test", "phase": "finished", "returncode": 0,
                       "metadata": [{"path": name, "bytes": (metadata / name).stat().st_size} for name in files]}
            (folder / "ledger.json").write_text(json.dumps({"attempt": "test", "job": job | {"expected_cost_cu": 1}}))
            (folder / "receipt.json").write_text(json.dumps(receipt))
            result = a.analyze_job(state, job, "pilot", data, data_path)
            stat = result["position2"]["if"]
            self.assertEqual(stat["prompts"], 4)
            self.assertEqual(stat["mean_logp_nats"]["Okay"], -2)
            self.assertEqual(stat["reference_means"]["RL-IF"], dict(zip(a.KL_FIELDS, (2, 0, .8, .4), strict=True)))
            self.assertEqual(result["sources"]["position2.jsonl"]["sha256"], a.sha256(metadata / "position2.jsonl"))
            (metadata / "position2.jsonl").write_text("truncated")
            with self.assertRaisesRegex(ValueError, "Missing or incomplete export"):
                a.analyze_job(state, job, "pilot", data, data_path)


if __name__ == "__main__":
    unittest.main()
