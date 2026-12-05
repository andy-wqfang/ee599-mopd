import os
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

import torch

from scripts.evaluate_prefix_prefill import diagnostics, loop_span, paired_prompts, prompt_seed, summarize
from scripts.probe_control_tokens import (EMPTY, OPEN, assistant_prompt, full_logps, load_tokenizer,
                                          next_logps, ood_positions, prepare_output, prompt_with_prefix, replay_rows, screen_rows, teacher_kl, write_json)

ROOT = Path(__file__).resolve().parents[1]
STUDENT = Path(os.environ.get("TEST_STUDENT_TOKENIZER", ROOT.parent / "mopd-pilot/models/student"))
ARCHIVE = Path(os.environ.get("TEST_C100_RESPONSES", ROOT.parent /
              "radeon-session-dec04/retrieved/results/study1b/evals/dev-C100/responses.jsonl"))


class ProbeMathTests(unittest.TestCase):
    def test_allow_controller_directory_but_never_reuse_probe_outputs(self):
        with TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            control = run / "control" / "job1"
            control.mkdir(parents=True)
            receipt = control / "status.json"
            receipt.write_text("{}")
            prepare_output(run)
            self.assertEqual(receipt.read_text(), "{}")
            manifest = run / "manifest.json"
            write_json(manifest, {"original": True})
            with self.assertRaises(FileExistsError):
                prepare_output(run)
            with self.assertRaises(FileExistsError):
                write_json(manifest, {"original": False})
            self.assertIn("true", manifest.read_text())
            manifest.unlink()
            (run / "raw_responses.jsonl").touch()
            with self.assertRaises(FileExistsError):
                prepare_output(run)

    def test_top16_renormalization_can_hide_tail_mass_shift(self):
        logits_t = torch.cat((torch.zeros(16), torch.full((16,), -4.0)))
        logits_s = torch.cat((torch.zeros(16), torch.full((16,), 2.0)))
        t, s = full_logps(logits_t), full_logps(logits_s)
        result = teacher_kl(t, s)
        self.assertAlmostEqual(result["teacher_top16_renormalized_kl_nats"], 0, places=6)
        self.assertGreater(result["full_vocab_kl_teacher_to_target_nats"], 1)
        self.assertGreater(result["teacher_top16_teacher_mass"], .95)
        self.assertLess(result["teacher_top16_target_mass"], .15)
        self.assertAlmostEqual(float(t.exp().sum()), 1.0, places=6)

    def test_sparse_logits_match_full_forward_at_causal_rows(self):
        from transformers import SmolLM3Config, SmolLM3ForCausalLM
        config = SmolLM3Config(vocab_size=48, hidden_size=16, intermediate_size=32,
                               num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                               pad_token_id=0, bos_token_id=1, eos_token_id=2)
        model = SmolLM3ForCausalLM(config).eval()
        ids = [1, 2, 9, 15, 7, 11]
        indices = [1, 3, 5]
        with torch.inference_mode():
            expected = full_logps(model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, indices])
            starter = full_logps(model(input_ids=torch.tensor([ids[:2]]), use_cache=False).logits[0, -1])
        actual = next_logps(model, ids, indices)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual[0], starter)

    def test_sampled_positions_include_first_and_last_and_never_repeat(self):
        positions = ood_positions(1024, 16)
        self.assertEqual(positions[0], 2)
        self.assertEqual(positions[-1], 1023)
        self.assertEqual(len(set(positions)), 16)
        self.assertEqual(ood_positions(4, 16), [2, 3])
        self.assertEqual(ood_positions(3, 16), [2])

    def test_paired_metrics_keep_unscored_pairs_in_denominator(self):
        normal = dict.fromkeys(["content_ok", "exact_prefix_compliance", "strict_if_pass", "token_cap",
                                 "repetition_loop", "unparseable_proxy", "repetition_or_unparseable_proxy",
                                 "empty_extracted_answer", "unclosed_think", "orphan_think_close"], False)
        pairs = [{"id": "x", "arm": "unprefilled", **normal, "content_ok": None},
                 {"id": "x", "arm": "prefilled", **normal, "content_ok": True},
                 {"id": "y", "arm": "unprefilled", **normal, "content_ok": False},
                 {"id": "y", "arm": "prefilled", **normal, "content_ok": True}]
        stats = summarize(pairs)["content_ok"]
        self.assertEqual(stats["paired_denominator"], 2)
        self.assertEqual(stats["scored_pairs"], 1)
        self.assertEqual(stats["prefilled_only"], 1)
        self.assertIsNone(stats["paired_rate_delta_prefilled_minus_unprefilled"])

    def test_prefix_format_flags_separate_from_loop(self):
        self.assertEqual(loop_span([1, 2] * 8), {"start": 0, "period": 2, "cycles": 8})
        self.assertIsNone(loop_span([1, 2] * 7))
        self.assertFalse(diagnostics(EMPTY + "hello", [1, 2], "nemotron_if")["unparseable_proxy"])
        self.assertTrue(diagnostics(OPEN + "hello", [1, 2], "nemotron_if")["unparseable_proxy"])
        self.assertTrue(diagnostics(EMPTY, [], "nemotron_if")["unparseable_proxy"])
        self.assertEqual(prompt_seed(1701, "x"), prompt_seed(1701, "x"))
        self.assertNotEqual(prompt_seed(1701, "x"), prompt_seed(1701, "y"))


@unittest.skipUnless((STUDENT / "tokenizer.json").is_file(), "Student tokenizer assets not available")
class StudentTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer(STUDENT)
        cls.screen = screen_rows(ROOT / "data/screen.jsonl")

    def test_actual_assistant_prefix_alignment_for_all_screen_prompts(self):
        t = self.tokenizer
        for row in self.screen:
            with self.subTest(id=row["id"]):
                base, suffix = assistant_prompt(t, row["prompt"])
                self.assertEqual(suffix, "")
                variants = paired_prompts(t, row["prompt"])
                a, empty = variants["unprefilled"]
                b, injected = variants["prefilled"]
                self.assertEqual(empty, "")
                self.assertEqual(injected, EMPTY)
                self.assertEqual(b, a + [128002, 198, 128003, 198])
                self.assertEqual(prompt_with_prefix(t, base, OPEN), a + [128002, 198])

    @unittest.skipUnless(ARCHIVE.is_file(), "Archived replay responses not available")
    def test_archived_prompt_hashes_and_selected_suffix_positions(self):
        eligible, replay = replay_rows(ARCHIVE, self.tokenizer, self.screen, 16, 16, 1701)
        self.assertEqual(eligible, 32)
        self.assertEqual(len(replay), 16)
        for _, prompt_ids, response, positions in replay:
            self.assertGreater(len(prompt_ids), 1)
            self.assertEqual(response[:2], [128002, 198])
            self.assertEqual(positions[0], 2)
            self.assertEqual(positions[-1], len(response) - 1)
        again = replay_rows(ARCHIVE, self.tokenizer, self.screen, 16, 16, 1701)
        self.assertEqual([r["id"] for r, *_ in replay], [r["id"] for r, *_ in again[1]])
        all_rows, all_replay = replay_rows(ARCHIVE, self.tokenizer, self.screen, 32, 16, 1701)
        self.assertEqual(all_rows, len(all_replay))
        self.assertEqual(sum(len(pos) for *_, pos in all_replay), 512)


if __name__ == "__main__":
    unittest.main()
