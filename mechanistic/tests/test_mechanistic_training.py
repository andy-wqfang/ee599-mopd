from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from scripts import delta
from src.fixed_probe import (CONTROLS, FixedPosition2Probe, fixed_probe_attention_context,
                             kl_from_logps, log_buckets, preserve_rng, select_rows)
from src.full_optimizer import MasterAdamW
from src.trainer import configure_full_parameter_scope, tied_embedding_weight


class ToyDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(4, 3)

    def forward(self, input_ids, attention_mask, **kwargs):
        assert not self.training
        assert not torch.is_grad_enabled()
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class ToyTied(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.model = ToyDecoder()
        self.head = torch.nn.Linear(3, vocab_size, bias=False)
        self.head.weight = self.model.emb.weight if vocab_size == 4 else self.head.weight
        self.scale = torch.nn.Parameter(torch.tensor(0.001))

    def get_input_embeddings(self):
        return self.model.emb

    def get_output_embeddings(self):
        return self.head


class MechanisticTrainingTests(unittest.TestCase):
    def test_frozen_tied_scope_and_fp32_adam(self):
        student = ToyTied(4).to(torch.bfloat16)
        with patch.multiple("src.trainer", FULL_PARAMETER_COUNT=13,
                            TIED_EMBEDDING_PARAMETER_COUNT=12, FROZEN_EMBEDDING_TRAINABLE_COUNT=1):
            self.assertEqual(sum(p.numel() for p in configure_full_parameter_scope(student, False).parameters()
                                 if p.requires_grad), 13)
            configure_full_parameter_scope(student, True)
        frozen = tied_embedding_weight(student, expected_frozen=True)
        saved = frozen.detach().clone()
        optimizer = MasterAdamW([p for p in student.parameters() if p.requires_grad],
                                lr=1e-5, placement="cpu")
        before = student.scale.item()
        (student.scale * frozen).sum().backward()
        self.assertIsNone(frozen.grad)
        optimizer.step()
        tied_embedding_weight(student, expected_frozen=True, expected_parameter=frozen)
        self.assertTrue(torch.equal(frozen, saved))
        self.assertNotEqual(student.scale.item(), before)
        self.assertTrue(all(shard.dtype == torch.float32 for shard in optimizer.states[0][0]))

    def test_probe_restores_rng_and_module_state_even_on_failure(self):
        model = ToyTied(max(CONTROLS.values()) + 1)
        model.train()
        model.head.eval()
        rows = [{"domain": "math", "id": "m1"}, {"domain": "if", "id": "i1"}]
        probe = FixedPosition2Probe(rows, [torch.tensor([2, 1]), torch.tensor([1, 3, 2])], 0, 2, {})
        with preserve_rng():
            expect_python = random.random()
            expect_torch = torch.rand(5)
            expect_numpy = np.random.random()
        with self.assertRaisesRegex(ValueError, "synthetic"):
            with preserve_rng():
                probe.cache_teacher(model, "math_teacher", {"math": "math_teacher", "if": "if_teacher"})
                probe.cache_teacher(model, "if_teacher", {"math": "math_teacher", "if": "if_teacher"})
                domains, measures = probe.measure(model)
                self.assertEqual([r["id"] for r in measures], ["m1", "i1"])
                self.assertEqual(domains["math"]["n"], 1)
                for row in measures:
                    self.assertLess(row["teacher_top16_kl_nats"], 1e-5)
                    self.assertLess(row["teacher_top16_plus_tail_kl_nats"], 1e-5)
                random.random()
                torch.rand(20)
                np.random.random()
                raise ValueError("synthetic")
        self.assertEqual(expect_python, random.random())
        self.assertTrue(torch.equal(expect_torch, torch.rand(5)))
        self.assertEqual(expect_numpy, np.random.random())
        self.assertTrue(model.training)
        self.assertTrue(model.model.training)
        self.assertFalse(model.head.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_probe_attention_fallback_is_scoped(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            self.assertFalse(torch.backends.cuda.math_sdp_enabled())
            self.assertFalse(torch.backends.cuda.mem_efficient_sdp_enabled())
            with fixed_probe_attention_context():
                self.assertTrue(torch.backends.cuda.flash_sdp_enabled())
                self.assertTrue(torch.backends.cuda.mem_efficient_sdp_enabled())
                self.assertTrue(torch.backends.cuda.math_sdp_enabled())
            self.assertFalse(torch.backends.cuda.math_sdp_enabled())
            self.assertFalse(torch.backends.cuda.mem_efficient_sdp_enabled())

    def test_top16_conditioning_vs_tail_mass(self):
        teacher = torch.tensor([[0.75 / 16] * 16 + [0.25]]).log()
        student = torch.tensor([[0.25 / 16] * 16 + [0.75]]).log()
        ids = teacher[:, :16].argsort(dim=-1)
        stats = kl_from_logps(log_buckets(teacher, ids), log_buckets(student, ids))
        self.assertAlmostEqual(stats["teacher_top16_kl_nats"].item(), 0.0, places=6)
        self.assertAlmostEqual(stats["teacher_top16_plus_tail_kl_nats"].item(), 0.5 * np.log(3), places=6)

    def test_dev_selection_disjoint_and_input_order_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dev.jsonl"
            rows = [{"domain": domain, "id": f"{domain}{n}", "prompt": [{"role": "user", "content": f"{domain} {n}"}]}
                    for domain in ("math", "if") for n in range(24)]
            path.write_text("\n".join(map(json.dumps, rows)))
            picked = select_rows(path, [], 29)
            path.write_text("\n".join(map(json.dumps, reversed(rows))))
            self.assertEqual(picked, select_rows(path, [], 29))
            self.assertEqual(sum(r["domain"] == "if" for r in picked), 16)
            with self.assertRaisesRegex(ValueError, "overlaps training"):
                select_rows(path, [{**picked[0], "id": "different-id"}], 29)

    def test_lossless_bf16_delta_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, checkpoint, restored = (root / name for name in ("base", "checkpoint", "restored"))
            for directory in [base, checkpoint, restored]:
                directory.mkdir()
            save_file({"weight": torch.tensor([1.0, 0.1, -0.5], dtype=torch.bfloat16)}, base / "model.safetensors")
            save_file({"weight": torch.tensor([1.0, 0.11, -0.6], dtype=torch.bfloat16)}, checkpoint / "model.safetensors")
            (checkpoint / "checkpoint_receipt.json").write_bytes(b'{"exact_resume":false}\n')
            archive = io.BytesIO()
            with redirect_stderr(io.StringIO()):
                delta.pack(base, checkpoint, archive, 1)
                archive.seek(0)
                delta.restore(base, archive, restored)
            for path in checkpoint.iterdir():
                self.assertEqual(path.read_bytes(), (restored / path.name).read_bytes())


if __name__ == "__main__":
    unittest.main()
