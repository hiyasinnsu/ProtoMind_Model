"""Unit tests for BaselineTransformer and ProtoMindV1."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ModelConfig
from models.baseline_transformer import BaselineTransformer
from models.common import grid_ce_loss, predict_grid_from_logits
from models.protomind import ProtoMindV1


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _dummy_batch(B: int = 8, K: int = 3, device: torch.device = torch.device("cpu")) -> dict[str, torch.Tensor]:
    ex_x = torch.randint(0, 5, (B, K, 5, 5, 3), device=device)
    ex_y = torch.randint(0, 5, (B, K, 5, 5, 3), device=device)
    qx = torch.randint(0, 5, (B, 5, 5, 3), device=device)
    qy = torch.randint(0, 5, (B, 5, 5, 3), device=device)
    cand_x = torch.randint(0, 5, (B, 4, 5, 5, 3), device=device)
    for t in (ex_x, ex_y, qx, qy, cand_x):
        empty = t[..., 0] == 0
        t[..., 0] = t[..., 0].clamp(0, 6)
        t[..., 1] = torch.where(empty, 0, t[..., 1].clamp(1, 4))
        t[..., 2] = torch.where(empty, 0, t[..., 2].clamp(1, 2))
    return {"examples_x": ex_x, "examples_y": ex_y, "query_x": qx, "query_y": qy, "cand_x": cand_x}


def _make_models(cfg: ModelConfig) -> tuple[BaselineTransformer, ProtoMindV1]:
    base = BaselineTransformer(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.baseline_layers,
        d_ff=cfg.baseline_d_ff,
        dropout=cfg.dropout,
    )
    proto = ProtoMindV1(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        num_fact_slots=cfg.num_fact_slots,
        num_hyp_slots=cfg.num_hyp_slots,
        num_thinking_steps=cfg.num_thinking_steps,
        grad_steps=cfg.grad_steps,
        predictor_layers=cfg.predictor_layers,
        predictor_d_ff=cfg.predictor_d_ff,
        relational_layers=cfg.relational_layers,
        relational_d_ff=cfg.relational_d_ff,
        verify_temp=cfg.verify_temp,
        dropout=cfg.dropout,
    )
    return base, proto


class TestModels(unittest.TestCase):
    def test_parameter_count_match(self) -> None:
        cfg = ModelConfig()
        base, proto = _make_models(cfg)
        n_base = count_parameters(base)
        n_proto = count_parameters(proto)
        rel_diff = abs(n_proto - n_base) / max(n_base, n_proto)
        print(f"\n[Param Count] Baseline={n_base:,}, ProtoMindV1={n_proto:,}, diff={rel_diff*100:.2f}%")
        self.assertLessEqual(rel_diff, 0.15, f"Parameter mismatch too large: {n_base} vs {n_proto}")

    def test_shapes_variable_k_and_steps_and_gradients(self) -> None:
        cfg = ModelConfig()
        base, proto = _make_models(cfg)

        for K in (3, 4):
            batch = _dummy_batch(B=4, K=K)
            mask = torch.ones((4, K), dtype=torch.bool)
            if K == 4:
                mask[0, 3] = False

            base.train()
            out_b = base(batch["examples_x"], batch["examples_y"], batch["query_x"], example_mask=mask)
            self.assertEqual(out_b["logits"][0].shape, (4, 25, 7))
            self.assertEqual(out_b["meta_logits"].shape, (4, 3))
            loss_b = grid_ce_loss(out_b["logits"], batch["query_y"]) + out_b["meta_logits"].square().mean()
            base.zero_grad()
            loss_b.backward()
            for name, p in base.named_parameters():
                self.assertIsNotNone(p.grad, f"Baseline missing grad for {name}")
                self.assertFalse(torch.isnan(p.grad).any(), f"Baseline NaN grad for {name}")

            proto.train()
            out_p = proto(batch["examples_x"], batch["examples_y"], batch["query_x"], example_mask=mask, steps=cfg.num_thinking_steps)
            self.assertEqual(len(out_p["step_outputs"]), min(cfg.num_thinking_steps, cfg.grad_steps))
            self.assertEqual(out_p["logits"][0].shape, (4, 25, 7))
            self.assertEqual(out_p["meta_logits"].shape, (4, 3))
            self.assertEqual(out_p["hyp_weights"].shape, (4, cfg.num_hyp_slots))
            pred_grid = predict_grid_from_logits(out_p["logits"])
            self.assertEqual(pred_grid.shape, (4, 5, 5, 3))

            loss_p = sum(
                grid_ce_loss(st["logits"], batch["query_y"])
                + st["min_ver_err"].mean()
                + st["meta_logits"].square().mean()
                + st["halt_logit"].square().mean()
                for st in out_p["step_outputs"]
            )
            proto.zero_grad()
            loss_p.backward()
            for name, p in proto.named_parameters():
                self.assertIsNotNone(p.grad, f"ProtoMind missing grad for {name}")
                self.assertFalse(torch.isnan(p.grad).any(), f"ProtoMind NaN grad for {name}")
                self.assertGreater(p.grad.abs().sum().item(), 0.0, f"Zero grad for {name}")

        # Eval mode: variable T = 1, 2, 3, 5, 7 all return full step_outputs of length T
        proto.eval()
        base.eval()
        batch3 = _dummy_batch(B=4, K=3)
        for T in (1, 2, 3, 5, 7):
            with torch.no_grad():
                out_t = proto(batch3["examples_x"], batch3["examples_y"], batch3["query_x"], steps=T)
                self.assertEqual(len(out_t["step_outputs"]), T)
        sc_p = proto.score_candidates(batch3["examples_x"], batch3["examples_y"], batch3["cand_x"])
        sc_b = base.score_candidates(batch3["examples_x"], batch3["examples_y"], batch3["cand_x"])
        self.assertEqual(sc_p.shape, (4, 4))
        self.assertEqual(sc_b.shape, (4, 4))

    def test_cuda_vram_budget(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        device = torch.device("cuda")
        cfg = ModelConfig()
        _, proto = _make_models(cfg)
        proto = proto.to(device)
        proto.train()
        batch = _dummy_batch(B=64, K=3, device=device)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        out = proto(batch["examples_x"], batch["examples_y"], batch["query_x"])
        loss = sum(
            grid_ce_loss(st["logits"], batch["query_y"])
            + st["min_ver_err"].mean()
            + st["meta_logits"].square().mean()
            + st["halt_logit"].square().mean()
            for st in out["step_outputs"]
        )
        loss.backward()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"\n[CUDA VRAM Check] ProtoMindV1 batch=64 T={cfg.num_thinking_steps} grad_steps={cfg.grad_steps} peak VRAM = {peak_gb:.3f} GB")
        self.assertLess(peak_gb, 1.5, f"Peak VRAM {peak_gb:.3f} GB exceeds 1.5 GB safety threshold")


if __name__ == "__main__":
    unittest.main()
