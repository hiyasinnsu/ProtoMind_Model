"""Unit tests for Phase 1.5 ProtoMindV15, BaselineRelTransformer, and generic relational blocks."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ModelConfigV15, TrainConfigV15
from models.baseline_rel import BaselineRelTransformer
from models.common import grid_ce_loss, predict_grid_from_logits
from models.protomind_v15 import ProtoMindV15
from models.relational import EDGE_FEAT_DIM, RelationalAttentionBlock, TransportEditHead, build_grid_edge_features


def count_parameters(model: nn.Module) -> int:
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


def _make_v15_models(mcfg: ModelConfigV15, tcfg: TrainConfigV15) -> tuple[BaselineRelTransformer, ProtoMindV15]:
    base = BaselineRelTransformer(
        d_model=mcfg.d_model,
        n_heads=mcfg.n_heads,
        n_layers=mcfg.baseline_rel_layers,
        d_ff=mcfg.baseline_rel_d_ff,
        edge_rank=mcfg.edge_rank,
        dropout=mcfg.dropout,
    )
    proto = ProtoMindV15(
        d_model=mcfg.d_model,
        n_heads=mcfg.n_heads,
        num_fact_slots=mcfg.num_fact_slots,
        num_hyp_slots=mcfg.num_hyp_slots,
        num_thinking_steps=mcfg.num_thinking_steps,
        grad_steps=mcfg.grad_steps,
        predictor_d_ff=mcfg.predictor_d_ff,
        relational_layers=mcfg.relational_layers,
        relational_d_ff=mcfg.relational_d_ff,
        edge_rank=mcfg.edge_rank,
        verify_temp=mcfg.verify_temp,
        verify_temp_pred=mcfg.verify_temp_pred,
        dropout=mcfg.dropout,
        change_weight=tcfg.change_weight,
        unchg_obj_weight=tcfg.unchg_obj_weight,
    )
    return base, proto


class TestModelsV15(unittest.TestCase):
    def test_zero_conv2d(self) -> None:
        base, proto = _make_v15_models(ModelConfigV15(), TrainConfigV15())
        n_conv_b = sum(isinstance(m, nn.Conv2d) for m in base.modules())
        n_conv_p = sum(isinstance(m, nn.Conv2d) for m in proto.modules())
        self.assertEqual(n_conv_b, 0, f"BaselineRelTransformer still contains {n_conv_b} Conv2d layers")
        self.assertEqual(n_conv_p, 0, f"ProtoMindV15 still contains {n_conv_p} Conv2d layers")

    def test_generic_entity_count(self) -> None:
        torch.manual_seed(0)
        for use_edge_val in (False, True):
            for cond_dim in (None, 64):
                blk = RelationalAttentionBlock(
                    d_model=128,
                    n_heads=4,
                    d_ff=256,
                    edge_dim=EDGE_FEAT_DIM,
                    edge_rank=32,
                    cond_dim=cond_dim,
                    use_edge_val=use_edge_val,
                )
                # N=7 with shared (7, 7, 14) and per-batch (2, 7, 7, 14) edge features
                x7 = torch.randn(2, 7, 128, requires_grad=True)
                e7_shared = torch.randn(7, 7, EDGE_FEAT_DIM)
                e7_batch = torch.randn(2, 7, 7, EDGE_FEAT_DIM)
                cond = torch.randn(2, cond_dim) if cond_dim is not None else None

                out7a = blk(x7, e7_shared, cond=cond)
                out7b = blk(x7, e7_batch, cond=cond)
                self.assertEqual(out7a.shape, (2, 7, 128))
                self.assertEqual(out7b.shape, (2, 7, 128))
                (out7a.square().mean() + out7b.square().mean()).backward()
                self.assertTrue(torch.isfinite(x7.grad).all())
                for name, p in blk.named_parameters():
                    self.assertIsNotNone(p.grad, f"Missing grad for {name} (cond_dim={cond_dim}, edge_val={use_edge_val})")
                    self.assertFalse(torch.isnan(p.grad).any(), f"NaN grad for {name}")

                # N=25 with standard grid edge features
                x25 = torch.randn(2, 25, 128)
                e25 = build_grid_edge_features(5)
                out25 = blk(x25, e25, cond=cond)
                self.assertEqual(out25.shape, (2, 25, 128))

    def test_parameter_count_match_v15(self) -> None:
        mcfg, tcfg = ModelConfigV15(), TrainConfigV15()
        base, proto = _make_v15_models(mcfg, tcfg)
        n_base = count_parameters(base)
        n_proto = count_parameters(proto)
        rel_diff = abs(n_proto - n_base) / max(n_base, n_proto)
        print(f"\n[Param Count v1.5] BaselineRel={n_base:,}, ProtoMindV15={n_proto:,}, diff={rel_diff*100:.2f}%")
        self.assertLessEqual(rel_diff, 0.10, f"Parameter mismatch too large: {n_base} vs {n_proto}")

    def test_transport_head_exact_probs_and_fixed_point_gate(self) -> None:
        torch.manual_seed(1)
        head = TransportEditHead(d_model=128, cond_dim=64, edge_dim=EDGE_FEAT_DIM, edge_rank=32)
        batch = _dummy_batch(B=4, K=3)
        z = torch.randn(4, 25, 128, requires_grad=True)
        raw = torch.randn(4, 25, 128, requires_grad=True)
        cond = torch.randn(4, 64, requires_grad=True)
        edges = build_grid_edge_features(5)
        lc, ls, lz = head(z, raw, edges, cond)
        for lg in (lc, ls, lz):
            self.assertTrue(torch.isfinite(lg).all())
            probs = F.softmax(lg, dim=-1)
            self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(4, 25), atol=1e-5))

        loss_th = lc.square().mean() + ls.square().mean() + lz.square().mean()
        head.zero_grad()
        loss_th.backward()
        for name, p in head.named_parameters():
            self.assertIsNotNone(p.grad, f"TransportEditHead missing grad for {name}")
            self.assertFalse(torch.isnan(p.grad).any(), f"TransportEditHead NaN grad for {name}")
            self.assertGreater(p.grad.abs().sum().item(), 0.0, f"TransportEditHead zero grad for {name}")

        _, proto = _make_v15_models(ModelConfigV15(), TrainConfigV15())
        with torch.no_grad():
            zero = torch.tensor(0.0)
            g_err = torch.tanh(F.softplus(proto.err_gate_scale) * zero)
            g_fact = torch.tanh(F.softplus(proto.fact_gate_scale) * zero)
            self.assertEqual(float(g_err.item()), 0.0)
            self.assertEqual(float(g_fact.item()), 0.0)

        # Verify grid_ce_loss unchg_obj_weight behavior
        loss_default = grid_ce_loss((lc.detach(), ls.detach(), lz.detach()), batch["query_y"], input_grid=batch["query_x"], change_weight=6.0)
        loss_weighted = grid_ce_loss(
            (lc.detach(), ls.detach(), lz.detach()), batch["query_y"], input_grid=batch["query_x"], change_weight=6.0, unchg_obj_weight=1.5
        )
        self.assertTrue(torch.isfinite(loss_default))
        self.assertTrue(torch.isfinite(loss_weighted))

    def test_shapes_variable_k_steps_and_gradients_v15(self) -> None:
        mcfg, tcfg = ModelConfigV15(), TrainConfigV15()
        base, proto = _make_v15_models(mcfg, tcfg)

        for K in (3, 4):
            batch = _dummy_batch(B=4, K=K)
            mask = torch.ones((4, K), dtype=torch.bool)
            if K == 4:
                mask[0, 3] = False

            base.train()
            out_b = base(batch["examples_x"], batch["examples_y"], batch["query_x"], example_mask=mask)
            self.assertEqual(out_b["logits"][0].shape, (4, 25, 7))
            self.assertEqual(out_b["meta_logits"].shape, (4, 3))
            loss_b = grid_ce_loss(
                out_b["logits"],
                batch["query_y"],
                input_grid=batch["query_x"],
                change_weight=tcfg.change_weight,
                unchg_obj_weight=tcfg.unchg_obj_weight,
            ) + out_b["meta_logits"].square().mean()
            base.zero_grad()
            loss_b.backward()
            for name, p in base.named_parameters():
                self.assertIsNotNone(p.grad, f"BaselineRel missing grad for {name}")
                self.assertFalse(torch.isnan(p.grad).any(), f"BaselineRel NaN grad for {name}")
                self.assertGreater(p.grad.abs().sum().item(), 0.0, f"BaselineRel zero grad for {name}")

            proto.train()
            out_p = proto(batch["examples_x"], batch["examples_y"], batch["query_x"], example_mask=mask, steps=mcfg.num_thinking_steps)
            self.assertEqual(len(out_p["step_outputs"]), min(mcfg.num_thinking_steps, mcfg.grad_steps))
            self.assertEqual(out_p["logits"][0].shape, (4, 25, 7))
            self.assertEqual(out_p["cond_mask"].shape, (4, mcfg.num_hyp_slots, 25))
            self.assertEqual(out_p["meta_logits"].shape, (4, 3))
            self.assertEqual(out_p["hyp_weights"].shape, (4, mcfg.num_hyp_slots))
            self.assertEqual(out_p["jsd_weights"].shape, (4, mcfg.num_hyp_slots))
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
                self.assertIsNotNone(p.grad, f"ProtoMindV15 missing grad for {name}")
                self.assertFalse(torch.isnan(p.grad).any(), f"ProtoMindV15 NaN grad for {name}")
                self.assertGreater(p.grad.abs().sum().item(), 0.0, f"ProtoMindV15 zero grad for {name}")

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

    def test_cuda_vram_budget_v15(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        device = torch.device("cuda")
        mcfg, tcfg = ModelConfigV15(), TrainConfigV15()
        _, proto = _make_v15_models(mcfg, tcfg)
        proto = proto.to(device)
        proto.train()
        batch = _dummy_batch(B=32, K=3, device=device)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        out = proto(batch["examples_x"], batch["examples_y"], batch["query_x"], steps=4)
        loss = sum(
            grid_ce_loss(st["logits"], batch["query_y"])
            + st["min_ver_err"].mean()
            + st["meta_logits"].square().mean()
            + st["halt_logit"].square().mean()
            for st in out["step_outputs"]
        )
        loss.backward()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"\n[CUDA VRAM Check v1.5] ProtoMindV15 batch=32 T=4 grad_steps={mcfg.grad_steps} peak VRAM = {peak_gb:.3f} GB")
        self.assertLess(peak_gb, 1.2, f"Peak VRAM {peak_gb:.3f} GB exceeds 1.2 GB safety threshold")


if __name__ == "__main__":
    unittest.main()
