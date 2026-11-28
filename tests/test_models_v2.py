"""Unit tests for Phase 2 models (`BaselineGraphTransformer` and `ProtoMindV2`)."""

from __future__ import annotations

import unittest
import torch
import torch.nn as nn

from config import ModelConfigV2
from env_graph.concept_world import ATTR_CARD, MAX_ENTITIES, NUM_ATTRS, NUM_EDGE_TYPES
from models.baseline_graph import BaselineGraphTransformer
from models.protomind_v2 import FastLoRALinear, ProtoMindV2


def _make_dummy_batch(B: int = 4, K: int = 3, device: torch.device = torch.device("cpu")) -> dict:
    rng = torch.Generator().manual_seed(42)
    N = MAX_ENTITIES
    sx = torch.randint(0, ATTR_CARD, (B, K, N, NUM_ATTRS), generator=rng)
    sy = torch.randint(0, ATTR_CARD, (B, K, N, NUM_ATTRS), generator=rng)
    se = torch.randint(0, NUM_EDGE_TYPES, (B, K, N, N), generator=rng)
    sm = torch.ones((B, K, N), dtype=torch.bool)
    sm[:, :, 5:] = False  # leave 3 padded nodes per graph
    sx = sx * sm.unsqueeze(-1).long()
    sy = sy * sm.unsqueeze(-1).long()

    qx = torch.randint(0, ATTR_CARD, (B, N, NUM_ATTRS), generator=rng)
    qy = torch.randint(0, ATTR_CARD, (B, N, NUM_ATTRS), generator=rng)
    qe = torch.randint(0, NUM_EDGE_TYPES, (B, N, N), generator=rng)
    qm = torch.ones((B, N), dtype=torch.bool)
    qm[:, 6:] = False
    qx = qx * qm.unsqueeze(-1).long()
    qy = qy * qm.unsqueeze(-1).long()

    return {
        "support_x": sx.to(device),
        "support_y": sy.to(device),
        "support_edges": se.to(device),
        "support_mask": sm.to(device),
        "query_x": qx.to(device),
        "query_y": qy.to(device),
        "query_edges": qe.to(device),
        "query_mask": qm.to(device),
    }


def _make_dummy_session(B: int = 2, L: int = 5, device: torch.device = torch.device("cpu")) -> dict:
    eps = [_make_dummy_batch(B, 3, device) for _ in range(L)]
    return {
        k: torch.stack([e[k] for e in eps], dim=1)
        for k in eps[0]
    }


class TestModelsV2(unittest.TestCase):
    def test_zero_conv2d(self) -> None:
        cfg = ModelConfigV2()
        for name, model in [
            ("BaselineGraphTransformer", BaselineGraphTransformer(cfg)),
            ("ProtoMindV2", ProtoMindV2(cfg)),
        ]:
            convs = [m for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d))]
            self.assertEqual(len(convs), 0, f"{name} must contain zero Conv layers")

    def test_parameter_count_match_v2(self) -> None:
        cfg = ModelConfigV2()
        mb = BaselineGraphTransformer(cfg)
        mp = ProtoMindV2(cfg)
        pb = sum(p.numel() for p in mb.parameters())
        pp = sum(p.numel() for p in mp.parameters())
        diff = abs(pp - pb) / max(pp, pb)
        print(f"\n[Param Count v2] BaselineGraph={pb:,}, ProtoMindV2={pp:,}, diff={diff:.2%}")
        self.assertLessEqual(diff, 0.10)

    def test_permutation_equivariance_model(self) -> None:
        cfg = ModelConfigV2()
        perm = torch.tensor([3, 7, 1, 5, 0, 4, 2, 6], dtype=torch.long)
        inv_perm = torch.argsort(perm)
        b = _make_dummy_batch(2, 3)

        b_perm = {
            "support_x": b["support_x"][:, :, perm],
            "support_y": b["support_y"][:, :, perm],
            "support_edges": b["support_edges"][:, :, perm][:, :, :, perm],
            "support_mask": b["support_mask"][:, :, perm],
            "query_x": b["query_x"][:, perm],
            "query_edges": b["query_edges"][:, perm][:, :, perm],
            "query_mask": b["query_mask"][:, perm],
        }

        for model in [BaselineGraphTransformer(cfg), ProtoMindV2(cfg)]:
            model.eval()
            with torch.no_grad():
                o1 = model(
                    b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                    b["query_x"], b["query_edges"], b["query_mask"],
                )
                o2 = model(
                    b_perm["support_x"], b_perm["support_y"], b_perm["support_edges"], b_perm["support_mask"],
                    b_perm["query_x"], b_perm["query_edges"], b_perm["query_mask"],
                )
                q_unperm = o2["query_logits"][:, inv_perm]
                qm = b["query_mask"].unsqueeze(-1).unsqueeze(-1)
                diff_q = torch.abs((o1["query_logits"] - q_unperm) * qm).max().item()
                diff_m = torch.abs(o1["meta_logits"] - o2["meta_logits"]).max().item()
                self.assertLess(diff_q, 1e-4)
                self.assertLess(diff_m, 1e-4)

    def test_variable_steps_session_and_fast_lora_zero_forgetting(self) -> None:
        cfg = ModelConfigV2()
        model = ProtoMindV2(cfg)
        b = _make_dummy_batch(4, 3)

        for T in (1, 2, 3, 5):
            model.train()
            out = model(
                b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                b["query_x"], b["query_edges"], b["query_mask"], n_steps=T,
            )
            self.assertEqual(out["query_logits"].shape, (4, MAX_ENTITIES, NUM_ATTRS, ATTR_CARD))
            self.assertEqual(out["cond_mask"].shape, (4, MAX_ENTITIES))
            self.assertEqual(out["meta_logits"].shape, (4, 3))
            self.assertEqual(out["step_verify_errs"].shape, (4, T))
            loss = out["query_logits"].mean() + out["meta_logits"].mean() + out["verify_err"].mean()
            model.zero_grad()
            loss.backward()
            has_grad = any(p.grad is not None for p in model.world_predictor.parameters() if p.requires_grad)
            self.assertTrue(has_grad)

        # Test session modes: Memory OFF, Memory ON, UnprotectedWrite
        sb = _make_dummy_session(2, 5)
        model.eval()
        with torch.no_grad():
            o_off = model.forward_session(sb, n_steps=2, use_memory=False)
            o_on = model.forward_session(sb, n_steps=2, use_memory=True, unprotected_write=False)
            o_unp = model.forward_session(sb, n_steps=2, use_memory=True, unprotected_write=True)
        self.assertEqual(len(o_on), 5)
        self.assertTrue(torch.allclose(o_unp[2]["write_gate"], torch.ones(2)))
        self.assertTrue(torch.allclose(o_off[2]["read_gate"], torch.zeros(2)))

        # Test FastLoRAAdapter continual adaptation and strictly 0.0% ID forgetting
        with torch.no_grad():
            base_before = model(
                b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
            )["query_logits"].clone()

        ad = model.adapt_on_surprise(
            b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
            surprise_thresh=0.0, contra_thresh=1.1, steps=6, lr=5e-3, min_rel_drop=-1.0, holdout_drop=-1.0,
        )
        self.assertTrue(ad["accepted"])
        self.assertIsNotNone(ad["lora_state"])

        logits_ad = model.predict_with_adapter(
            b["query_x"], b["query_edges"], b["query_mask"], ad["lora_state"], ad["z_adapt"]
        )
        self.assertEqual(logits_ad.shape, (4, MAX_ENTITIES, NUM_ATTRS, ATTR_CARD))

        # After LoRA adaptation, base ID prediction must be bit-for-bit identical (0.0% forgetting)
        with torch.no_grad():
            base_after = model(
                b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
            )["query_logits"]
        self.assertEqual(torch.abs(base_before - base_after).max().item(), 0.0)
        for m in model.world_predictor.modules():
            if isinstance(m, FastLoRALinear):
                self.assertFalse(m.enabled)

    def test_cuda_vram_budget_v2(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        device = torch.device("cuda")
        cfg = ModelConfigV2()
        model = ProtoMindV2(cfg).to(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        # Stage A check: B=32, T=3
        b_ep = _make_dummy_batch(32, 3, device)
        out = model(
            b_ep["support_x"], b_ep["support_y"], b_ep["support_edges"], b_ep["support_mask"],
            b_ep["query_x"], b_ep["query_edges"], b_ep["query_mask"], n_steps=3,
        )
        loss_ep = out["query_logits"].mean() + out["meta_logits"].mean() + out["verify_err"].mean()
        loss_ep.backward()
        model.zero_grad(set_to_none=True)

        # Stage B check: B=16, L=5, T=2
        b_sess = _make_dummy_session(16, 5, device)
        outs = model.forward_session(b_sess, n_steps=2, use_memory=True)
        loss_s = sum(o["query_logits"].mean() + o["meta_logits"].mean() for o in outs)
        loss_s.backward()

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"\n[CUDA VRAM Check v2] StageA(B=32,T=3) + StageB(B=16,L=5,T=2) peak = {peak_gb:.3f} GB")
        del model, b_ep, b_sess, out, outs, loss_ep, loss_s
        torch.cuda.empty_cache()
        self.assertLess(peak_gb, 1.0)


if __name__ == "__main__":
    unittest.main()
