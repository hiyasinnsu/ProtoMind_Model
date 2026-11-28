"""Gate #11: per-edge-type degree features in EdgeSumAggregation (sum_agg="deg")."""
import torch

from config import ModelConfigV2
from models.baseline_graph import BaselineGraphTransformer
from models.graph_common import EdgeSumAggregation
from models.protomind_v2 import ProtoMindV2


def test_deg_feat_shape_and_mask():
    m = EdgeSumAggregation(16, deg_feat=True)
    assert m.n_deg == 16
    E = torch.zeros(2, 4, 4, dtype=torch.long)
    E[0, 0, 1] = 2
    E[0, 3, 1] = 2  # node 3 is masked out in sample 0 -> must not count
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.float32)
    out = m(torch.randn(2, 4, 16), E, mask)
    assert out.shape == (2, 4, 16)
    assert torch.all(out[0, 3] == 0)


def test_deg_feat_permutation_equivariant():
    torch.manual_seed(0)
    m = EdgeSumAggregation(16, deg_feat=True)
    h = torch.randn(1, 5, 16)
    E = torch.randint(0, 5, (1, 5, 5))
    mask = torch.ones(1, 5)
    perm = torch.tensor([3, 0, 4, 1, 2])
    out = m(h, E, mask)
    out_p = m(h[:, perm], E[:, perm][:, :, perm], mask)
    assert torch.allclose(out[:, perm], out_p, atol=1e-5)


def test_deg_param_gap_both_models():
    c = ModelConfigV2()
    c.sum_agg = "deg"
    c.induct_pool = "minmax"
    p = sum(x.numel() for x in ProtoMindV2(c).parameters())
    b = sum(x.numel() for x in BaselineGraphTransformer(c).parameters())
    assert abs(p - b) / max(p, b) <= 0.10


def test_deg_post_runs_and_param_count_unchanged():
    from models.graph_common import GraphEncoder
    a = GraphEncoder(d_model=32, n_heads=4, d_ff=64, n_layers=2, sum_agg="deg")
    b = GraphEncoder(d_model=32, n_heads=4, d_ff=64, n_layers=2, sum_agg="deg_post")
    assert b.agg_post and not a.agg_post
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    x = torch.randint(0, 4, (2, 5, 4))
    E = torch.randint(0, 5, (2, 5, 5))
    m = torch.ones(2, 5)
    h, g = b(x, E, m)
    assert h.shape == (2, 5, 32) and g.shape == (2, 32)


def test_deg_reserve_channel_exact_and_param_free():
    from models.graph_common import GraphEncoder, edge_degree_feats
    a = GraphEncoder(d_model=32, n_heads=4, d_ff=64, n_layers=2, sum_agg=True)
    b = GraphEncoder(d_model=32, n_heads=4, d_ff=64, n_layers=2, sum_agg="res")
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    x = torch.randint(0, 4, (2, 5, 4))
    E = torch.randint(0, 5, (2, 5, 5))
    m = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.float32)
    h, g = b(x, E, m)
    assert torch.allclose(h[..., -16:], edge_degree_feats(E, m))
    assert torch.all(h[0, 4] == 0)
    c = ModelConfigV2()
    c.sum_agg = "res"
    c.induct_pool = "minmax"
    p = sum(t.numel() for t in ProtoMindV2(c).parameters())
    q = sum(t.numel() for t in BaselineGraphTransformer(c).parameters())
    assert abs(p - q) / max(p, q) <= 0.10


def test_res_phi_only_phi_reserves_and_baseline_counterpart():
    from models.graph_common import GraphEncoder, GraphPairDiffEncoder
    c = ModelConfigV2()
    c.sum_agg = "res_phi"
    c.induct_pool = "minmax"
    m = ProtoMindV2(c)
    flags = {n: mod.deg_reserve for n, mod in m.named_modules() if isinstance(mod, (GraphEncoder, GraphPairDiffEncoder))}
    assert flags["world_predictor.phi"] is True
    assert all(v is False for k, v in flags.items() if k != "world_predictor.phi")
    cb = ModelConfigV2()
    cb.sum_agg = "res"  # Baseline counterpart used in the Gate #12 run (--deg-reserve all)
    b = BaselineGraphTransformer(cb)
    assert all(mod.deg_reserve for mod in b.modules() if isinstance(mod, (GraphEncoder, GraphPairDiffEncoder)))


def test_typed_degree_embedding_learned_lookup():
    from models.graph_common import GraphEncoder, GraphPairDiffEncoder, TypedDegreeEmbedding, typed_degree_counts
    emb = TypedDegreeEmbedding()
    E = torch.zeros(1, 3, 3, dtype=torch.long)
    E[0, 0, 1] = 2
    E[0, 2, 1] = 2
    m = torch.ones(1, 3)
    cnt = typed_degree_counts(E, m)
    assert cnt[0, 1, 1] == 2 and cnt[0, 0, 4 + 1] == 1
    out = emb(E, m)
    assert out.shape == (1, 3, 16)
    assert torch.allclose(out[0, 1, 2:4], emb.table[1, 2])  # in-degree of type 2 at node 1 == 2
    c = ModelConfigV2()
    c.sum_agg = "remb_phi"
    c.induct_pool = "minmax"
    pm = ProtoMindV2(c)
    has = {n: mod.deg_emb is not None for n, mod in pm.named_modules() if isinstance(mod, (GraphEncoder, GraphPairDiffEncoder))}
    assert has["world_predictor.phi"] and not any(v for k, v in has.items() if k != "world_predictor.phi")
    cb = ModelConfigV2()
    cb.sum_agg = "remb"
    p = sum(t.numel() for t in pm.parameters())
    q = sum(t.numel() for t in BaselineGraphTransformer(cb).parameters())
    assert abs(p - q) / max(p, q) <= 0.10


def test_edge_aux_head_both_models_and_loss():
    for M in (ProtoMindV2, BaselineGraphTransformer):
        c = ModelConfigV2()
        c.sum_agg = True
        c.induct_pool = "minmax"
        c.edge_aux = True
        m = M(c)
        assert m.edge_head is not None
        x = torch.randint(0, 4, (2, 5, 4))
        E = torch.randint(0, 5, (2, 5, 5))
        mask = torch.ones(2, 5)
        loss = m.edge_recon_loss(x, E, mask)
        assert loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
    c0 = ModelConfigV2()
    assert ProtoMindV2(c0).edge_head is None


def test_graph_aux_reconstructs_nodes_too():
    for M in (ProtoMindV2, BaselineGraphTransformer):
        c = ModelConfigV2()
        c.sum_agg = True
        c.induct_pool = "minmax"
        c.edge_aux = "graph"
        m = M(c)
        assert m.edge_head.node is not None
        x = torch.randint(0, 4, (2, 5, 4))
        E = torch.randint(0, 5, (2, 5, 5))
        mask = torch.ones(2, 5)
        l_graph = m.edge_recon_loss(x, E, mask)
        m.edge_head.node = None
        l_edge = m.edge_recon_loss(x, E, mask)
        assert l_graph > l_edge  # node term (CE > 0) is added on top of the edge term


def test_fast_lora_episode_loo_runs():
    torch.manual_seed(0)
    c = ModelConfigV2()
    c.sum_agg = True
    c.induct_pool = "minmax"
    m = ProtoMindV2(c)
    m.eval()
    B, K, N = 4, 3, 5
    sx = torch.randint(0, 4, (B, K, N, 4))
    sy = sx.clone()
    sy[..., 1] = (sy[..., 1] + 1) % 4
    se = torch.randint(0, 5, (B, K, N, N))
    sm = torch.ones(B, K, N)
    for mode in ("split", "episode_loo"):
        r = m.adapt_on_surprise(sx, sy, se, sm, surprise_thresh=0.0, steps=8, lr=5e-3, holdout_mode=mode)
        assert r["reason"] in ("adapted", "insufficient_drop", "inconsistent_holdout")
        assert isinstance(r["accepted"], bool)


def test_nuisance_only_touches_unchanged_nodes_and_keeps_query():
    import numpy as np
    from env_graph.nuisance import add_support_nuisance, find_tolerant_rules
    d = torch.load("data_graph/smoke/val.pt", weights_only=True)
    sub = {k: v[:40] for k, v in d.items()}
    nz = add_support_nuisance(sub, np.random.default_rng(0), n_noisy_pairs=1)
    for k in ("query_x", "query_y", "clarify_y", "support_x", "meta_label"):
        assert torch.equal(nz[k], sub[k])
    diff = nz["support_y"] != sub["support_y"]
    assert torch.equal(diff, nz["support_noise"])
    unchanged = (sub["support_x"] == sub["support_y"]).all(-1, keepdim=True)
    assert bool((~diff | unchanged).all())  # noise only on nodes the rule leaves unchanged
    assert int(diff.any(-1).any(-1).sum(-1).max()) <= 1  # at most one noisy pair per episode
    i = int((sub["meta_label"] == 0).nonzero()[0])
    arr = [nz[k][i].numpy() for k in ("support_x", "support_y", "support_edges", "support_mask")]
    assert int(sub["rule_id"][i]) in find_tolerant_rules(*arr)


def test_noise_attr_no_params_and_outputs_scores():
    c = ModelConfigV2()
    c.sum_agg = True
    c.induct_pool = "minmax"
    a = ProtoMindV2(c)
    c2 = ModelConfigV2(**c.__dict__)
    c2.noise_attr = True
    b = ProtoMindV2(c2)
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    b.eval()
    B, K, N = 2, 3, 5
    sx = torch.randint(0, 4, (B, K, N, 4))
    out = b(sx, sx.clone(), torch.randint(0, 5, (B, K, N, N)), torch.ones(B, K, N),
            sx[:, 0], torch.randint(0, 5, (B, N, N)), torch.ones(B, N))
    assert out["support_noise_score"].shape == (B, K, N)
    assert float(out["support_noise_score"].min()) >= 0.0 and float(out["support_noise_score"].max()) <= 1.0


def test_noise_reinduce_last_restores_noise_when_rejected():
    torch.manual_seed(0)
    c = ModelConfigV2()
    c.sum_agg = True
    c.induct_pool = "minmax"
    c.noise_attr = True
    c.noise_reinduce_at = "last"
    m = ProtoMindV2(c)
    m.eval()
    B, K, N = 2, 3, 5
    sx = torch.randint(0, 4, (B, K, N, 4))
    sy = sx.clone()
    se = torch.randint(0, 5, (B, K, N, N))
    sm = torch.ones(B, K, N)
    orig_verify = m._verify_hypotheses
    calls = []

    def spy_verify(hyp_slots, *args, **kwargs):
        out = orig_verify(hyp_slots, *args, **kwargs)
        calls.append((m._last_noise.clone(), out[0].clone()))
        if len(calls) == m.default_steps + 1:
            # Force re-induction to look strictly worse so take.any() is False
            fake_errs = calls[-2][1] + 10.0
            m._last_noise = torch.full_like(m._last_noise, 0.777)
            return (fake_errs, *out[1:])
        return out

    m._verify_hypotheses = spy_verify
    out = m(sx, sy, se, sm, sx[:, 0], se[:, 0], sm[:, 0], use_memory=False)
    pre_reject_noise = calls[m.default_steps - 1][0]
    assert torch.allclose(out["support_noise_score"], pre_reject_noise)
    assert not torch.allclose(out["support_noise_score"], torch.full_like(pre_reject_noise, 0.777))
