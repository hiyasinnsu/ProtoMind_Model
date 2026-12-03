"""Tests for full-parameter ES-at-Scale (`arXiv:2509.24372`) optimization."""

from __future__ import annotations

import shutil
import sys
import threading
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import ProtoMindCore  # noqa: E402
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats  # noqa: E402
from scripts.train_es_at_scale import (  # noqa: E402
    _sample_eps,
    apply_es_update,
    apply_perturbed_weights,
    collect_target_specs,
    compute_anchor_penalty,
    evaluate_population_parallel,
    restore_base_weights,
    sample_stratified_batch,
    save_es_checkpoint,
)


def _build_tiny_agent():
    torch.manual_seed(42)
    tok = MinimalSubstitutionTokenizer.fit(
        ["abcdef あいうえお cat dog is are は が を に ？ ? . 。 \n"] * 4,
        vocab_size=96,
        min_freq=1,
    )
    lm = ProtoMindLM(
        len(tok), d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, ctx=32, dropout=0.0, n_prefix=4, arch="modern"
    )
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=32)
    mc = MetacognitiveController(d_model=32)
    stats = UnsupervisedLanguageStats(
        connectors=["は", "が", "is", "are"],
        topic_connectors=["は", "is"],
        rel_connectors=["を", "が"],
        neg_units=["ない", "not"],
        copula_endings=["です", "だよ"],
        wh_units=["何", "what"],
        question_endings=["？", "?"],
    )
    core = ProtoMindCore(init_transition=False)
    chat = UnifiedProtoMindChat(tok, lm, emb, proj, core, GrowingUnitTree(), stats, metacog=mc, device=torch.device("cpu"))
    return chat


def test_es_at_scale_mechanics_and_checkpoint(tmp_path: Path) -> None:
    agent = _build_tiny_agent()
    dev = torch.device("cpu")
    specs = collect_target_specs(agent, scope="full", sigma=0.01, alpha=0.005, sigma_mc=0.02, alpha_mc=0.01)

    # 1. Tied weights (`lm.emb.weight` == `lm.head.weight`) must be deduplicated cleanly
    names = [sp.name for sp in specs]
    assert "lm.emb.weight" in names
    assert "lm.head.weight" not in names
    assert len({id(sp.param) for sp in specs}) == len(specs)

    # 2. Perturb -> bit-exact restoration + antithetic cancellation
    apply_perturbed_weights(specs, seed=77, sign=+1.0, dev=dev)
    p0_plus = specs[0].param.detach().clone()
    apply_perturbed_weights(specs, seed=77, sign=-1.0, dev=dev)
    p0_minus = specs[0].param.detach().clone()
    assert ((p0_plus + p0_minus) * 0.5 - specs[0].master_cpu).abs().max().item() < 1e-6

    restore_base_weights(specs, dev)
    for sp in specs:
        assert (sp.param.detach() - sp.master_cpu).abs().max().item() == 0.0

    # 3. Decomposed ES update matches explicit dense formula and zero-variance tie skips cleanly
    before_sp0 = specs[0].master_cpu.clone()
    tie_res = apply_es_update(specs, [(10, 1.0, 7.0), (10, -1.0, 7.0), (11, 1.0, 7.0), (11, -1.0, 7.0)], dev)
    assert tie_res["updated"] is False and tie_res["reason"] == "skipped_zero_variance"
    assert (specs[0].master_cpu - before_sp0).abs().max().item() == 0.0

    members = [(10, 1.0, 9.0), (10, -1.0, 5.0), (11, 1.0, 6.0), (11, -1.0, 8.0)]
    rs = [r for _, _, r in members]
    mean_r = sum(rs) / 4.0
    std_r = (sum((r - mean_r) ** 2 for r in rs) / 4.0) ** 0.5
    explicit_delta = torch.zeros_like(before_sp0)
    for seed, sgn, rew in members:
        z = (rew - mean_r) / (std_r + 1e-8)
        explicit_delta.add_(_sample_eps(before_sp0.shape, seed, specs[0].idx, dev), alpha=z * sgn * specs[0].alpha / 4.0)

    upd_res = apply_es_update(specs, members, dev)
    assert upd_res["updated"] is True and upd_res["param_delta_l2"] > 0.0
    assert (specs[0].master_cpu - (before_sp0 + explicit_delta)).abs().max().item() < 1e-6
    assert (agent.lm.head.weight.detach() - agent.lm.emb.weight.detach()).abs().max().item() == 0.0

    # 4. Unjudged error & cap_reached pairs are excluded (NOT imputed as 5.0)
    sc_batch = [{"id": "s1", "lang": "en", "kind": "k", "user": "hi"}]
    members_meta = [
        {"seed": 1, "sign": 1.0, "rollouts": [{"trace": {"a": 1}, "reply": "ok1"}]},
        {"seed": 1, "sign": -1.0, "rollouts": [{"trace": {"a": 2}, "reply": "ok2"}]},
        {"seed": 2, "sign": 1.0, "rollouts": [{"trace": {"a": 3}, "reply": "bad"}]},
        {"seed": 2, "sign": -1.0, "rollouts": [{"trace": {"a": 4}, "reply": "good_twin"}]},
        {"seed": 3, "sign": 1.0, "rollouts": [{"trace": {"a": 5}, "reply": "cap"}]},
        {"seed": 3, "sign": -1.0, "rollouts": [{"trace": {"a": 6}, "reply": "cap_twin"}]},
    ]

    def _fake_judge(sc, ro, usage, lock, cap, *, no_judge=False):
        rtxt = ro["reply"]
        if rtxt == "bad":
            return {"score": None, "status": "unjudged_error", "reason": "timeout"}
        if rtxt == "cap":
            return {"score": None, "status": "cap_reached", "reason": "cap_reached"}
        return {"score": 8.0 if rtxt == "ok1" else 6.0, "status": "scored", "reason": "ok"}

    usage = {"calls": 0, "scored_calls": 0, "error_calls": 0, "cap_reached_calls": 0, "cache_hits": 0, "cost_usd": 0.0, "errors": 0}
    valid_m, stats_m = evaluate_population_parallel(
        members_meta, sc_batch, {}, usage, threading.Lock(), 1.0, max_workers=2, judge_fn=_fake_judge
    )
    assert [(s, sg) for s, sg, _ in valid_m] == [(1, 1.0), (1, -1.0)]
    assert stats_m["dropped_pairs_error"] == 1
    assert stats_m["dropped_pairs_cap"] == 1

    # 5. Stratified bilingual batch ensures JA & EN coverage
    b_pool = [
        {"id": f"j{i}", "lang": "ja", "kind": "abductive_hypothesis", "user": "u"} for i in range(6)
    ] + [
        {"id": f"e{i}", "lang": "en", "kind": "epistemic_probe", "user": "u"} for i in range(2)
    ]
    b_samp = sample_stratified_batch(b_pool, 4, __import__("random").Random(0))
    assert {"ja", "en"}.issubset({x["lang"] for x in b_samp})

    # 6. Saved full-precision fp32 checkpoint reloads cleanly
    init_dir = tmp_path / "init"
    out_dir = tmp_path / "out"
    out_ctrl = tmp_path / "out_ctrl"
    agent.save(init_dir)
    save_es_checkpoint(agent, specs, init_dir, out_dir, scope="full")
    loaded = UnifiedProtoMindChat.load(out_dir, device="cpu")
    assert next(loaded.lm.parameters()).dtype == torch.float32
    assert (loaded.lm.emb.weight.detach() - before_sp0 - explicit_delta).abs().max().item() < 1e-6

    # 7. scope='control' collects only metacog + control embedder slots and preserves init model.pt byte-for-byte
    ctrl_specs = collect_target_specs(agent, scope="control", sigma=0.003, alpha=0.0015, sigma_mc=0.006, alpha_mc=0.003)
    assert ctrl_specs and all(
        sp.name.startswith("metacog.") or sp.name.startswith("embedder.") for sp in ctrl_specs
    )
    assert not any(sp.name.startswith("lm.") or sp.name.startswith("embedder.mlp") for sp in ctrl_specs)
    save_es_checkpoint(agent, ctrl_specs, init_dir, out_ctrl, scope="control")
    assert (out_ctrl / "model.pt").read_bytes() == (init_dir / "model.pt").read_bytes()

    # 8. Anti-forgetting hinge penalty & personality layer persistence across save_es_checkpoint
    assert compute_anchor_penalty(1.8, 1.8, 1.5, 1.5, 8.0, 10.0) == 0.0
    assert compute_anchor_penalty(1.7, 1.8, 1.4, 1.5, 8.0, 10.0) == 0.0
    pen = compute_anchor_penalty(1.9, 1.8, 1.6, 1.5, 8.0, 10.0)
    assert abs(pen - 1.8) < 1e-6

    out_pers = tmp_path / "out_pers"
    agent.load_personality("My favorite drink is coffee.", doc_id="personality_seed")
    for p in agent.extractor.extract_propositions("Otters use rocks.", speaker_id=0, turn_id=1, doc_id="chat", core=agent.core):
        agent.core.step(p)
    save_es_checkpoint(agent, specs, init_dir, out_pers, scope="full")
    loaded_pers = UnifiedProtoMindChat.load(out_pers, device="cpu")
    lc_p = loaded_pers.core.ltm.layer_counts()
    assert lc_p["personality"] >= 1 and lc_p["episodic"] == 0 and lc_p["knowledge"] == 0, lc_p

    shutil.rmtree(out_pers)
    shutil.rmtree(out_ctrl)
    shutil.rmtree(out_dir)
    shutil.rmtree(init_dir)
