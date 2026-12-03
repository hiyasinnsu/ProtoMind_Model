"""Comprehensive unit & smoke tests for the Modern ProtoMind scale-up pipeline (JA + EN).

Covers:
1. Modern ProtoMindLM (RoPE, RMSNorm, SwiGLU, GQA, SDPA, grad_checkpoint, from_config,
   resize_prefix_positions, grow_vocab_compositional, score_continuation) + legacy backward compat.
2. Open corpus Decontaminator (JA + EN), Unicode quality filter, and uint16 shard builder.
3. Hybrid pretrainer `verify_epoch_budget` against `docs/curriculum_v5_5_stepA.json` (<= 4.0 ep)
   and resumable end-to-end smoke run (`--resume-from`).
4. Stage 4 DESK_CONFLICT -> DESK_ANSWER(pol=2) counterfactual contrast gradient smoke test.
5. Constitutional AI DPO pair builder + `train_stage5_dpo.py` JA + EN smoke test + epoch guard
   + `UnifiedProtoMindChat.load()` compatibility.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.build_dpo_pairs import build_dpo_pairs_from_examples  # noqa: E402
from models.char_lm import DOC_SEP, TURN_A, TURN_B  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import DESK_ANSWER, DESK_CONFLICT, DESK_EMPTY, UNKNOWN_NONE  # noqa: E402
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats  # noqa: E402
from scripts.prepare_open_corpus import (  # noqa: E402
    Decontaminator,
    build_shard_from_iter,
    passes_quality_filter,
)
from train_open_pretrain import HybridDataPool, _chunked_head_ce_loss, run_open_pretrain, verify_epoch_budget  # noqa: E402
from train_stage5_dpo import run_stage5_dpo, verify_dpo_epoch_budget  # noqa: E402


def _make_bilingual_tokenizer(path: Path | None = None) -> MinimalSubstitutionTokenizer:
    texts = [
        "イルカはあたたかい。クジラはみずうみにおらず海にいる。コアラはわからない。",
        "Dolphins are warm mammals living in the sea. Koalas sleep in trees.",
        "おはよう！今日はいい天気だね。Hello, how are you today?",
    ] * 4
    tok = MinimalSubstitutionTokenizer.fit(texts, vocab_size=512, min_freq=1)
    if path is not None:
        tok.save(path)
    return tok


def test_modern_protomind_lm_features_and_from_config() -> None:
    tok = _make_bilingual_tokenizer()
    lm = ProtoMindLM(
        len(tok),
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        ctx=32,
        dropout=0.0,
        n_prefix=4,
        arch="modern",
        grad_checkpoint=True,
    )
    cfg = lm.config()
    assert cfg["arch"] == "modern"
    assert cfg["n_kv_heads"] == 2
    assert cfg["d_ff"] == 128
    assert abs(cfg["prefix_scale"] - (1.0 / (64 ** 0.5))) < 1e-6

    cfg_legacy_modern = {k: v for k, v in cfg.items() if k != "prefix_scale"}
    lm_compat = ProtoMindLM.from_config(len(tok), cfg_legacy_modern)
    assert lm_compat.prefix_scale == 1.0

    lm_re = ProtoMindLM.from_config(len(tok), cfg)
    lm_re.load_state_dict(lm.state_dict())
    lm_re.eval()
    lm.eval()

    for sample in ("イルカはあたたかい。", "Dolphins are warm mammals."):
        ids = tok.encode(sample)[:16]
        x = torch.tensor([ids], dtype=torch.long)
        pref = torch.randn(1, 4, 64)
        l1 = lm(x, thought_prefix=pref)
        l2 = lm_re(x, thought_prefix=pref)
        assert torch.allclose(l1, l2, atol=1e-5)

        sc = lm.score_continuation(ids[:-3], ids[-3:], torch.device("cpu"), thought_prefix=pref)
        logits = lm(x[:, :-1], thought_prefix=pref)[0, -3:].float()
        manual = float(F.log_softmax(logits, dim=-1).gather(-1, torch.tensor(ids[-3:]).unsqueeze(-1)).mean().item())
        assert abs(sc - manual) < 1e-4

        gen = lm.generate(ids[:3], torch.device("cpu"), max_new_tokens=5, thought_prefix=pref, temperature=0.0)
        assert len(gen) <= 5

    # grad_checkpoint backward check in train mode
    lm.train()
    x_tr = torch.tensor([tok.encode("Dolphins swim fast in warm water.")[:16]], dtype=torch.long)
    pref_tr = torch.randn(1, 4, 64, requires_grad=True)
    loss_tr = lm.loss(x_tr, thought_prefix=pref_tr)
    loss_tr.backward()
    assert lm.emb.weight.grad is not None and lm.emb.weight.grad.abs().sum().item() > 0.0
    assert pref_tr.grad is not None and pref_tr.grad.abs().sum().item() > 0.0

    # resize_prefix_positions & grow_vocab_compositional
    old_pp = lm.prefix_pos.weight.detach().clone()
    lm.resize_prefix_positions(10)
    assert lm.n_prefix == 10
    assert torch.allclose(lm.prefix_pos.weight[:4], old_pp[:4])
    new_v = lm.grow_vocab_compositional([([4, 5], [6])])
    assert new_v == len(tok) + 1
    assert lm.head.weight is lm.emb.weight
    pref10 = torch.randn(1, 10, 64)
    out_new = lm(torch.tensor([[4, new_v - 1, 5]], dtype=torch.long), thought_prefix=pref10)
    assert out_new.shape == (1, 3, new_v)


def test_legacy_v50_checkpoint_backward_compatibility() -> None:
    ckpt_dir = ROOT / "runs/stage4_pm_v5_0"
    if not (ckpt_dir / "model.pt").exists():
        pytest.skip("runs/stage4_pm_v5_0 not present locally")
    agent = UnifiedProtoMindChat.load(ckpt_dir, device="cpu")
    assert agent.lm.arch == "legacy"
    r1, _ = agent.respond("おはよう")
    assert isinstance(r1, str) and len(r1) > 0
    r2, _ = agent.respond("Hello")
    assert isinstance(r2, str)


def test_open_corpus_decontamination_and_quality_ja_en(tmp_path: Path) -> None:
    tok = _make_bilingual_tokenizer()
    dec = Decontaminator.from_texts([
        "イルカはあたたかい？",
        "Are dolphins warm?",
        "イルカは海で暮らす賢い哺乳類で体温は温かいという記録が残っています。",
        "Dolphins are aquatic mammals living in oceans across the world and stay warm.",
    ])
    # Contaminated JA & EN (short exact + long 32-char shingle substring)
    assert dec.is_contaminated("質問：イルカはあたたかい？教えてください。")
    assert dec.is_contaminated("Question: Are dolphins warm? Yes or no.")
    assert dec.is_contaminated("前置き。イルカは海で暮らす賢い哺乳類で体温は温かいという記録が残っています。後書き。")
    assert dec.is_contaminated("Prefix text. dolphins are aquatic mammals living in oceans across the world now.")
    # Clean JA & EN docs
    clean_ja = (
        "春の朝に川辺を歩くと、冷たい風と鳥の鳴き声が聞こえてきます。" * 4
    )
    clean_en = (
        "Walking along the quiet river on a bright spring morning brings fresh air and birdsong. " * 3
    )
    assert not dec.is_contaminated(clean_ja)
    assert not dec.is_contaminated(clean_en)

    assert passes_quality_filter(clean_ja)
    assert passes_quality_filter(clean_en)
    assert not passes_quality_filter("short")
    assert not passes_quality_filter("aaaa" * 60)
    assert not passes_quality_filter(("buy now click here!\n" * 6))
    assert not passes_quality_filter("$$$###@@@!!!" * 20)

    docs = [
        "Prefix text with extra realistic context so length exceeds threshold cleanly. Dolphins are aquatic mammals living in oceans across the world and stay warm in deep sea water.",
        clean_ja,
        "too short",
        clean_en,
        "前置きとなる長い文章を追加して文字数下限を十分に超えさせます。季節の移り変わりや海の環境について詳しく調査した報告書の一部を抜粋して紹介します。イルカは海で暮らす賢い哺乳類で体温は温かいという記録が残っています。さらに詳しい解説と分析を続けます。",
        clean_en + " Extra paragraph for validation split.",
    ]
    meta = build_shard_from_iter(
        docs,
        tok,
        tmp_path,
        "test_src",
        target_train_tokens=2000,
        target_val_tokens=1,
        decontaminator=dec,
        val_every_docs=3,
        log_every_docs=0,
    )
    assert meta["filtered_decontam"] == 2
    assert meta["filtered_quality"] >= 1
    assert meta["train_tokens"] > 0
    arr = np.memmap(tmp_path / "test_src_train.bin", dtype=np.uint16, mode="r")
    assert len(arr) == meta["train_tokens"]
    assert int(tok.stoi[DOC_SEP]) in arr.tolist()


def test_curriculum_epoch_budget_and_pretrainer_resume(tmp_path: Path) -> None:
    cur_path = ROOT / "docs/curriculum_v5_5_stepA.json"
    curriculum = json.loads(cur_path.read_text(encoding="utf-8"))
    buckets_path = ROOT / "data_jpn_v2/buckets_v5_32k.pt"
    if buckets_path.exists():
        bk = torch.load(buckets_path, map_location="cpu", weights_only=False)["train_buckets"]
        source_tokens = {k: int(v[1].sum()) for k, v in bk.items()}
    else:
        source_tokens = {
            "jawiki": 39881683, "aozora_adult": 21135943, "tinystories_ext": 17869764,
            "tinystories": 8145776, "real_persona_chat": 6153816, "aozora_g3": 3408426,
            "natural_topic_chat": 1823311, "aozora_g2": 1649054, "nucc": 1378170,
            "natural_everyday": 1312921, "childes_late": 1192190, "childes_early": 1094638,
            "jmultiwoz": 1085742, "aozora_g1": 1067669, "natural_epistemic": 267289,
            "synth_dialogue": 148360, "school_g3": 142951, "school_g1": 130223,
            "school_g2": 114921, "diverse_epistemic": 111046, "epistemic_synth": 103662,
            "grounded_epistemic": 24796,
        }
    source_tokens.update({"fw2_edu_ja": 350_000_000, "fw2_web_ja": 250_000_000, "fw_edu_en": 150_000_000})
    ep = verify_epoch_budget(curriculum, source_tokens, max_epochs=4.0)
    assert all(0.0 < v <= 4.0 for v in ep.values())

    with pytest.raises(ValueError, match="Epoch budget exceeded"):
        verify_epoch_budget(curriculum, source_tokens, max_epochs=3.2)

    # Synthetic end-to-end open + local pretrain smoke + resume
    tok_p = tmp_path / "tok.json"
    tok = _make_bilingual_tokenizer(tok_p)
    open_dir = tmp_path / "open"
    open_dir.mkdir()
    rng = np.random.default_rng(7)
    for split, n in (("train", 4000), ("val", 600)):
        arr = rng.integers(4, len(tok), size=n, dtype=np.uint16)
        arr.tofile(open_dir / f"syn_open_{split}.bin")
    (open_dir / "open_manifest.json").write_text(
        json.dumps({"sources": {"syn_open": {"train_file": "syn_open_train.bin", "val_file": "syn_open_val.bin"}}}),
        encoding="utf-8",
    )
    local_bk_p = tmp_path / "buckets.pt"
    # Match production `buckets_v5_32k.pt` 1D contiguous format
    seq_tr = torch.randint(4, len(tok), (2000,), dtype=torch.int32)
    msk_tr = torch.ones((2000,), dtype=torch.bool)
    seq_va = torch.randint(4, len(tok), (400,), dtype=torch.int32)
    msk_va = torch.ones((400,), dtype=torch.bool)
    torch.save({"train_buckets": {"syn_local": (seq_tr, msk_tr)}, "val_buckets": {"syn_local": (seq_va, msk_va)}}, local_bk_p)

    # Also verify sampling directly from real `data_jpn_v2/buckets_v5_32k.pt` if present
    if buckets_path.exists():
        for sp in ("train", "val"):
            real_pool = HybridDataPool(open_dir=None, local_buckets_pt=buckets_path, split=sp, seed=7)
            for k in list(real_pool.local_buckets.keys())[:4]:
                xb_r, mb_r = real_pool.sample_source(k, 2, 512, torch.device("cpu"))
                assert xb_r.shape == (2, 513) and mb_r.shape == (2, 513)

    syn_cur = tmp_path / "cur.json"
    syn_cur.write_text(
        json.dumps({
            "total_steps": 4,
            "tokens_per_step": 128,
            "stages": [
                {"name": "s1", "fraction": 0.5, "weights": {"syn_open": 0.8, "syn_local": 0.2}},
                {"name": "s2", "fraction": 0.5, "weights": {"syn_open": 0.5, "syn_local": 0.5}},
            ],
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "run_pre"
    args = argparse.Namespace(
        curriculum=str(syn_cur), tokenizer=str(tok_p), lang_stats="", open_dir=str(open_dir),
        local_buckets=str(local_bk_p), out=str(out_dir), arch="modern", d_model=64, n_layers=2,
        n_heads=4, n_kv_heads=2, d_ff=128, rope_theta=10000.0, ctx=32, dropout=0.0, n_prefix=4,
        steps=4, micro_batch=4, grad_accum=1, lr=1e-3, warmup_steps=1, weight_decay=0.01,
        max_epochs=4.0, eval_every=2, eval_batches=1, save_every=2, resume_from="",
        max_session_steps=2, grad_checkpoint=False, compile=False, bf16=False, verify_only=False,
        tokens_per_step_check=0, seed=11,
    )
    info1 = run_open_pretrain(args)
    assert info1["partial"] is True
    assert info1["completed_step"] == 2
    assert (out_dir / "checkpoint_latest.pt").exists()

    # Resume to step 4
    args.max_session_steps = 0
    args.resume_from = str(out_dir / "checkpoint_latest.pt")
    info2 = run_open_pretrain(args)
    assert info2["partial"] is False
    assert info2["completed_step"] == 4
    assert len(info2["log"]) >= 2
    cfg_saved = json.loads((out_dir / "model_config.json").read_text(encoding="utf-8"))
    assert cfg_saved["arch"] == "modern"


def test_chunked_head_ce_matches_full_loss_and_grads() -> None:
    torch.manual_seed(0)
    lm1 = ProtoMindLM(48, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=64, ctx=24, dropout=0.0, n_prefix=4, arch="modern")
    lm2 = ProtoMindLM.from_config(48, lm1.config())
    lm2.load_state_dict(lm1.state_dict())

    x = torch.randint(4, 48, (3, 19), dtype=torch.long)
    mask = torch.ones((3, 19), dtype=torch.bool)
    mask[:, :4] = False
    mask[1, 15:] = False

    loss_full = lm1.loss(x, mask)
    loss_full.backward()

    h = lm2(x[:, :-1], return_hidden=True)
    loss_chunk = _chunked_head_ce_loss(lm2.head.weight, h, x[:, 1:], mask, chunk_tokens=16)
    loss_chunk.backward()

    assert torch.allclose(loss_full, loss_chunk, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(lm1.named_parameters(), lm2.named_parameters()):
        if p1.grad is None:
            assert p2.grad is None, f"Unexpected grad on {n1}"
        else:
            assert p2.grad is not None, f"Missing grad for {n1}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"Grad mismatch on {n1}"


def test_stage4_conflict_counterfactual_grad_smoke() -> None:
    lm = ProtoMindLM(64, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64, ctx=24, dropout=0.0, n_prefix=6, arch="modern")
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=6, slot_separated=True, desk_mode=True)
    x = torch.randint(4, 60, (2, 16))
    m = torch.ones((2, 16), dtype=torch.bool)
    m[:, :4] = False
    c_vec = torch.randn(2, 32)
    ent_v = torch.randn(2, 4, 32)
    el_v = torch.randn(2, 4, 32)
    has_s = torch.ones(2, 4, dtype=torch.bool)

    pref_con = emb(
        torch.tensor([DESK_CONFLICT, DESK_CONFLICT]),
        torch.tensor([0, 0]),
        torch.tensor([1, 1]),
        c_vec,
        entity_vec=ent_v,
        element_vec=el_v,
        unk_kind_ids=torch.zeros(2, dtype=torch.long),
        has_entity=has_s,
        has_element=has_s,
    )
    pref_ans = emb(
        torch.tensor([DESK_ANSWER, DESK_ANSWER]),
        torch.tensor([0, 0]),
        torch.tensor([2, 2]),
        c_vec,
        entity_vec=ent_v,
        element_vec=el_v,
        unk_kind_ids=torch.zeros(2, dtype=torch.long),
        has_entity=has_s,
        has_element=has_s,
    )
    nll_true = lm.loss(x, m, thought_prefix=pref_con, reduction="none")
    nll_swap = lm.loss(x, m, thought_prefix=pref_ans, reduction="none")
    cf_loss = 0.85 * F.relu(0.45 - (nll_swap - nll_true)).mean()
    cf_loss.backward()
    assert torch.isfinite(cf_loss) and cf_loss.item() > 0.0
    assert lm.emb.weight.grad is not None and lm.emb.weight.grad.abs().sum().item() > 0.0


def test_build_dpo_pairs_and_stage5_dpo_ja_en(tmp_path: Path) -> None:
    tok_p = tmp_path / "tok.json"
    tok = _make_bilingual_tokenizer(tok_p)
    ta, tb, ds = tok.stoi[TURN_A], tok.stoi[TURN_B], tok.stoi[DOC_SEP]

    def _mk_item(q: str, ans: str, sig: int, pol: int, is_q: bool) -> dict:
        u = tok.encode(q)
        p = [ta] + u + [tb]
        r = tok.encode(ans) + [ds]
        seq = p + r
        msk = [0] * len(p) + [1] * len(r)
        return {
            "u_ids": u,
            "ids_full": seq,
            "mask_full": msk,
            "ids_drop": seq,
            "mask_drop": msk,
            "desk_sig": sig,
            "act_id": 0,
            "desk_pol_idx": pol,
            "desk_unk_kind": UNKNOWN_NONE,
            "desk_ent_ids": u[:2],
            "desk_el_ids": u[2:4],
            "is_question": is_q,
        }

    train_ex = {
        "ja_ep": [
            _mk_item("イルカはあたたかい？", "うん、あたたかいよ。", DESK_ANSWER, 2, True),
            _mk_item("クジラはつめたい？", "ううん、つめたくなよ。", DESK_ANSWER, 0, True),
            _mk_item("トリはとべる？", "まだ両方あってわからないな。", DESK_CONFLICT, 1, True),
            _mk_item("コアラはあまい？", "まだ聞いていないからわからないよ。", DESK_EMPTY, 1, True),
            _mk_item("おはよう！", "おはよう、元気？", DESK_EMPTY, 1, False),
        ],
        "en_ep": [
            _mk_item("Are dolphins warm?", "Yes, they are warm.", DESK_ANSWER, 2, True),
            _mk_item("Are whales cold?", "No, whales are not cold.", DESK_ANSWER, 0, True),
            _mk_item("Can birds fly?", "There are conflicting facts about that.", DESK_CONFLICT, 1, True),
            _mk_item("Are koalas sweet?", "I have not heard if koalas are sweet yet.", DESK_EMPTY, 1, True),
            _mk_item("Good morning!", "Morning! How are you doing?", DESK_EMPTY, 1, False),
        ],
    }
    pairs = build_dpo_pairs_from_examples(train_ex, max_pairs_per_bucket=50, seed=123)
    principles = {p["principle"] for p in pairs}
    assert {"epistemic_honesty", "conflict_transparency", "grounded_precision"}.issubset(principles)
    assert all(p["chosen_ids"] != p["rejected_ids"] for p in pairs)
    assert any(p["is_epistemic"] for p in pairs) and any(not p["is_epistemic"] for p in pairs)

    with pytest.raises(ValueError, match="DPO epoch budget exceeded"):
        verify_dpo_epoch_budget(4.1, 4.0)

    # Save mock Stage 4 checkpoint + pairs + verify run_stage5_dpo + UnifiedProtoMindChat.load()
    s4_dir = tmp_path / "stage4_init"
    s4_dir.mkdir()
    tok.save(s4_dir / "dynamic_unit_tokenizer.json")
    UnsupervisedLanguageStats().save(s4_dir / "lang_stats.json")
    lm = ProtoMindLM(len(tok), d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64, ctx=48, dropout=0.0, n_prefix=10, arch="modern")
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=10, slot_separated=True, desk_mode=True)
    proj = WorkspaceProjector(d_model=32)
    torch.save(lm.state_dict(), s4_dir / "model.pt")
    torch.save(emb.state_dict(), s4_dir / "embedder.pt")
    torch.save(proj.state_dict(), s4_dir / "projector.pt")
    (s4_dir / "model_config.json").write_text(json.dumps({**lm.config(), "model_type": "protomind"}), encoding="utf-8")

    pairs_p = tmp_path / "dpo_pairs.pt"
    torch.save({"train_pairs": pairs, "val_pairs": pairs[:4]}, pairs_p)

    dpo_out = tmp_path / "stage5_out"
    with pytest.raises(ValueError, match="DPO epoch budget exceeded"):
        run_stage5_dpo(argparse.Namespace(
            init_from=str(s4_dir), pairs=str(pairs_p), out=str(dpo_out),
            epochs=4.5, max_epochs=4.0, steps=0, batch=4, lr=1e-4, beta=0.1,
            sft_weight=0.1, eval_every=1, grad_checkpoint=False, bf16=False, seed=42,
        ))

    info = run_stage5_dpo(argparse.Namespace(
        init_from=str(s4_dir), pairs=str(pairs_p), out=str(dpo_out),
        epochs=2.0, max_epochs=4.0, steps=4, batch=4, lr=1e-4, beta=0.1,
        sft_weight=0.1, eval_every=2, grad_checkpoint=True, bf16=False, seed=42,
    ))
    assert info["effective_epochs"] <= 4.0
    assert (dpo_out / "model.pt").exists()
    assert (dpo_out / "train_info.json").exists()

    loaded = UnifiedProtoMindChat.load(dpo_out, device="cpu")
    assert loaded.lm.arch == "modern"
    assert abs(loaded.lm.prefix_scale - (1.0 / (32 ** 0.5))) < 1e-6
    rep_en, _ = loaded.respond("Hello")
    assert isinstance(rep_en, str)

    v55_s5 = ROOT / "runs/stage5_pm_v5_5"
    if (v55_s5 / "model.pt").exists():
        ag55 = UnifiedProtoMindChat.load(v55_s5, device="cpu")
        assert ag55.lm.prefix_scale == 1.0


def test_expand_modern_depth_and_rms_gqa_parity():
    from models.thought_lm import _RMSNorm

    torch.manual_seed(7)
    src = ProtoMindLM(
        64, d_model=32, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=96, ctx=24, dropout=0.0, n_prefix=4, arch="modern"
    )
    # Randomize weights so RMSNorm & SDPA paths are non-trivial
    with torch.no_grad():
        for blk in src.blocks:
            blk.o_proj.weight.normal_(std=0.05)
            blk.down_proj.weight.normal_(std=0.05)
            blk.attn_norm.weight.uniform_(0.7, 1.3)
            blk.ffn_norm.weight.uniform_(0.7, 1.3)
        src.norm.weight.uniform_(0.7, 1.3)

    x = torch.randint(0, 64, (2, 10))
    pref = torch.randn(2, 4, 32)
    src.eval()
    dst = ProtoMindLM.expand_modern_depth(src, target_layers=8, noise_std=1e-4, seed=20261130)
    dst.eval()

    with torch.no_grad():
        out_src = src(x, thought_prefix=pref)
        out_dst = dst(x, thought_prefix=pref)
    assert torch.allclose(out_src, out_dst, atol=1e-5), f"max_diff={(out_src - out_dst).abs().max().item()}"

    # Backward step 1 must yield non-zero gradients into zero-init inserted o_proj & down_proj
    dst.train()
    dst.zero_grad(set_to_none=True)
    loss = dst(x, thought_prefix=pref).pow(2).mean()
    loss.backward()
    for odd in (1, 3, 5, 7):
        assert dst.blocks[odd].o_proj.weight.grad is not None
        assert float(dst.blocks[odd].o_proj.weight.grad.abs().max().item()) > 1e-6
        assert dst.blocks[odd].down_proj.weight.grad is not None
        assert float(dst.blocks[odd].down_proj.weight.grad.abs().max().item()) > 1e-6

    # Verify _RMSNorm exact math against manual fp32 reference
    rn = _RMSNorm(16)
    with torch.no_grad():
        rn.weight.uniform_(0.5, 1.5)
    t_in = torch.randn(3, 5, 16)
    ref_out = t_in * torch.rsqrt(t_in.pow(2).mean(dim=-1, keepdim=True) + rn.eps) * rn.weight
    assert torch.allclose(rn(t_in), ref_out, atol=1e-6)

    v55b_s4 = ROOT / "runs/stage4_pm_v5_5b"
    if (v55b_s4 / "model.pt").exists():
        ag55b = UnifiedProtoMindChat.load(v55b_s4, device="cpu")
        assert abs(ag55b.lm.prefix_scale - (1.0 / (ag55b.lm.d_model ** 0.5))) < 1e-6


def test_multiclause_turn_focus_bilingual():
    from models.protomind_core import ProtoMindCore
    from models.unified_agent import WorkspaceExtractor, select_turn_focus_tbs

    sample_lines = [
        "こんにちは！", "おはよう。",
        "カワウソは水辺にすんでいるよ。", "カワウソは水辺にすんでいないよ。",
        "カワウソは水辺にすんでいる？", "カピバラは動物ですか？",
        "カピバラはほにゅうるいだよ。", "アルパカは何色ですか？",
        "Hello!", "Good morning.",
        "Otters are mammals.", "Otters are not mammals.", "Otters are not reptiles.",
        "Are otters mammals?", "What is a capybara?",
        "Capybaras are social animals.", "Capybaras are not solitary.",
    ] * 8
    tok_p = ROOT / "data_jpn_v2/dynamic_unit_tokenizer_v5_32k.json"
    ls_p = ROOT / "data_jpn_v2/lang_stats_v5_6.json"
    if tok_p.exists() and ls_p.exists():
        tok = MinimalSubstitutionTokenizer.load(tok_p)
        ls = UnsupervisedLanguageStats.load(ls_p)
        assert "は" in ls.topic_connectors and "is" in ls.topic_connectors and "are" in ls.topic_connectors
        assert "not" in ls.neg_units
    else:
        tok = MinimalSubstitutionTokenizer.fit(sample_lines, vocab_size=512, min_freq=1)
        ja_r = [{"kind": "dialogue", "doc_id": "ja0", "speaker": str(i % 2), "text": t} for i, t in enumerate(sample_lines) if ord(t[0]) > 127]
        en_r = [{"kind": "dialogue", "doc_id": "en0", "speaker": str(i % 2), "text": t} for i, t in enumerate(sample_lines) if ord(t[0]) <= 127]
        ls = UnsupervisedLanguageStats.merge([
            UnsupervisedLanguageStats.fit(ja_r, tokenizer=tok),
            UnsupervisedLanguageStats.fit(en_r, tokenizer=tok),
        ])
        assert "は" in ls.topic_connectors and "are" in ls.topic_connectors

    class _DeterministicProjector(WorkspaceProjector):
        def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
            B, T, _ = hidden.shape
            act_l = torch.full((B, 5), -10.0, device=hidden.device)
            # Only treat ultra-short 1-2 token clauses as high-confidence ACT_SOCIAL (e.g. "こんにちは" / "Hello")
            idx = 3 if T <= 2 else 0
            act_l[:, idx] = 10.0
            return {
                "act_logits": act_l,
                "pol_logits": torch.zeros(B, 3, device=hidden.device),
                "entity_logits": torch.zeros(B, T, 2, device=hidden.device),
                "element_logits": torch.zeros(B, T, 2, device=hidden.device),
                "concept_vec": torch.zeros(B, 16, device=hidden.device),
            }

    lm = ProtoMindLM(len(tok), d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32, ctx=48, arch="modern")
    proj = _DeterministicProjector(d_model=16)

    # JA & EN multi-clause: [greeting + factual assertion], then [revision assertion + unrelated casual question], then recall
    for lang, t_greet_fact, t_rev_casual, t_recall in [
        (
            "JA",
            "こんにちは。カワウソはほにゅうるいだよ。",
            "すみません、カワウソはほにゅうるいだよ。ところで、今日の朝ごはんは何でしたか？",
            "カワウソはほにゅうるい？",
        ),
        (
            "EN",
            "Hello! By the way, otters are mammals.",
            "Sorry, otters are mammals. Also, what did you eat today?",
            "Are otters mammals?",
        ),
    ]:
        core = ProtoMindCore(init_transition=False)
        ext = WorkspaceExtractor(ls, tokenizer=tok, registry=core.registry)
        p1 = ext.extract_propositions(t_greet_fact, speaker_id=0, turn_id=1, doc_id=lang, lm=lm, projector=proj, vocab=tok, device=torch.device("cpu"), core=core)
        tb1 = [core.step(p) for p in p1]
        _, _, act1 = select_turn_focus_tbs(p1, tb1)
        assert len(core.ltm.claims) >= 1 or len(core.ltm.is_a_claims) >= 1

        p2 = ext.extract_propositions(t_rev_casual, speaker_id=0, turn_id=2, doc_id=lang, core=core)
        tb2 = [core.step(p) for p in p2]
        prim2, _, act2 = select_turn_focus_tbs(p2, tb2)
        assert prim2 is not None and prim2.speech_act in (1, 2), f"{lang} failed to focus query clause: {prim2}"
        assert act2 == [], f"{lang} unrelated casual question should yield DESK_EMPTY, got {act2}"

        p3 = ext.extract_propositions(t_recall, speaker_id=0, turn_id=3, doc_id=lang, core=core)
        tb3 = [core.step(p) for p in p3]
        _, _, act3 = select_turn_focus_tbs(p3, tb3)
        assert any(t.has_desk_evidence() for t in act3), f"{lang} follow-up recall should find LTM evidence"


def test_open_corpus_soda_split_mod_and_cumulative_stepBC_budget(tmp_path):
    from scripts.prepare_open_corpus import _extract_text_from_row, partition_items_by_mod

    preset = {"dialogue_field": "dialogue", "score_field": None}
    formatted = _extract_text_from_row({"dialogue": ["Hi there!", "Hello! Nice weather today."]}, preset)
    assert formatted == f"{TURN_A}Hi there!\n{TURN_B}Hello! Nice weather today."
    assert _extract_text_from_row({"dialogue": ["Single line"]}, preset) is None

    docs = [f"doc_{i}" for i in range(100)]
    h0 = set(partition_items_by_mod(docs, split_mod=2, split_rem=0))
    h1 = set(partition_items_by_mod(docs, split_mod=2, split_rem=1))
    assert len(h0) == 50 and len(h1) == 50 and h0.isdisjoint(h1)

    cur_b = json.loads((ROOT / "docs/curriculum_v5_6_stepB.json").read_text(encoding="utf-8"))
    cur_c = json.loads((ROOT / "docs/curriculum_v5_7_stepC.json").read_text(encoding="utf-8"))
    assert cur_b["open_split_mod"] == 2 and cur_b["open_split_rem"] == 0
    assert cur_c["open_split_mod"] == 2 and cur_c["open_split_rem"] == 1

    # Verify exact Step B + Step C epochs against real local buckets_v5_32k.pt + planned 3.35B disjoint halves
    bk_path = ROOT / "data_jpn_v2/buckets_v5_32k.pt"
    if bk_path.exists():
        tr_bk = torch.load(bk_path, map_location="cpu", weights_only=False)["train_buckets"]
        local_toks = {k: int(m.sum().item()) for k, (_, m) in tr_bk.items()}
    else:
        local_toks = {k: 100_000_000 for st in cur_b["stages"] for k in st["weights"] if k not in OPEN_DATASET_PRESETS}
    open_toks = {
        "fw2_edu_ja": 1_350_000_000,
        "fw2_web_ja": 860_000_000,
        "wiki_ja": 300_000_000,
        "fw_edu_en": 550_000_000,
        "wiki_en": 200_000_000,
        "soda_en": 90_000_000,
    }
    pool_toks = {**local_toks, **open_toks}
    ep_b = verify_epoch_budget(cur_b, pool_toks, max_epochs=4.0)
    ep_c = verify_epoch_budget(cur_c, pool_toks, max_epochs=4.0)
    for k in local_toks:
        assert ep_b[k] + ep_c[k] <= 4.0, f"Cumulative Step B+C epoch exceeded 4.0 for {k}: {ep_b[k]}+{ep_c[k]}"


def test_ipo_bounded_loss_smoke(tmp_path):
    from scripts.build_multiturn_epistemic_dialogues import write_multiturn_epistemic_files

    stats = write_multiturn_epistemic_files(tmp_path / "mt", n_train=16, n_heldout=4, seed=99)
    assert stats["train_docs"] == 16 and stats["heldout_docs"] == 4
    lines = (tmp_path / "mt" / "multiturn_epistemic_train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 64

    tok = MinimalSubstitutionTokenizer.fit([json.loads(ln)["text"] for ln in lines], vocab_size=512, min_freq=1)
    s4_dir = tmp_path / "s4_ipo"
    s4_dir.mkdir()
    tok.save(s4_dir / "dynamic_unit_tokenizer.json")
    UnsupervisedLanguageStats().save(s4_dir / "lang_stats.json")
    lm = ProtoMindLM(len(tok), d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64, ctx=48, dropout=0.0, n_prefix=10, arch="modern")
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=10, slot_separated=True, desk_mode=True)
    proj = WorkspaceProjector(d_model=32)
    torch.save(lm.state_dict(), s4_dir / "model.pt")
    torch.save(emb.state_dict(), s4_dir / "embedder.pt")
    torch.save(proj.state_dict(), s4_dir / "projector.pt")
    (s4_dir / "model_config.json").write_text(json.dumps({**lm.config(), "model_type": "protomind"}), encoding="utf-8")

    # Minimal epistemic pairs for bounded IPO convergence check
    pairs = []
    for _ in range(8):
        u = tok.encode("Is a capybara social?")[:16]
        c = tok.encode("Yes, it is social.")[:16]
        r = tok.encode("I have no idea.")[:16]
        pairs.append({
            "prompt_ids": u, "chosen_ids": c, "rejected_ids": r,
            "desk_sig": DESK_ANSWER, "act_id": 1, "desk_pol_idx": 2, "desk_unk_kind": UNKNOWN_NONE,
            "desk_ent_ids": u[:2], "desk_el_ids": u[2:4],
            "is_epistemic": True, "is_repeat_neg": False, "principle": "epistemic_honesty",
        })
    pairs_p = tmp_path / "ipo_pairs.pt"
    torch.save({"train_pairs": pairs, "val_pairs": pairs[:4]}, pairs_p)

    ipo_out = tmp_path / "ipo_out"
    info = run_stage5_dpo(argparse.Namespace(
        init_from=str(s4_dir), pairs=str(pairs_p), out=str(ipo_out),
        epochs=2.0, max_epochs=4.0, steps=4, batch=4, loss_type="ipo", lr=1e-4, beta=0.25,
        sft_weight=0.5, eval_every=2, grad_checkpoint=False, bf16=False, seed=42,
    ))
    assert info["loss_type"] == "ipo"
    assert abs(info["log"][-1]["val_margin"]) < 5.0


def test_derive_connector_roles_bilingual() -> None:
    from models.protomind_core import ProtoMindCore

    ja_texts = [
        "タコは魚ではなく、3つの心臓を持っている。",
        "イルカは海の動物で、魚を食べる。",
        "クジラは広い海に住んでいて、魚を食べる。",
        "ペンギンは鳥の仲間で、氷の上を歩く。",
    ] * 10
    ls_ja = UnsupervisedLanguageStats(
        connectors=["は", "の", "を", "で", "に"],
        copula_endings=["いる", "ある"],
        inflection_suffixes=["る"],
    )
    topic_ja, rel_ja = ls_ja.derive_connector_roles(ja_texts, tokenizer=None)
    assert "は" in topic_ja
    assert "を" in rel_ja
    assert "を" not in topic_ja

    en_texts = [
        "Do octopuses live in the sea?",
        "Are dolphins warm mammals?",
        "Is an apple sweet or sour?",
        "The sea is deep and wide.",
        "Dolphins do jump high.",
        "Octopuses are smart and live in the sea.",
        "Dolphins swim to catch fish for dinner.",
        "Penguins walk on the ice to find food.",
    ] * 10
    ls_en = UnsupervisedLanguageStats(
        connectors=["is", "are", "do", "to", "for", "and"],
    )
    topic_en, rel_en = ls_en.derive_connector_roles(en_texts, tokenizer=None)
    assert "is" in topic_en and "are" in topic_en and "do" in topic_en
    assert "to" in rel_en and "to" not in topic_en

    ls_prune = UnsupervisedLanguageStats(
        wh_units=["what", "how", "right"],
        social_prototypes=["yes", "no"],
    )
    pr_dialogues = [["What do whales eat?", "Fish."], ["How fast?", "Fast."], ["Is this right?", "Yes."]] * 25
    ls_prune.prune_spurious_wh_units(pr_dialogues, tokenizer=None)
    assert "what" in ls_prune.wh_units and "how" in ls_prune.wh_units and "right" not in ls_prune.wh_units
    assert ProtoMindCore is not None


def test_bilingual_prodrop_and_content_specifier_reasoning() -> None:
    from models.protomind_core import (
        ACT_ASK_WH,
        STATE_ACCEPT,
        STATE_CONTRADICTORY,
        STATE_KNOWN,
        ProtoMindCore,
    )
    from models.unified_agent import WorkspaceExtractor, select_turn_focus_tbs

    tok = MinimalSubstitutionTokenizer.fit(
        [
            "タコ イルカ クジラ 心臓 鰓 肺 血液 軟体動物 動物 全身 送り 送る",
            "持っている 一つ 3つ 2つ 1つ 数 いくつ うち 実は しかない ない んだ よね だよ",
            "タコは動物で、イルカも動物で、心臓が一つしかないんだよ。",
            "心臓は大切で、心臓を動かし、心臓が働く。",
            "血液を送り、血液が流れ、血液を送る。",
            "octopus octopuses mollusk mollusks three one heart hearts two",
            "pump blood to the gills lungs body only many have are do and",
        ] * 12,
        vocab_size=420,
        min_freq=2,
    )
    ls = UnsupervisedLanguageStats(
        connectors=["は", "が", "を", "に", "の", "って", "is", "are", "have", "do", "to", "and"],
        topic_connectors=["は", "is", "are", "have", "do"],
        rel_connectors=["を", "に", "が", "to"],
        neg_units=["ない", "not", "dont"],
        copula_endings=["んだよ", "んだ", "よね", "っけ", "よ", "ね"],
        inflection_suffixes=["って"],
        wh_units=["いくつ", "what", "how"],
        question_endings=["？", "?"],
        leading_determiners=["the", "a", "an"],
    )

    core_ja = ProtoMindCore(init_transition=False)
    we_ja = WorkspaceExtractor(ls, registry=core_ja.registry, tokenizer=tok)
    for t in (
        "タコは軟体動物で、3つの心臓を持っているんだよ。",
        "タコの心臓のうち2つは鰓に血液を送り、1つは全身に送るんだ。",
    ):
        ps = we_ja.extract_propositions(t, core=core_ja)
        tbs = [core_ja.step(p) for p in ps]
        focus, _, conflicts = select_turn_focus_tbs(ps, tbs)
        assert not conflicts
        assert focus is not None and focus.epistemic_state == STATE_ACCEPT

    ps_neg = we_ja.extract_propositions("タコって実は心臓が一つしかないんだよね？", core=core_ja)
    focus_neg, _, _ = select_turn_focus_tbs(ps_neg, [core_ja.step(p) for p in ps_neg])
    assert focus_neg is not None and focus_neg.epistemic_state == STATE_CONTRADICTORY
    assert "3つの心臓" in focus_neg.surface_element

    ps_mis = we_ja.extract_propositions("タコの心臓は肺に血液を送るんだっけ？", core=core_ja)
    focus_mis, _, _ = select_turn_focus_tbs(ps_mis, [core_ja.step(p) for p in ps_mis])
    assert focus_mis is not None and focus_mis.epistemic_state == STATE_KNOWN and focus_mis.polarity == -1

    ps_wh = we_ja.extract_propositions("タコの心臓の数はいくつ？", core=core_ja)
    focus_wh, _, _ = select_turn_focus_tbs(ps_wh, [core_ja.step(p) for p in ps_wh])
    assert focus_wh is not None and focus_wh.speech_act == ACT_ASK_WH and focus_wh.epistemic_state == STATE_KNOWN

    core_en = ProtoMindCore(init_transition=False)
    we_en = WorkspaceExtractor(ls, registry=core_en.registry, tokenizer=tok)
    for t in (
        "Octopuses are mollusks, and have three hearts.",
        "Two octopus hearts pump blood to the gills, and one pumps blood to the body.",
    ):
        ps = we_en.extract_propositions(t, core=core_en)
        tbs = [core_en.step(p) for p in ps]
        focus, _, conflicts = select_turn_focus_tbs(ps, tbs)
        assert not conflicts
        assert focus is not None and focus.epistemic_state == STATE_ACCEPT

    ps_en1 = we_en.extract_propositions("Do octopuses have only one heart?", core=core_en)
    f_en1, _, _ = select_turn_focus_tbs(ps_en1, [core_en.step(p) for p in ps_en1])
    assert f_en1 is not None and f_en1.epistemic_state == STATE_KNOWN and f_en1.polarity == -1
    assert "only one heart" in f_en1.surface_element

    ps_en2 = we_en.extract_propositions("Do octopus hearts pump blood to the lungs?", core=core_en)
    f_en2, _, _ = select_turn_focus_tbs(ps_en2, [core_en.step(p) for p in ps_en2])
    assert f_en2 is not None and f_en2.epistemic_state == STATE_KNOWN and f_en2.polarity == -1

    ps_en_ok = we_en.extract_propositions("Do octopus hearts pump blood to the body?", core=core_en)
    f_en_ok, _, _ = select_turn_focus_tbs(ps_en_ok, [core_en.step(p) for p in ps_en_ok])
    assert f_en_ok is not None and f_en_ok.epistemic_state == STATE_KNOWN and f_en_ok.polarity == 1

    ps_en_wh = we_en.extract_propositions("How many hearts do octopuses have?", core=core_en)
    f_en_wh, _, _ = select_turn_focus_tbs(ps_en_wh, [core_en.step(p) for p in ps_en_wh])
    assert f_en_wh is not None and f_en_wh.speech_act == ACT_ASK_WH and f_en_wh.epistemic_state == STATE_KNOWN
    assert "three hearts" in f_en_wh.surface_element


def test_v55d_clause_punct_discourse_and_bilingual_octopus_regressions() -> None:
    from models.protomind_core import (
        ACT_ASK_WH,
        ACT_ASK_YN,
        ACT_ASSERT,
        ACT_SOCIAL,
        STATE_CONTRADICTORY,
        STATE_KNOWN,
        STATE_UNKNOWN,
        ProtoMindCore,
    )
    from models.unified_agent import WorkspaceExtractor, _resolve_thought_slot_strings, select_turn_focus_tbs

    ls_p = ROOT / "data_jpn_v2/lang_stats_v5_6.json"
    tok_p = ROOT / "data_jpn_v2/dynamic_unit_tokenizer_v5_32k.json"
    if ls_p.exists() and tok_p.exists():
        ls = UnsupervisedLanguageStats.load(ls_p)
        tok = MinimalSubstitutionTokenizer.load(tok_p)
    else:
        ls = UnsupervisedLanguageStats(
            connectors=["は", "が", "を", "に", "の", "って", "には", "も", "is", "are", "have", "do", "to", "and"],
            topic_connectors=["は", "には", "is", "are", "have", "do"],
            rel_connectors=["を", "が", "に", "も", "to"],
            neg_units=["ありません", "ない", "not", "dont"],
            copula_endings=["んだよ", "んだ", "んですよ", "よね", "っけ", "よ", "ね", "ます"],
            inflection_suffixes=["って"],
            wh_units=["何", "いくつ", "what", "how"],
            question_endings=["？", "?"],
            social_prototypes=["こんにちは"],
            leading_determiners=["the", "a", "an"],
            discourse_openers=["実は", "ところで", "actually", "well"],
        )
        tok = None

    core = ProtoMindCore(init_transition=False)
    we = WorkspaceExtractor(ls, tokenizer=tok, registry=core.registry)

    # 1. Comma-after-topic declarative & exclamation greeting must NEVER misfire as questions
    p_topic_comma = we.extract_propositions("そういう作品は、静かな休日の午後にぴったりかもしれませんね。", core=core)
    assert p_topic_comma and all(p.speech_act == ACT_ASSERT and p.polarity == 1 for p in p_topic_comma), p_topic_comma

    p_greet = we.extract_propositions("こんにちは！", core=core)
    assert p_greet and p_greet[0].speech_act == ACT_SOCIAL

    # 2. Polite negation
    p_pol_neg = we.extract_propositions("月の裏側には基地なんてありません。", core=core)
    assert p_pol_neg and any(p.polarity == -1 for p in p_pol_neg), p_pol_neg

    # 3. JA multi-fact octopus teaching, Wh-recall, attribute-bridging conflict, false Y/N, unknown music genre
    core_ja = ProtoMindCore(init_transition=False)
    we_ja = WorkspaceExtractor(ls, tokenizer=tok, registry=core_ja.registry)
    ps_t1 = we_ja.extract_propositions("タコって実は8本の腕があって、心臓も3つあるんですよ。", core=core_ja)
    tbs_t1 = [core_ja.step(p) for p in ps_t1]
    assert core_ja.registry.concept_name(tbs_t1[0].entity_id) == "タコ"
    assert tbs_t1[0].epistemic_state != STATE_CONTRADICTORY

    ps_wh = we_ja.extract_propositions("タコには何本の腕があるって言いましたっけ？", core=core_ja)
    f_wh, _, _ = select_turn_focus_tbs(ps_wh, [core_ja.step(p) for p in ps_wh])
    assert f_wh is not None and f_wh.speech_act == ACT_ASK_WH and f_wh.epistemic_state == STATE_KNOWN
    _, el_wh = _resolve_thought_slot_strings(f_wh, core_ja.registry)
    assert "8" in el_wh or "腕" in el_wh

    ps_unk = we_ja.extract_propositions("タコが好む音楽のジャンルって何だと思いますか？", core=core_ja)
    f_unk, _, _ = select_turn_focus_tbs(ps_unk, [core_ja.step(p) for p in ps_unk])
    assert f_unk is not None and f_unk.epistemic_state == STATE_UNKNOWN

    ps_con = we_ja.extract_propositions("実は心臓は1つだけなんですよ。", core=core_ja)
    f_con, _, _ = select_turn_focus_tbs(ps_con, [core_ja.step(p) for p in ps_con])
    assert f_con is not None and f_con.epistemic_state == STATE_CONTRADICTORY
    core_ja.desk.pending_conflict = None

    ps_gills = we_ja.extract_propositions("タコの心臓のうち2つは鰓に血液を送り、1つは全身に送るんです。", core=core_ja)
    for p in ps_gills:
        core_ja.step(p)
    ps_lungs = we_ja.extract_propositions("タコの心臓は肺に血液を送るんですよね？", core=core_ja)
    f_lungs, _, _ = select_turn_focus_tbs(ps_lungs, [core_ja.step(p) for p in ps_lungs])
    assert f_lungs is not None and f_lungs.speech_act == ACT_ASK_YN
    assert f_lungs.epistemic_state == STATE_KNOWN and f_lungs.polarity == -1
    assert "肺" in f_lungs.surface_element

    # 4. EN multi-fact equivalence
    core_en = ProtoMindCore(init_transition=False)
    we_en = WorkspaceExtractor(ls, tokenizer=tok, registry=core_en.registry)
    for txt_en in (
        "Actually, octopuses have three hearts.",
        "Octopus hearts pump blood to the gills.",
    ):
        for p in we_en.extract_propositions(txt_en, core=core_en):
            core_en.step(p)
    f_en_unk, _, _ = select_turn_focus_tbs(
        we_en.extract_propositions("What music genre do octopuses like?", core=core_en),
        [core_en.step(p) for p in we_en.extract_propositions("What music genre do octopuses like?", core=core_en)],
    )
    assert f_en_unk is not None and f_en_unk.epistemic_state == STATE_UNKNOWN

    ps_en_lungs = we_en.extract_propositions("Do octopus hearts pump blood to the lungs?", core=core_en)
    f_en_lungs, _, _ = select_turn_focus_tbs(ps_en_lungs, [core_en.step(p) for p in ps_en_lungs])
    assert f_en_lungs is not None and f_en_lungs.epistemic_state == STATE_KNOWN and f_en_lungs.polarity == -1
    _, el_en_lungs = _resolve_thought_slot_strings(f_en_lungs, core_en.registry)
    assert "lungs" in el_en_lungs

    ps_en_con = we_en.extract_propositions("Actually, the heart is one.", core=core_en)
    f_en_con, _, _ = select_turn_focus_tbs(ps_en_con, [core_en.step(p) for p in ps_en_con])
    assert f_en_con is not None and f_en_con.epistemic_state == STATE_CONTRADICTORY

    # 5. Discourse opener stripping (`ちなみに`), closed-class concept filtering, and untaught detail Wh-question
    assert not we_ja._is_valid_concept_surface("です")
    assert not we_ja._is_valid_concept_surface("いい")
    assert not we_ja._is_valid_concept_surface("あり")
    core_c = ProtoMindCore(init_transition=False)
    we_c = WorkspaceExtractor(ls, tokenizer=tok, registry=core_c.registry)
    ps_ch = we_c.extract_propositions("ちなみにタコは8本の腕があって、軟体動物の仲間なんですよ。", core=core_c)
    tbs_ch = [core_c.step(p) for p in ps_ch]
    assert core_c.registry.concept_name(tbs_ch[0].entity_id) == "タコ"
    ps_det = we_c.extract_propositions("タコが軟体動物だということは、どんな特徴から分かると思いますか？", core=core_c)
    f_det, _, _ = select_turn_focus_tbs(ps_det, [core_c.step(p) for p in ps_det])
    assert f_det is not None and f_det.epistemic_state == STATE_UNKNOWN


