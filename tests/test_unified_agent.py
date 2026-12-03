"""Tests for UnifiedProtoMindChat, UnsupervisedLanguageStats, speaker-switch packing, and Stage 4 collation."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.char_lm import DOC_SEP, SPECIAL_TOKENS, TURN_A, TURN_B, CharVocab  # noqa: E402
from models.protomind_core import (  # noqa: E402
    ACT_ASK_WH,
    ACT_ASK_YN,
    ACT_ASSERT,
    ACT_SOCIAL,
    META_SOLVABLE,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_UNKNOWN,
    ProtoMindCore,
    ThoughtBox,
)
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats, WorkspaceExtractor  # noqa: E402
from train_char_lm import _encode_doc  # noqa: E402
from train_stage4_dialogue import _encode_turns_pair, collate_stage4_batch  # noqa: E402


def _make_sample_stats() -> UnsupervisedLanguageStats:
    return UnsupervisedLanguageStats(
        connectors=["は", "が", "を", "に", "の"],
        topic_connectors=["は", "が"],
        rel_connectors=["の", "に"],
        neg_units=["じゃない", "なく", "なか", "ない"],
        neg_base="ない",
        inflection_suffixes=["くない", "ない", "だよ", "です", "い", "だ", "く", "よ"],
        copula_endings=["だよ", "です", "だ", "よ"],
        wh_units=["どこ", "どれ", "なに", "何"],
        question_endings=["かな", "の"],
        social_prototypes=["こんにちは", "おはよう", "はい", "うん"],
    )


def test_encode_doc_merges_consecutive_same_speaker():
    vocab = CharVocab(list("あいうえお\n") + SPECIAL_TOKENS)
    turns = [
        {"role": "大人", "speaker": "A", "text": "あいう"},
        {"role": "大人", "speaker": "A", "text": "えお"},
        {"role": "子ども", "speaker": "B", "text": "ああ"},
    ]
    ids, masks = _encode_doc(turns, "childes", vocab, reverse=False)
    decoded = vocab.decode(ids)
    # Consecutive speaker A turns share ONE marker; switching to B emits the other marker once
    assert decoded.count(TURN_A) == 1
    assert decoded.count(TURN_B) == 1
    assert decoded == f"{TURN_B}あいう\nえお\n{TURN_A}ああ\n{DOC_SEP}"
    assert len(ids) == len(masks)


def test_unsupervised_lang_stats_discovers_real_patterns_from_corpus():
    corpus_p = ROOT / "data_jpn_llm_g3" / "corpus.jsonl"
    tree_p = ROOT / "runs" / "first_step" / "branching_tree_f24_dev_all.json"
    if not corpus_p.exists() or not tree_p.exists():
        pytest.skip("corpus.jsonl or branching_tree_f24_dev_all.json not present")

    tree = GrowingUnitTree.load(tree_p)
    stats = UnsupervisedLanguageStats.fit(corpus_p, tree, max_docs=4000, max_lines=50000)
    assert "は" in stats.topic_connectors[:5] and ("が" in stats.topic_connectors[:5] or "が" in stats.rel_connectors[:5])
    assert "い" not in stats.topic_connectors and "ー" not in stats.topic_connectors
    assert stats.neg_base == "ない"
    assert "ない" in stats.neg_units
    assert "かもしれない" not in stats.neg_units and "あぶない" not in stats.neg_units
    assert any(w in stats.wh_units for w in ("どこ", "どれ", "何", "なに", "なにを", "なにが", "どんな", "なーに"))
    rt = UnsupervisedLanguageStats.from_dict(stats.to_dict())
    assert rt.neg_units == stats.neg_units

    # Real fitted stats must extract Wikipedia-style silent reading facts cleanly
    core = ProtoMindCore()
    ext = WorkspaceExtractor(stats, tree, core.registry)
    passage = "イルカはほにゅうるいだよ。ほにゅうるいはあたたかいよ。"
    props = []
    for i, s in enumerate(ext.split_sentences(passage)):
        props.extend(ext.extract_propositions(s, speaker_id=2, turn_id=i + 1, doc_id="wiki:test"))
    core.read_document(props, doc_id="wiki:test")

    def _ask(q: str):
        tb = None
        for p in ext.extract_propositions(q, speaker_id=0, turn_id=10):
            tb = core.step(p)
        return tb

    tb_dir = _ask("イルカはほにゅうるい？")
    tb_der = _ask("イルカはあたたかい？")
    tb_unk = _ask("コアラはあまい？")
    assert tb_dir.epistemic_state == STATE_KNOWN and tb_dir.polarity == 1
    assert tb_der.epistemic_state == STATE_DERIVED and tb_der.polarity == 1
    assert tb_unk.epistemic_state == STATE_UNKNOWN


def test_workspace_extractor_and_protomind_core_epistemic_flow():
    stats = _make_sample_stats()
    core = ProtoMindCore()
    ext = WorkspaceExtractor(stats, GrowingUnitTree(), core.registry)

    # 1. Social greeting
    p_soc = ext.extract_propositions("こんにちは。", speaker_id=0, turn_id=1)
    assert len(p_soc) == 1 and p_soc[0].speech_act == ACT_SOCIAL

    # 2. Teach fact -> known YN -> contradictory negation holds off overwrite
    for p in ext.extract_propositions("りんごはあかいよ。", speaker_id=0, turn_id=2):
        tb_acc = core.step(p)
    assert tb_acc.epistemic_state == STATE_ACCEPT

    for p in ext.extract_propositions("りんごはあかい？", speaker_id=0, turn_id=3):
        tb_kn = core.step(p)
    assert tb_kn.epistemic_state == STATE_KNOWN and tb_kn.polarity == 1

    # Zero anaphora follow-up shares active entity ("りんご")
    for p in ext.extract_propositions("あかくない？", speaker_id=0, turn_id=4):
        assert p.entity_id is None
        tb_za = core.step(p)
    assert tb_za.epistemic_state == STATE_KNOWN and tb_za.polarity == 1

    # Contradiction detection on shared canonical stem
    for p in ext.extract_propositions("りんごはあかくないよ。", speaker_id=0, turn_id=5):
        tb_con = core.step(p)
    assert tb_con.epistemic_state == STATE_CONTRADICTORY
    assert core.desk.pending_conflict is not None

    # 3. Unknown admission & category inheritance
    for p in ext.extract_propositions("メロンはあまい？", speaker_id=0, turn_id=6):
        tb_unk = core.step(p)
    assert tb_unk.epistemic_state == STATE_UNKNOWN

    for p in ext.extract_propositions("ポチはイヌだよ。", speaker_id=0, turn_id=7):
        core.step(p)
    for p in ext.extract_propositions("イヌはあまくないよ。", speaker_id=0, turn_id=8):
        core.step(p)
    for p in ext.extract_propositions("ポチはあまい？", speaker_id=0, turn_id=9):
        tb_der = core.step(p)
    assert tb_der.epistemic_state == STATE_DERIVED and tb_der.polarity == -1

    # 4. Wh question
    p_wh = ext.extract_propositions("どこにいくの？", speaker_id=0, turn_id=10)
    assert p_wh[0].speech_act == ACT_ASK_WH

    # 5. Comma discourse opener stripping ("ところで、", "実は、") + contradiction check
    core2 = ProtoMindCore()
    ext2 = WorkspaceExtractor(stats, GrowingUnitTree(), core2.registry)
    p1 = ext2.extract_propositions("ところで、クジラはほにゅうるいだよ。", speaker_id=0, turn_id=1)
    assert core2.registry.concept_name(p1[0].entity_id) == "クジラ"
    for p in p1:
        core2.step(p)
    p2 = ext2.extract_propositions("実は、クジラはほにゅうるいじゃないよ。", speaker_id=0, turn_id=2)
    tb_c = [core2.step(p) for p in p2][-1]
    assert tb_c.epistemic_state == STATE_CONTRADICTORY


def test_unified_agent_read_document_respond_and_save_load(tmp_path):
    torch.manual_seed(0)
    stats = _make_sample_stats()
    chars = sorted(set("クジラはほにゅうるいだよ。あたたかい？知らないメロン\n") | set(SPECIAL_TOKENS))
    vocab = CharVocab(chars)
    lm = ProtoMindLM(len(vocab), d_model=64, n_layers=2, n_heads=2, ctx=64, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4)
    proj = WorkspaceProjector(d_model=64)
    core = ProtoMindCore()

    agent = UnifiedProtoMindChat(vocab, lm, emb, proj, core, GrowingUnitTree(), stats, device=torch.device("cpu"))
    res = agent.read_document("クジラはほにゅうるいだよ。ほにゅうるいはあたたかいよ。", doc_id="wiki:1")
    assert res["accepted"] >= 2
    assert core.desk.active_entity_id is None and core.desk.pending_conflict is None
    assert agent.turn_seq == 0

    reply, tb = agent.respond("クジラはあたたかい？", n_candidates=2, max_new_tokens=16)
    assert tb.epistemic_state == STATE_DERIVED and tb.polarity == 1
    assert isinstance(reply, str)

    override = ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_UNKNOWN, meta_class=META_SOLVABLE)
    _, tb2 = agent.respond("メロンはあかい？", override_thought=override, n_candidates=1, max_new_tokens=12)
    assert tb2.epistemic_state == STATE_UNKNOWN

    save_dir = tmp_path / "agent_ckpt"
    agent.save(save_dir)
    loaded = UnifiedProtoMindChat.load(save_dir, device=torch.device("cpu"))
    assert len(loaded.core.ltm.claims) == len(agent.core.ltm.claims)


def test_stage4_history_dropout_collation():
    vocab = CharVocab(list("あいうえおかきくけこ\n") + SPECIAL_TOKENS)
    turns = [
        {"speaker": "A", "text": "あいう"},
        {"speaker": "B", "text": "えお"},
        {"speaker": "A", "text": "かき"},
        {"speaker": "B", "text": "くけこ"},
    ]
    ids_full, m_full = _encode_turns_pair(turns, 3, vocab, ctx=64, drop_history=False)
    ids_drop, m_drop = _encode_turns_pair(turns, 3, vocab, ctx=64, drop_history=True)
    assert len(ids_drop) < len(ids_full)
    # Only the target reply ("くけこ\n") carries loss_mask=1
    assert sum(m_full) == sum(m_drop) == 4
    batch = collate_stage4_batch(
        [{
            "u_ids": vocab.encode("かき"),
            "ids_full": ids_full,
            "mask_full": m_full,
            "ids_drop": ids_drop,
            "mask_drop": m_drop,
            "state_id": 0,
            "act_id": 1,
            "pol_idx": 2,
        }],
        pad_id=0,
        ctx=64,
        device=torch.device("cpu"),
        drop_prob=1.0,
        rng=random.Random(0),
    )
    assert batch["x"].shape[1] == len(ids_drop)
