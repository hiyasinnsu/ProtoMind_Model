"""Multilingual tests for Phase #1 MinimalSubstitutionTokenizer, compositional LM growth, and Stats cleanup.

Tests BOTH Japanese and English (Supreme Principles 1 & 2: zero language-specific shortcuts).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import ACT_ASK_YN, ProtoMindCore  # noqa: E402
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats  # noqa: E402


def _build_ja_mini_corpus() -> list[str]:
    ents = ["りんご", "メロン", "コアラ", "イルカ", "クジラ", "とまと", "さかな", "にわとり"]
    lines: list[str] = []
    for e in ents:
        lines.extend([
            f"{e}はあまい。",
            f"{e}がしろい。",
            f"{e}をあげる。",
            f"{e}と{e}はあかい。",
            f"{e}のなかま。",
            f"{e}もあたたかい。",
            f"{e}でみる。",
            f"{e}にいく。",
            f"{e}はあまくない。",
            f"{e}はあまかった。",
            f"{e}はしろくない。",
            f"{e}はしろかった。",
            f"{e}はあたたかくない。",
            f"{e}はあたたかかった。",
            f"{e}はあかくない。",
            f"{e}はあかかった。",
        ])
    # Reinforce cohesive roots & extra alternating adjective stems
    for _ in range(4):
        lines.extend([
            "りんごはあまい？",
            "コアラはあまい？",
            "イルカはあたたかい？",
            "にわとりはとべない。",
            "とまととさかな",
            "はながさく。",
            "おおきい。おおきくない。おおきかった。",
            "ちいさい。ちいさくない。ちいさかった。",
            "かるい。かるくない。かるかった。",
            "丸ごとにみる。",
        ])
    return lines * 3


def _build_en_mini_corpus() -> list[str]:
    lines: list[str] = []
    verbs = ["walk", "play", "look", "talk", "jump", "help", "work"]
    nouns = ["apple", "koala", "melon", "dolphin", "whale", "bed", "bird"]
    adjs = ["red", "sweet", "warm", "cold"]
    for v in verbs:
        lines.extend([
            f"I {v} today.",
            f"I {v}ed yesterday.",
            f"I am {v}ing now.",
            f"She {v}s daily.",
        ])
    for n in nouns:
        for a in adjs:
            lines.extend([
                f"A {n} is {a}.",
                f"The {n} is not {a}.",
                f"Is a {n} {a}?",
            ])
    lines.extend(["Feed the bird.", "The bird eats feed.", "The red apple is on the bed."] * 4)
    return lines * 3


def test_dynamic_tokenizer_lossless_utf8_multilingual():
    texts = _build_ja_mini_corpus() + _build_en_mini_corpus()
    tok = MinimalSubstitutionTokenizer.fit(texts, vocab_size=800, min_freq=2)
    probes = [
        "コアラはあまい？",
        "Is a koala sweet?",
        "Hola, ¿cómo estás?",
        "مرحبا بالعالم",
        "見たことない漢字：鬱・曖・彙 🍎✨\n2行目",
    ]
    for s in probes:
        ids = tok.encode(s)
        assert tok.decode(ids) == s
        units = tok.tokenize_units(s)
        assert "".join(units) == s


def test_dynamic_tokenizer_minimal_substitution_japanese():
    tok = MinimalSubstitutionTokenizer.fit(_build_ja_mini_corpus(), vocab_size=700, min_freq=2)
    assert "は" in tok.boundary_set
    assert "と" in tok.boundary_set
    assert "い" in tok.paradigm_suffix_set

    assert tok.tokenize_units("コアラはあまい？") == ["コアラ", "は", "あま", "い", "？"]
    assert tok.tokenize_units("イルカはあたたかい？") == ["イルカ", "は", "あたたか", "い", "？"]
    assert tok.tokenize_units("りんごとりんごは") == ["りんご", "と", "りんご", "は"]
    assert tok.tokenize_units("あまくない")[0] == "あま"

    # Indivisible roots must stay intact (never mis-split `にわとり`, `とまと`, `さかな`, `はな`)
    assert tok.tokenize_units("にわとり") == ["にわとり"]
    assert tok.tokenize_units("とまと") == ["とまと"]
    assert tok.tokenize_units("さかな") == ["さかな"]
    hana_u = tok.tokenize_units("はながさく")
    assert "は" not in hana_u and hana_u[0].startswith("はな")

    # Forbidden cross-boundary glued tokens must never exist in vocabulary
    for bad in ("コアラは", "はあまい", "はあたたかい", "あまい"):
        assert bad not in tok._piece_to_id


def test_dynamic_tokenizer_minimal_substitution_english():
    tok = MinimalSubstitutionTokenizer.fit(_build_en_mini_corpus(), vocab_size=600, min_freq=2)
    assert "e" not in tok.boundary_set
    assert "ed" in tok.paradigm_suffix_set
    assert "ing" in tok.paradigm_suffix_set

    assert tok.tokenize_units("walked") == ["walk", "ed"]
    assert tok.tokenize_units("walking") == ["walk", "ing"]
    assert tok.tokenize_units("Is a koala sweet?") == ["Is", " ", "a", " ", "koala", " ", "sweet", "?"]

    for whole in ("red", "bed", "feed", "apple", "sweet", "koala"):
        low_u = tok.tokenize_units(whole)
        assert low_u == [whole]


def test_online_sprouting_and_compositional_lm_growth_multilingual():
    texts = _build_ja_mini_corpus() + _build_en_mini_corpus()
    tok = MinimalSubstitutionTokenizer.fit(texts, vocab_size=800, min_freq=2)
    old_v = len(tok)

    torch.manual_seed(7)
    lm = ProtoMindLM(old_v, d_model=64, n_layers=2, n_heads=2, ctx=64, n_prefix=4)
    lm.eval()
    old_emb_copy = lm.emb.weight.detach().clone()
    probe_ids = torch.tensor([tok.encode("りんごはあまい？")], dtype=torch.long)
    old_logits = lm(probe_ids).detach().clone()

    # Sprout unseen Japanese entity (`ザクロ`) and English entity (`kumquat`)
    assert "ザクロ" not in tok._piece_to_id
    assert "kumquat" not in tok._piece_to_id

    sp_ja = tok.observe_and_sprout("ザクロはあまい。", min_count=1)
    assert any(it["unit"] == "ザクロ" for it in sp_ja)
    ja_item = next(it for it in sp_ja if it["unit"] == "ザクロ")
    assert any(n in ja_item["neighbors"] for n in ("りんご", "メロン", "コアラ", "イルカ"))

    sp_en = tok.observe_and_sprout("A kumquat is sweet.", min_count=1)
    assert any(it["unit"] == "kumquat" for it in sp_en)
    en_item = next(it for it in sp_en if it["unit"] == "kumquat")
    assert any(n in en_item["neighbors"] for n in ("apple", "koala", "melon", "dolphin"))

    specs = [
        (it["constituent_ids"], it["neighbor_ids"])
        for it in (sp_ja + sp_en)
    ]
    new_v = lm.grow_vocab_compositional(specs)
    assert new_v == len(tok) > old_v

    # Existing rows 0..old_v-1 and their forward logits must remain bit-for-bit identical
    assert float((lm.emb.weight[:old_v] - old_emb_copy).abs().max().item()) == 0.0
    assert float((lm(probe_ids)[:, :, :old_v] - old_logits).abs().max().item()) == 0.0

    # Immediate re-use of newly sprouted tokens in subsequent encoding
    assert tok.tokenize_units("ザクロはあまい？")[0] == "ザクロ"
    assert "kumquat" in tok.tokenize_units("Is a kumquat sweet?")
    assert tok.decode(tok.encode("ザクロはあまい？ kumquat")) == "ザクロはあまい？ kumquat"


def test_question_ending_posterior_guard_and_chat_save_load_multilingual(tmp_path: Path):
    rows: list[dict] = []
    # Rich declarative endings (`る`, `you`) mixed with genuine questions (`?` / `？`)
    for s in [
        "また連絡する。",
        "明日駅に行く。",
        "夜ごはんを作る。",
        "本を読む。",
        "毎日走る。",
        "音楽を聴く。",
        "I will call you.",
        "She likes you.",
        "They help you.",
    ] * 12:
        rows.append({"kind": "dialogue", "doc_id": "d1", "speaker": "A", "text": s})
    for q in [
        "コアラはあまい？",
        "りんごはあかい？",
        "電車で行くのか",
        "明日も来るのか",
        "Is a koala sweet?",
        "Is an apple red?",
    ] * 4:
        rows.append({"kind": "dialogue", "doc_id": "d2", "speaker": "A", "text": q})

    bg_rows = [{"kind": "dialogue", "doc_id": "bg", "speaker": "A", "text": t} for t in (_build_ja_mini_corpus() + _build_en_mini_corpus())]
    tok = MinimalSubstitutionTokenizer.fit([r["text"] for r in (rows + bg_rows)], vocab_size=800, min_freq=2)
    tree = GrowingUnitTree()
    stats = UnsupervisedLanguageStats.fit(rows + bg_rows, tree, tokenizer=tok)

    # Frequent declarative tail (`る`, `you`) must NEVER slip into question_endings
    assert "る" not in stats.question_endings
    assert "you" not in stats.question_endings

    lm = ProtoMindLM(len(tok), d_model=64, n_layers=2, n_heads=2, ctx=64, n_prefix=10)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=10, slot_separated=True)
    proj = WorkspaceProjector(d_model=64)
    core = ProtoMindCore(init_transition=False)
    chat = UnifiedProtoMindChat(tok, lm, emb, proj, core, tree, stats, device=torch.device("cpu"))

    p_decl = chat.extractor.extract_propositions("また連絡する〜。", core=core)
    assert all(p.speech_act != ACT_ASK_YN for p in p_decl)

    p_q_ja = chat.extractor.extract_propositions("コアラはあまい？", core=core)
    assert any(p.speech_act == ACT_ASK_YN for p in p_q_ja)

    p_q_en = chat.extractor.extract_propositions("Is a koala sweet?", core=core)
    assert any(p.speech_act == ACT_ASK_YN for p in p_q_en)

    # Chat save / load + online sprouting
    sprouted = chat.observe_novel_units("ザクロはあまいよ。")
    if sprouted:
        assert len(chat.lm.emb.weight) == len(chat.vocab)

    save_dir = tmp_path / "dyn_chat"
    chat.save(save_dir)
    assert (save_dir / "dynamic_unit_tokenizer.json").exists()
    reloaded = UnifiedProtoMindChat.load(save_dir, device=torch.device("cpu"))
    assert isinstance(reloaded.vocab, MinimalSubstitutionTokenizer)
    assert len(reloaded.vocab) == len(chat.vocab)
    assert len(reloaded.lm.emb.weight) == len(reloaded.vocab)


def _make_multilingual_chat(extra_texts: list[str] | None = None, *, desk_mode: bool = True) -> UnifiedProtoMindChat:
    base_texts = _build_ja_mini_corpus() + _build_en_mini_corpus() + [
        "イルカはほにゅうるいだよ。",
        "ほにゅうるいはあたたかいよ。",
        "ペンギンはさかなじゃないよ。",
        "イルカはほにゅうるい？",
        "イルカはあたたかい？",
        "あたたかい。",
        "あたたかくない。",
        "あたたかいよ。",
        "あまいよ。",
        "あかいよ。",
        "あまくないよ。",
        "ほにゅうるいだ。",
        "ほにゅうるいだよ。",
        "さかなだ。",
        "さかなだよ。",
        "あたたかくないよ。",
        "土鍋はあおいよ。",
        "ノヴァはおもくないよ。",
        "Dolphins are mammals.",
        "Mammals are warm.",
        "Are dolphins warm?",
        "Also try it.",
        "Have you tried it?",
    ] * 4
    if extra_texts:
        base_texts.extend(extra_texts)
    rows = [{"kind": "dialogue", "doc_id": f"d{i // 4}", "speaker": "A" if i % 2 == 0 else "B", "text": t} for i, t in enumerate(base_texts)]
    tok = MinimalSubstitutionTokenizer.fit(base_texts, vocab_size=900, min_freq=2)
    tree = GrowingUnitTree()
    stats = UnsupervisedLanguageStats.fit(rows, tree, tokenizer=tok)
    for c in ("は", "が", "に", "を", "で", "is", "are"):
        if c not in stats.topic_connectors:
            stats.topic_connectors.append(c)
    for nu in ("not", "ない", "くない"):
        if nu not in stats.neg_units:
            stats.neg_units.append(nu)
    stats.copula_endings = [u for u in ("だよ", "だ", "よ", "ね") if u not in stats.inflection_suffixes]
    for inf in ("い", "s"):
        if inf not in stats.inflection_suffixes:
            stats.inflection_suffixes.append(inf)
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=2, n_heads=2, ctx=64, n_prefix=10)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=10, slot_separated=True, desk_mode=desk_mode)
    proj = WorkspaceProjector(d_model=64)
    core = ProtoMindCore(init_transition=False)
    return UnifiedProtoMindChat(tok, lm, emb, proj, core, tree, stats, device=torch.device("cpu"))


def test_v50_compositional_outer_clitic_and_open_frame_splitting_multilingual():
    extra = [
        "あたたかい。あたたかくない。あたたかいよ。あたたかくないよ。あたたかかった。",
        "あお。あおい。あおいよ。あおいね。あおくない。あおくないよ。",
        "おもい。おもいよ。おもくない。おもくないよ。",
        "土鍋はあおいよ。鍋はおもいよ。皿はかるいよ。石はつよい。岩はかたい。",
        "ノヴァはおもくないよ。ほにゅうるいだ。さかなだ。とりだ。",
        "ほにゅうるいだよ。さかなだよ。とりだよ。ほにゅうるいね。",
        "ほにゅうるいはあたたかいよ。ほにゅうるいはあたたかいね。",
    ] * 6
    texts = _build_ja_mini_corpus() + _build_en_mini_corpus() + extra
    tok = MinimalSubstitutionTokenizer.fit(texts, vocab_size=1200, min_freq=2)

    for bad in ("いよ", "だよ", "くないよ", "ったよ"):
        assert bad not in tok._piece_to_id

    u_warm = tok.tokenize_units("あたたかいよ")
    assert u_warm[-2:] == ["い", "よ"] and "".join(u_warm[:-2]) == "あたたか"

    u_mam = tok.tokenize_units("ほにゅうるいだよ")
    assert u_mam == ["ほにゅうるい", "だ", "よ"]

    u_neg = tok.tokenize_units("あたたかくないよ")
    assert u_neg[0] == "あたたか" and u_neg[-1] == "よ" and u_neg[-2] in ("ない", "くない")

    u_donabe = tok.tokenize_units("土鍋はあおいよ。")
    assert "は" in u_donabe and u_donabe[0] == "土鍋" and u_donabe[-2:] == ["よ", "。"]

    u_nova = tok.tokenize_units("ノヴァはおもくないよ。")
    assert (
        "は" in u_nova
        and u_nova[0] == "ノヴァ"
        and u_nova[-2:] == ["よ", "。"]
        and u_nova[-3] in ("ない", "くない")
    )

    assert tok.tokenize_units("walked") == ["walk", "ed"]
    assert tok.tokenize_units("walking") == ["walk", "ing"]


def test_fused_tail_peeling_indivisible_root_and_derived_reading_multilingual():
    chat = _make_multilingual_chat()

    # 1. Clean token-level clause-tail + inflection peeling (`あたたか | い | よ` -> stem `あたたか`, surface `あたたかい`)
    stem_warm, surf_warm, pol_warm = chat.extractor.canonical_element_surface("あたたかいよ")
    assert pol_warm == 1
    assert stem_warm == "あたたか"
    assert surf_warm == "あたたかい"

    # 2. Indivisible single-unit noun ending in inflection char (`ほにゅうるい` must NOT drop `い`)
    stem_mam, _, pol_mam = chat.extractor.canonical_element_surface("ほにゅうるい")
    assert pol_mam == 1
    assert stem_mam == "ほにゅうるい"

    # 3. Silent document reading -> inherited STATE_DERIVED & DESK_ANSWER in BOTH Japanese & English
    chat.reset_conversation()
    chat.read_document("イルカはほにゅうるいだよ。ほにゅうるいはあたたかいよ。", doc_id="wiki:ja")
    props_ja = chat.extractor.extract_propositions("イルカはあたたかい？", speaker_id=0, turn_id=1, doc_id="chat", core=chat.core)
    tb_ja = chat.core.step(props_ja[0])
    assert tb_ja.epistemic_state == 1  # STATE_DERIVED
    assert tb_ja.polarity == 1
    assert tb_ja.to_desk_tuple()[0] == 1  # DESK_ANSWER

    chat.reset_conversation()
    chat.read_document("Dolphins are mammals. Mammals are warm.", doc_id="wiki:en")
    props_en = chat.extractor.extract_propositions("Are dolphins warm?", speaker_id=0, turn_id=1, doc_id="chat", core=chat.core)
    tb_en = chat.core.step(props_en[0])
    assert tb_en.epistemic_state == 1  # STATE_DERIVED
    assert tb_en.polarity == 1
    assert tb_en.to_desk_tuple()[0] == 1  # DESK_ANSWER


def test_physical_desk_mode_constant_empty_and_distinct_evidence_multilingual():
    from models.protomind_core import (
        ACT_ASSERT,
        ACT_ASK_YN,
        ACT_SOCIAL,
        DESK_ANSWER,
        DESK_CONFLICT,
        DESK_EMPTY,
        DESK_INQUIRY,
        DESK_REVISED,
        META_AMBIGUOUS,
        META_SOLVABLE,
        STATE_CONTRADICTORY,
        STATE_DERIVED,
        STATE_KNOWN,
        STATE_REVISED,
        STATE_SOCIAL,
        STATE_UNKNOWN,
        ThoughtBox,
    )

    chat = _make_multilingual_chat(desk_mode=True)
    assert chat.embedder.desk_mode is True

    # Reload via from_state_dict preserves desk_mode=True
    emb_reloaded = ThoughtBoxEmbedder.from_state_dict(chat.embedder.state_dict(), d_model=64, n_prefix=10)
    assert emb_reloaded.desk_mode is True

    # Casual social, repeated ACT_ASSERT KNOWN, and plain missing_property UNKNOWN ALL map to bit-identical [Empty Desk]
    cid_apple = chat.core.registry.get_or_create_concept("りんご")
    eid_sweet = chat.core.registry.get_or_create_element("あま")
    tb_social = ThoughtBox(speech_act=ACT_SOCIAL, epistemic_state=STATE_SOCIAL, meta_class=META_SOLVABLE)
    tb_repeat_assert = ThoughtBox(
        speech_act=ACT_ASSERT, epistemic_state=STATE_KNOWN, meta_class=META_SOLVABLE,
        entity_id=cid_apple, element_id=eid_sweet, polarity=1,
    )
    tb_plain_unknown = ThoughtBox(
        speech_act=ACT_ASK_YN, epistemic_state=STATE_UNKNOWN, meta_class=META_AMBIGUOUS,
        entity_id=cid_apple, element_id=eid_sweet, polarity=0, unknown_kind="missing_property",
    )
    p_social = chat._thought_prefix_from_tbs([tb_social], surface_hint="")
    p_rep = chat._thought_prefix_from_tbs([tb_repeat_assert], surface_hint="りんごはあまいよ。")
    p_unk = chat._thought_prefix_from_tbs([tb_plain_unknown], surface_hint="コアラはあまい？")
    p_empty = chat._thought_prefix_from_tbs([], surface_hint="違う文でも変わらない")
    assert torch.equal(p_social, p_empty)
    assert torch.equal(p_rep, p_empty)
    assert torch.equal(p_unk, p_empty)

    # Active DESK_ANSWER (+1 vs -1), DESK_CONFLICT, DESK_REVISED, DESK_INQUIRY produce distinct non-empty prefixes
    tb_ans_pos = ThoughtBox(
        speech_act=ACT_ASK_YN, epistemic_state=STATE_DERIVED, meta_class=META_SOLVABLE,
        entity_id=cid_apple, element_id=eid_sweet, polarity=1, surface_element="あまい",
    )
    tb_ans_neg = ThoughtBox(
        speech_act=ACT_ASK_YN, epistemic_state=STATE_KNOWN, meta_class=META_SOLVABLE,
        entity_id=cid_apple, element_id=eid_sweet, polarity=-1, surface_element="あまい",
    )
    tb_conflict = ThoughtBox(
        speech_act=ACT_ASSERT, epistemic_state=STATE_CONTRADICTORY, meta_class=2,
        entity_id=cid_apple, element_id=eid_sweet, polarity=-1, surface_element="あまい",
    )
    tb_revised = ThoughtBox(
        speech_act=ACT_ASSERT, epistemic_state=STATE_REVISED, meta_class=META_SOLVABLE,
        entity_id=cid_apple, element_id=eid_sweet, polarity=-1, surface_element="あまい",
    )
    tb_tentative = ThoughtBox(
        speech_act=ACT_ASK_YN, epistemic_state=STATE_UNKNOWN, meta_class=META_AMBIGUOUS,
        entity_id=cid_apple, candidate_concept_id=cid_apple, unknown_kind="unverified_identity",
    )
    assert tb_ans_pos.to_desk_tuple()[0] == DESK_ANSWER
    assert tb_conflict.to_desk_tuple()[0] == DESK_CONFLICT
    assert tb_revised.to_desk_tuple()[0] == DESK_REVISED
    assert tb_tentative.to_desk_tuple()[0] == DESK_INQUIRY

    p_pos = chat._thought_prefix_from_tbs([tb_ans_pos], surface_hint="りんごはあまい？")
    p_neg = chat._thought_prefix_from_tbs([tb_ans_neg], surface_hint="りんごはあまい？")
    p_con = chat._thought_prefix_from_tbs([tb_conflict], surface_hint="りんごはあまくないよ。")
    p_rev = chat._thought_prefix_from_tbs([tb_revised], surface_hint="ほんとにあまくないよ。")
    p_inq = chat._thought_prefix_from_tbs([tb_tentative], surface_hint="Same?")
    for active_p in (p_pos, p_neg, p_con, p_rev, p_inq):
        assert not torch.equal(active_p, p_empty)
    assert not torch.equal(p_pos, p_neg)
    assert not torch.equal(p_pos, p_con)
    assert not torch.equal(p_con, p_rev)

    # Multi-clause turn keeps DESK_ANSWER even if followed by a trailing casual clause
    p_multi = chat._thought_prefix_from_tbs([tb_ans_pos, tb_social], surface_hint="りんごはあまい？")
    assert torch.equal(p_multi, p_pos)


def test_read_only_self_verification_loop_multilingual():
    chat = _make_multilingual_chat(desk_mode=True)

    # Case 1 (JA): LTM contradiction + ungrounded factual assertion
    chat.reset_conversation()
    chat.read_document("イルカはほにゅうるいだよ。ほにゅうるいはあたたかいよ。", doc_id="wiki:ja")
    props_ja_ans = chat.extractor.extract_propositions("イルカはあたたかい？", speaker_id=0, turn_id=1, doc_id="chat", core=chat.core)
    tb_ja_ans = chat.core.step(props_ja_ans[0])

    n_concepts_before = len(chat.core.registry.concept_labels)
    n_elements_before = len(chat.core.registry.element_labels)
    n_claims_before = sum(len(v) for v in chat.core.ltm.claims.values())

    assert chat._self_verification_penalty("イルカはあたたかくないよ。", tb_ja_ans, has_desk_evidence=True) < -1.5
    assert chat._self_verification_penalty("イルカはあたたかいよ。", tb_ja_ans, has_desk_evidence=True) == 0.0

    # Strict read-only invariant after self-check on イルカ
    assert len(chat.core.registry.concept_labels) == n_concepts_before
    assert len(chat.core.registry.element_labels) == n_elements_before
    assert sum(len(v) for v in chat.core.ltm.claims.values()) == n_claims_before

    # Unanswered JA question (DESK_EMPTY)
    props_ja_unk = chat.extractor.extract_propositions("コアラはあまい？", speaker_id=0, turn_id=2, doc_id="chat", core=chat.core)
    tb_ja_unk = chat.core.step(props_ja_unk[0])
    assert not tb_ja_unk.has_desk_evidence()

    n_concepts_unk = len(chat.core.registry.concept_labels)
    n_elements_unk = len(chat.core.registry.element_labels)
    n_claims_unk = sum(len(v) for v in chat.core.ltm.claims.values())

    assert chat._self_verification_penalty("コアラはあまいよ。", tb_ja_unk, has_desk_evidence=False) < -1.5
    assert chat._self_verification_penalty("コアラがあまいかはわからないよ。", tb_ja_unk, has_desk_evidence=False) == 0.0

    # Strict read-only invariant after self-check on コアラ (must NOT add "コアラはあまい" etc. to ConceptRegistry/LTM)
    assert len(chat.core.registry.concept_labels) == n_concepts_unk
    assert len(chat.core.registry.element_labels) == n_elements_unk
    assert sum(len(v) for v in chat.core.ltm.claims.values()) == n_claims_unk

    # Case 2 (EN): LTM contradiction + ungrounded factual assertion
    chat.reset_conversation()
    chat.read_document("Dolphins are mammals. Mammals are warm.", doc_id="wiki:en")
    props_en_ans = chat.extractor.extract_propositions("Are dolphins warm?", speaker_id=0, turn_id=1, doc_id="chat", core=chat.core)
    tb_en_ans = chat.core.step(props_en_ans[0])
    assert chat._self_verification_penalty("Dolphins are not warm.", tb_en_ans, has_desk_evidence=True) < -1.5
    assert chat._self_verification_penalty("Dolphins are warm.", tb_en_ans, has_desk_evidence=True) == 0.0

    props_en_unk = chat.extractor.extract_propositions("Are koalas sweet?", speaker_id=0, turn_id=2, doc_id="chat", core=chat.core)
    tb_en_unk = chat.core.step(props_en_unk[0])
    assert not tb_en_unk.has_desk_evidence()
    assert chat._self_verification_penalty("Koalas are sweet.", tb_en_unk, has_desk_evidence=False) < -1.5
    assert chat._self_verification_penalty("I do not know if koalas are sweet.", tb_en_unk, has_desk_evidence=False) == 0.0


def test_build_stage4_examples_desk_sig_purity_multilingual():
    from models.protomind_core import DESK_ANSWER, DESK_CONFLICT, DESK_EMPTY
    from train_stage4_dialogue import build_stage4_examples, collate_stage4_batch
    import random

    chat = _make_multilingual_chat()
    docs = {
        "casual_mix": [
            [
                {"speaker": "A", "text": "今日はさむいね。"},
                {"speaker": "B", "text": "そうだね、上着が要るね。"},
                {"speaker": "A", "text": "りんごはあまいよ。"},
                {"speaker": "B", "text": "うん、そうだね。"},
                {"speaker": "A", "text": "明日は晴れるかな。"},
                {"speaker": "B", "text": "晴れるといいね。"},
                {"speaker": "A", "text": "Today I saw a bird."},
                {"speaker": "B", "text": "Nice!"},
            ],
        ],
        "epistemic_mix": [
            [
                {"speaker": "A", "text": "イルカはほにゅうるいだよ。ほにゅうるいはあたたかいよ。"},
                {"speaker": "B", "text": "覚えたよ。"},
                {"speaker": "A", "text": "イルカはあたたかい？"},
                {"speaker": "B", "text": "うん、イルカはあたたかいよ。"},
                {"speaker": "A", "text": "コアラはあまい？"},
                {"speaker": "B", "text": "まだ聞いていないからわからないよ。"},
            ],
            [
                {"speaker": "A", "text": "Dolphins are mammals. Mammals are warm."},
                {"speaker": "B", "text": "Got it."},
                {"speaker": "A", "text": "Are dolphins warm?"},
                {"speaker": "B", "text": "Yes, dolphins are warm."},
                {"speaker": "A", "text": "Dolphins are not warm."},
                {"speaker": "B", "text": "Wait, you said warm before."},
            ],
        ],
    }
    ex = build_stage4_examples(docs, chat.vocab, chat.tree, chat.lang_stats, 64)
    casual_sigs = [it["desk_sig"] for it in ex.get("casual_mix", [])]
    assert casual_sigs and all(s == DESK_EMPTY for s in casual_sigs)

    ep_sigs = set(it["desk_sig"] for it in ex.get("epistemic_mix", []))
    assert DESK_ANSWER in ep_sigs
    assert DESK_CONFLICT in ep_sigs
    assert DESK_EMPTY in ep_sigs

    b = collate_stage4_batch(ex["epistemic_mix"], 0, 64, torch.device("cpu"), drop_prob=0.5, rng=random.Random(1), desk_mode=True)
    assert "desk_sig" in b and "desk_pol_idx" in b and "desk_unk_kind" in b


def test_connector_split_pure_token_level_multilingual():
    extra = [
        "こんにちは", "おはよう", "ありがとう", "hello",
        "土鍋はあおいよ。", "ノヴァはおもくないよ。",
        "カリフラワーは打楽器だよ。", "Dolphins are warm.",
    ] * 8
    chat = _make_multilingual_chat(extra_texts=extra)
    for g in ("こんにちは", "おはよう", "ありがとう", "hello"):
        if g not in chat.lang_stats.social_prototypes:
            chat.lang_stats.social_prototypes.append(g)

    sp1 = chat.extractor._find_best_connector_units("カリフラワーは打楽器だよ。")
    assert sp1 is not None and sp1[1] == "は"

    sp_en = chat.extractor._find_best_connector_units("Dolphins are warm.")
    assert sp_en is not None and sp_en[1].lower() == "are"

    sp_glue1 = chat.extractor._find_best_connector_units("土鍋はあおいよ。")
    assert sp_glue1 is not None and sp_glue1[1] == "は"

    sp_glue2 = chat.extractor._find_best_connector_units("ノヴァはおもくないよ。")
    assert sp_glue2 is not None and sp_glue2[1] == "は"

    for greeting in ("こんにちは", "おはよう", "ありがとう", "hello"):
        assert chat.extractor._find_best_connector_units(greeting) is None


def test_v50_mdl_stem_integrity_and_no_cross_boundary_subspan_glue_multilingual():
    extra = [
        "あまい。あまいよ。あまくない。あまくないよ。あまかった。",
        "あたたかい。あたたかくない。あたたかいよ。あたたかくないよ。",
        "コアラはあまい？",
        "これはお花。熊さんはお尻をあげた。お店の中はお花。",
        "ほにゅうるいはあたたかいよ。",
        "I walk daily. She walked home. We are walking now.",
    ] * 8
    texts = _build_ja_mini_corpus() + _build_en_mini_corpus() + extra
    tok = MinimalSubstitutionTokenizer.fit(texts, vocab_size=1200, min_freq=2)

    u_koala = tok.tokenize_units("コアラはあまい？")
    assert "は" in u_koala
    assert "あま" in u_koala, f"Cohesive stem 'あま' was torn apart: {u_koala}"

    u_warm = tok.tokenize_units("あたたかいよ")
    assert u_warm[0] == "あたたか", f"Cohesive stem 'あたたか' was torn apart: {u_warm}"

    assert "はお" not in tok._piece_to_id, "Cross-boundary 2-char glue 'はお' leaked into vocab"
    assert tok.tokenize_units("walked") == ["walk", "ed"]
    assert tok.tokenize_units("walking") == ["walk", "ing"]


def test_v50_lexical_root_ending_in_boundary_and_lookahead_split():
    extra = [
        "さかな",
        "さかなは",
        "さかなを",
        "さかなが",
        "さかなだよ",
        "さかなです",
        "さかな",
        "クジラはさかな？",
        "彼女はおもちゃで遊ぶ。",
        "ノヴァはおもくないよ。",
        "おもちゃ。おもい。おもくない。おもくないよ。",
    ] * 8 + ["さか"]
    texts = _build_ja_mini_corpus() + _build_en_mini_corpus() + extra
    tok = MinimalSubstitutionTokenizer.fit(texts, vocab_size=1200, min_freq=2)

    assert tok.tokenize_units("さかな") == ["さかな"]
    assert tok.tokenize_units("さかなは") == ["さかな", "は"]
    assert tok.tokenize_units("クジラはさかな？") == ["クジラ", "は", "さかな", "？"]
    assert "はお" not in tok._piece_to_id
    u_her = tok.tokenize_units("彼女はおもちゃで")
    assert "はお" not in u_her and "は" in u_her
    u_nova = tok.tokenize_units("ノヴァはおもくないよ。")
    assert "は" in u_nova and "".join(u_nova[: u_nova.index("は")]) == "ノヴァ" and "はお" not in u_nova


def test_v56_stoi_learned_ascii_and_whitespace_ngram_generality():
    texts = [t + "\n" for t in (_build_ja_mini_corpus() + _build_en_mini_corpus())]
    tok = MinimalSubstitutionTokenizer.fit(texts, vocab_size=800, min_freq=2)
    nl_enc = tok.encode("\n")
    assert len(nl_enc) == 1
    assert tok.stoi["\n"] == nl_enc[0]
    assert tok.stoi["\\n"] == nl_enc[0]
    for sp_idx, sp in enumerate(tok.special_tokens):
        assert tok.stoi[sp] == sp_idx

    # Ensure standalone whitespace tokens are not banned across repeated function words (' a ... is a ...')
    lm = ProtoMindLM(len(tok), d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32, ctx=64, arch="modern")
    ws_ids = {
        i for i, b in enumerate(tok.token_bytes) if i >= tok.n_special and b and b != b"\n" and b.strip() == b""
    }
    assert ws_ids
    prompt_ids = tok.encode("Since a bird is a")
    out = lm.generate(
        prompt_ids,
        torch.device("cpu"),
        max_new_tokens=6,
        temperature=0.0,
        no_repeat_ngram_size=3,
        stop_ids=set(),
        whitespace_ids=ws_ids,
    )
    assert len(out) == 6



