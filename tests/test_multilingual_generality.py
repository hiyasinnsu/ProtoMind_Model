"""Multilingual & language-general tests proving zero Japanese-only / ad-hoc assumptions.

Covers the user's supreme principles:
1. UnitTokenizer trains from scratch and encodes/decodes English, Japanese, and mixed UTF-8 losslessly.
2. UnsupervisedLanguageStats.fit() discovers connectors ('is'/'are'), pre-predicate negation ('not'),
   and Wh-words ('what'/'where') from a pure English corpus using the EXACT same code as Japanese.
3. WorkspaceExtractor + ProtoMindCore handles English assertions, inverted YN questions
   ('Is an apple red?'), pre-predicate contradictions ('An apple is not red.'), silent
   read_document() inheritance ('A whale is a mammal. A mammal is warm.' -> 'Is a whale warm?'),
   unknown admission ('Is a melon sweet?'), and non-aliasing ('pineapple' != 'apple').
4. State-based selective history_dropout depends strictly on ThoughtBox epistemic_state, never dataset name.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.protomind_core import (  # noqa: E402
    ACT_ASK_YN,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_SOCIAL,
    STATE_UNKNOWN,
    ProtoMindCore,
)
from models.unit_tokenizer import UnitTokenizer  # noqa: E402
from models.unified_agent import UnsupervisedLanguageStats, WorkspaceExtractor  # noqa: E402
from train_stage4_dialogue import collate_stage4_batch  # noqa: E402


def _english_mini_corpus() -> list[list[dict]]:
    docs = [
        [
            {"source": "eng_chat", "doc_id": "e1", "turn": 0, "kind": "dialogue", "speaker": "0", "text": "Hello!"},
            {"source": "eng_chat", "doc_id": "e1", "turn": 1, "kind": "dialogue", "speaker": "1", "text": "Hi there!"},
            {"source": "eng_chat", "doc_id": "e1", "turn": 2, "kind": "dialogue", "speaker": "0", "text": "An apple is red."},
            {"source": "eng_chat", "doc_id": "e1", "turn": 3, "kind": "dialogue", "speaker": "1", "text": "Is an apple red?"},
            {"source": "eng_chat", "doc_id": "e1", "turn": 4, "kind": "dialogue", "speaker": "0", "text": "Yes, an apple is red."},
        ],
        [
            {"source": "eng_chat", "doc_id": "e2", "turn": 0, "kind": "dialogue", "speaker": "0", "text": "A lemon is yellow."},
            {"source": "eng_chat", "doc_id": "e2", "turn": 1, "kind": "dialogue", "speaker": "1", "text": "Is a lemon sweet?"},
            {"source": "eng_chat", "doc_id": "e2", "turn": 2, "kind": "dialogue", "speaker": "0", "text": "No, a lemon is not sweet."},
        ],
        [
            {"source": "eng_chat", "doc_id": "e3", "turn": 0, "kind": "dialogue", "speaker": "0", "text": "A whale is huge."},
            {"source": "eng_chat", "doc_id": "e3", "turn": 1, "kind": "dialogue", "speaker": "1", "text": "Can a whale fly?"},
            {"source": "eng_chat", "doc_id": "e3", "turn": 2, "kind": "dialogue", "speaker": "0", "text": "A whale is not small."},
        ],
        [
            {"source": "eng_chat", "doc_id": "e4", "turn": 0, "kind": "dialogue", "speaker": "0", "text": "The sky is blue."},
            {"source": "eng_chat", "doc_id": "e4", "turn": 1, "kind": "dialogue", "speaker": "1", "text": "Is the sky bright?"},
            {"source": "eng_chat", "doc_id": "e4", "turn": 2, "kind": "dialogue", "speaker": "0", "text": "Yes, the sky is bright."},
            {"source": "eng_chat", "doc_id": "e4", "turn": 3, "kind": "dialogue", "speaker": "1", "text": "Is the sky green?"},
            {"source": "eng_chat", "doc_id": "e4", "turn": 4, "kind": "dialogue", "speaker": "0", "text": "No, the sky is not green."},
        ],
        [
            {"source": "eng_chat", "doc_id": "e5", "turn": 0, "kind": "dialogue", "speaker": "0", "text": "Dogs are friendly."},
            {"source": "eng_chat", "doc_id": "e5", "turn": 1, "kind": "dialogue", "speaker": "1", "text": "What is a whale?"},
            {"source": "eng_chat", "doc_id": "e5", "turn": 2, "kind": "dialogue", "speaker": "0", "text": "A whale is a mammal."},
        ],
        [
            {"source": "eng_chat", "doc_id": "e6", "turn": 0, "kind": "dialogue", "speaker": "0", "text": "Snow is cold."},
            {"source": "eng_chat", "doc_id": "e6", "turn": 1, "kind": "dialogue", "speaker": "1", "text": "Where is a penguin?"},
            {"source": "eng_chat", "doc_id": "e6", "turn": 2, "kind": "dialogue", "speaker": "0", "text": "No, snow is not warm."},
        ],
        [
            {"source": "eng_chat", "doc_id": "e7", "turn": 0, "kind": "dialogue", "speaker": "0", "text": "A banana is sweet."},
            {"source": "eng_chat", "doc_id": "e7", "turn": 1, "kind": "dialogue", "speaker": "1", "text": "An apple is sweet."},
            {"source": "eng_chat", "doc_id": "e7", "turn": 2, "kind": "dialogue", "speaker": "0", "text": "Is a banana red?"},
            {"source": "eng_chat", "doc_id": "e7", "turn": 3, "kind": "dialogue", "speaker": "1", "text": "No, a banana is not red."},
        ],
        [
            {"source": "eng_chat", "doc_id": "e8", "turn": 0, "kind": "dialogue", "speaker": "0", "text": "Tea is hot."},
            {"source": "eng_chat", "doc_id": "e8", "turn": 1, "kind": "dialogue", "speaker": "1", "text": "What is hot?"},
            {"source": "eng_chat", "doc_id": "e8", "turn": 2, "kind": "dialogue", "speaker": "0", "text": "Tea is not cold."},
        ],
        # Additional minimal positive/negative declarative contrasts for distributional discovery
        [
            {"source": "eng_chat", "doc_id": "e9", "turn": 0, "kind": "dialogue", "speaker": "0", "text": "A cat is quiet."},
            {"source": "eng_chat", "doc_id": "e9", "turn": 1, "kind": "dialogue", "speaker": "1", "text": "An orange is sweet."},
            {"source": "eng_chat", "doc_id": "e9", "turn": 2, "kind": "dialogue", "speaker": "0", "text": "Fire is bright."},
        ],
        [
            {"source": "eng_chat", "doc_id": "e10", "turn": 0, "kind": "dialogue", "speaker": "0", "text": "An apple is not blue."},
            {"source": "eng_chat", "doc_id": "e10", "turn": 1, "kind": "dialogue", "speaker": "1", "text": "Ice is cold."},
            {"source": "eng_chat", "doc_id": "e10", "turn": 2, "kind": "dialogue", "speaker": "0", "text": "Ice is not hot."},
        ],
    ]
    return docs


def test_unit_tokenizer_lossless_multilingual():
    texts = [
        "こんにちは！今日はあたたかいですね。",
        "An apple is red, and a whale is a mammal!",
        "日本語とEnglishと123!?が混ざる文も🚀完全可逆。",
    ] * 8
    tok = UnitTokenizer.fit(texts, vocab_size=400, min_freq=2)
    assert len(tok) <= 400
    for s in texts[:3]:
        ids = tok.encode(s)
        assert tok.decode(ids) == s
        assert "".join(tok.tokenize_units(s)) == s
    # Never drops unseen characters outside fit texts
    unseen = "Zebra & Quantum ☕ 未知漢字"
    assert tok.decode(tok.encode(unseen)) == unseen


def test_english_unsupervised_discovery_and_epistemic_flow():
    docs = _english_mini_corpus()
    flat_texts = [t["text"] for d in docs for t in d] * 3
    tok = UnitTokenizer.fit(flat_texts, vocab_size=450, min_freq=2)
    stats = UnsupervisedLanguageStats.fit(docs, tree=None, tokenizer=tok, max_docs=100, max_lines=500)

    assert "is" in stats.topic_connectors[:4], f"Expected 'is' in English connectors, got {stats.topic_connectors}"
    assert "not" in stats.neg_units, f"Expected pre-predicate 'not' in neg_units, got {stats.neg_units}"
    assert any(w in stats.wh_units for w in ("what", "where")), f"Expected English wh words in {stats.wh_units}"

    core = ProtoMindCore()
    ext = WorkspaceExtractor(stats, tree=GrowingUnitTree(), registry=core.registry, tokenizer=tok)

    # 1. Teach positive assertion -> inverted YN query -> KNOWN (+1)
    for p in ext.extract_propositions("An apple is red.", speaker_id=0, turn_id=1):
        tb_acc = core.step(p)
    assert tb_acc.epistemic_state == STATE_ACCEPT

    for p in ext.extract_propositions("Is an apple red?", speaker_id=0, turn_id=2):
        tb_kn = core.step(p)
    assert tb_kn.epistemic_state == STATE_KNOWN and tb_kn.polarity == 1

    # 2. Pre-predicate negation contradicts stored positive claim
    for p in ext.extract_propositions("An apple is not red.", speaker_id=0, turn_id=3):
        tb_con = core.step(p)
    assert tb_con.epistemic_state == STATE_CONTRADICTORY

    # 3. Non-aliasing: 'pineapple' must NEVER alias to existing 'apple'
    for p in ext.extract_propositions("A pineapple is yellow.", speaker_id=0, turn_id=4):
        core.step(p)
    assert core.registry.surface_to_concept.get("pineapple") != core.registry.surface_to_concept.get("apple")

    # 4. Silent reading inheritance in English (`desk_untouched`) & unknown admission
    active_before = core.desk.active_entity_id
    doc_props = []
    for i, sent in enumerate(ext.split_sentences("A whale is a mammal. A mammal is warm.")):
        doc_props.extend(ext.extract_propositions(sent, speaker_id=2, turn_id=i + 1, doc_id="en_wiki"))
    res = core.read_document(doc_props, doc_id="en_wiki")
    assert res["accepted"] >= 2
    assert core.desk.active_entity_id == active_before

    for p in ext.extract_propositions("Is a whale warm?", speaker_id=0, turn_id=5):
        tb_der = core.step(p)
    assert tb_der.epistemic_state == STATE_DERIVED and tb_der.polarity == 1

    for p in ext.extract_propositions("Is a melon sweet?", speaker_id=0, turn_id=6):
        tb_unk = core.step(p)
    assert tb_unk.epistemic_state == STATE_UNKNOWN


def test_unit_tokenizer_max_piece_bytes_bounds_multilingual():
    texts = [
        "今日はいいお天気ですね",
        "understanding international communication",
        "おはようございます",
    ] * 12
    tok = UnitTokenizer.fit(texts, vocab_size=800, min_freq=2, max_piece_bytes=18)
    for b in tok.token_bytes:
        assert len(b) <= 18, f"Token exceeded max_piece_bytes=18: {b!r}"
    # 33-byte Japanese sentence must NOT merge into 1 token; <=18B English words can
    assert len(tok.encode("今日はいいお天気ですね")) >= 2
    assert len(tok.encode("understanding")) == 1
    assert len(tok.encode("international")) == 1
    for s in texts[:3]:
        assert tok.decode(tok.encode(s)) == s


def test_unit_tokenizer_phase1_completes_unicode_codepoints_multilingual():
    # Frequent common chunks try to consume budget, yet repeated rare CJK ('丼'), `\u3000`, and 'é'
    # MUST be completed as single UTF-8 codepoint tokens in Phase 1.
    filler = [f"commonword{i} anotherphrase{i}" for i in range(40)] * 5
    rare_chars = ["天丼\u3000café", "牛丼\u3000résumé"]
    tok = UnitTokenizer.fit(filler + rare_chars, vocab_size=600, min_freq=2, max_piece_bytes=18)
    for ch in ("\u3000", "丼", "é"):
        assert len(tok.encode(ch)) == 1, f"Expected single token for {ch!r}, got {tok.encode(ch)}"
    for s in rare_chars:
        assert tok.decode(tok.encode(s)) == s


def test_state_based_selective_history_dropout():
    rng = random.Random(123)
    # Minimal mock items identical in full vs dropped length so we verify WHICH branch was selected
    social_item = {
        "u_ids": [4, 5],
        "ids_full": [1, 10, 11, 12, 13, 14],
        "mask_full": [0, 0, 0, 1, 1, 1],
        "ids_drop": [2, 20, 21],
        "mask_drop": [0, 1, 1],
        "state_id": STATE_SOCIAL,
        "act_id": 3,
        "pol_idx": 1,
    }
    known_item = {
        **social_item,
        "state_id": STATE_KNOWN,
        "act_id": ACT_ASK_YN,
        "pol_idx": 2,
    }
    unk_empty_mem = {
        **social_item,
        "state_id": STATE_UNKNOWN,
        "act_id": ACT_ASK_YN,
        "pol_idx": 1,
        "has_memory_facts": False,
    }
    unk_with_mem = {
        **unk_empty_mem,
        "has_memory_facts": True,
    }
    # Even with factual_drop_prob=1.0, STATE_SOCIAL & memoryless STATE_UNKNOWN retain full history
    b_soc = collate_stage4_batch([social_item] * 4, pad_id=0, ctx=32, device=torch.device("cpu"), drop_prob=1.0, rng=rng)
    assert int(b_soc["x"][0, 0].item()) == 1
    b_kn = collate_stage4_batch([known_item] * 4, pad_id=0, ctx=32, device=torch.device("cpu"), drop_prob=1.0, rng=rng)
    assert int(b_kn["x"][0, 0].item()) == 2
    b_unk0 = collate_stage4_batch([unk_empty_mem] * 4, pad_id=0, ctx=32, device=torch.device("cpu"), drop_prob=1.0, rng=rng)
    assert int(b_unk0["x"][0, 0].item()) == 1 and not bool(b_unk0["has_memory_facts"][0].item())
    b_unk1 = collate_stage4_batch([unk_with_mem] * 4, pad_id=0, ctx=32, device=torch.device("cpu"), drop_prob=1.0, rng=rng)
    assert int(b_unk1["x"][0, 0].item()) == 2 and bool(b_unk1["has_memory_facts"][0].item())


def test_cross_turn_repetition_penalty_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat

    for old_reply, fresh_reply, user_prompt in (
        ("楽しみにしてる。", "焼きたてのパンも良さそうだね。", "当日が待ち遠しいね。"),
        ("Looking forward to it.", "Fresh bread sounds great too.", "Cannot wait for Saturday."),
    ):
        chars = sorted(set(old_reply + fresh_reply + user_prompt + "あいう\n") | set(SPECIAL_TOKENS))
        vocab = CharVocab(chars)
        lm = ProtoMindLM(len(vocab), d_model=16, n_layers=1, n_heads=2, ctx=64, dropout=0.0)
        emb = ThoughtBoxEmbedder(d_model=16, n_prefix=4)
        proj = WorkspaceProjector(d_model=16)
        agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), UnsupervisedLanguageStats(), device=torch.device("cpu"))
        # Simulate 3 earlier assistant turns (4 turns ago) to verify 5-turn repetition window
        agent.history_turns = [
            (0, "t1"), (1, old_reply),
            (0, "t2"), (1, "なるほど。"),
            (0, "t3"), (1, "そうだね。"),
        ]
        cands = [vocab.encode(old_reply + "\n"), vocab.encode(fresh_reply + "\n")]
        gen_calls = [0]

        def _fake_generate(*args, **kwargs):
            idx = gen_calls[0] % len(cands)
            gen_calls[0] += 1
            return cands[idx]

        def _fake_score(prompt_ids, out_ids, device, thought_prefix=None):
            # Repeated candidate even starts with slightly higher raw LM logprob (-1.0 vs -1.3)
            return -1.0 if out_ids == cands[0] else -1.3

        lm.generate = _fake_generate  # type: ignore[method-assign]
        lm.score_continuation = _fake_score  # type: ignore[method-assign]
        reply, _ = agent.respond(user_prompt, n_candidates=2, max_new_tokens=32)
        assert reply == fresh_reply, f"Expected fresh reply {fresh_reply!r}, got repeated {reply!r}"


def test_english_unknown_awareness_alias_and_latent_difference():
    from models.protomind_core import ACT_ASSERT, Proposition

    core = ProtoMindCore()
    reg = core.registry
    a1 = reg.get_or_create_concept("apple")
    a2 = reg.get_or_create_concept("Apple")
    gr = reg.get_or_create_concept("grape")
    sweet = reg.get_or_create_element("sweet")
    bunches = reg.get_or_create_element("grows in bunches")

    # Alias confirmation merges parameters cleanly in English too
    core.step(Proposition(ACT_ASSERT, a1, sweet, polarity=1))
    tb = core.step(Proposition(ACT_ASSERT, a2, sweet, polarity=1))
    assert tb.unknown_kind == "unverified_identity"
    core.resolve_identity("apple", "Apple", same=True)
    assert reg.surface_to_concept["Apple"] == a1

    # Distinct concept with identical known features allocates latent axis -> resolved when feature arrives
    tb_g = core.step(Proposition(ACT_ASSERT, gr, sweet, polarity=1))
    assert tb_g.unknown_kind == "unverified_identity"
    tb_d = core.resolve_identity("apple", "grape", same=False)
    assert tb_d.unknown_kind == "unresolved_difference"
    assert any(u.kind == "unresolved_difference" for u in core.what_is_unknown())

    core.step(Proposition(ACT_ASSERT, gr, bunches, polarity=1))
    core.step(Proposition(ACT_ASSERT, a1, bunches, polarity=-1))
    assert not any(u.kind == "unresolved_difference" for u in core.what_is_unknown())


def test_pos_weight_init_and_prefix_slots_zero():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder

    vocab = CharVocab(list("abcあいう\n") + SPECIAL_TOKENS)
    lm = ProtoMindLM(len(vocab), d_model=32, n_layers=1, n_heads=2, ctx=16, dropout=0.0, n_prefix=4)
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=4)
    assert float(lm.pos.weight[:lm.ctx].std().item()) <= 0.05
    assert float(lm.pos.weight[lm.ctx:].abs().max().item()) == 0.0
    assert abs(float(emb.gate.item()) - 0.05) < 1e-6


def test_intra_turn_repetition_penalty_and_mmi_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat

    texts = [
        "今日は公園を散歩しました。",
        "温泉に行きたいな。",
        "温泉でゆっくり過ごしました。",
        "両方の良いところがあります。",
        "この曲を聴きました。",
        "音楽を流す時間が好きです。",
        "I want to go to the park in the city.",
        "drinking coffee together at home.",
    ] * 4
    tok = UnitTokenizer.fit(texts, vocab_size=450, min_freq=2, max_piece_bytes=12)
    stats = UnsupervisedLanguageStats(
        connectors=["と", "の", "を", "で", "に", "and", "to", "in", "at"],
        topic_connectors=["と", "を", "は", "が"],
        rel_connectors=["の", "で", "と"],
        leading_determiners=["the", "a"],
        copula_endings=["ました", "でした"],
    )
    lm = ProtoMindLM(len(tok), d_model=16, n_layers=1, n_heads=2, ctx=64, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=16, n_prefix=4)
    proj = WorkspaceProjector(d_model=16)
    agent = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))

    assert agent._intra_turn_repetition_penalty("今日は公園を散歩しました。") == 0.0
    assert agent._intra_turn_repetition_penalty("I want to go to the park in the city.") == 0.0
    assert agent._intra_turn_repetition_penalty("温泉と温泉の両方でゆっくり過ごしました。") >= 0.85
    assert agent._intra_turn_repetition_penalty("曲を選んだ曲を流す曲ばかりでした。") >= 0.60
    assert agent._intra_turn_repetition_penalty("drinking coffee and coffee together at home.") >= 0.85

    # respond() with MMI + no_repeat_ngram_size=2 runs cleanly on both Japanese and English
    for prompt in ("こんにちは、元気ですか？", "Hello, how are you today?"):
        agent.reset_conversation()
        reply, tb = agent.respond(prompt, n_candidates=2, max_new_tokens=16)
        assert isinstance(reply, str) and tb is not None


def test_grounded_unknown_vs_casual_social_routing_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.protomind_core import STATE_SOCIAL, STATE_UNKNOWN, ThoughtBox
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat

    samples = [
        ("最近仕事忙しい？", "コアラはほにゅうるいだ。", "コアラはあまい？", ["は", "だ"]),
        ("How was your weekend?", "A koala is a mammal.", "Is a koala sweet?", ["is", "a"]),
    ]
    for casual_q, fact_s, unk_q, conns in samples:
        chars = sorted(set(casual_q + fact_s + unk_q + "あいうabc\n") | set(SPECIAL_TOKENS))
        vocab = CharVocab(chars)
        stats = UnsupervisedLanguageStats(
            connectors=conns,
            topic_connectors=conns[:1],
            rel_connectors=conns[1:],
            leading_determiners=["the", "a"],
            copula_endings=["です", "だ"],
        )
        lm = ProtoMindLM(len(vocab), d_model=16, n_layers=1, n_heads=2, ctx=64, dropout=0.0)
        emb = ThoughtBoxEmbedder(d_model=16, n_prefix=4)
        proj = WorkspaceProjector(d_model=16)
        agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))

        # Casual ungrounded question -> _is_grounded_unknown False (routes prefix to STATE_SOCIAL)
        tb_casual = ThoughtBox(speech_act=1, epistemic_state=STATE_UNKNOWN, meta_class=1, entity_id=999, element_id=999)
        assert not agent._is_grounded_unknown(tb_casual, None)
        assert agent._is_grounded_unknown(tb_casual, tb_casual)

        seen_prefix_states: list[int] = []
        orig_tp = agent._thought_prefix

        def _spy_tp(tb_in, surface_hint=""):
            seen_prefix_states.append(tb_in.epistemic_state)
            return orig_tp(tb_in, surface_hint=surface_hint)

        agent._thought_prefix = _spy_tp  # type: ignore[method-assign]
        agent.respond(casual_q, n_candidates=1, max_new_tokens=8)
        assert seen_prefix_states[-1] == STATE_SOCIAL

        # After teaching a concept fact, asking about that entity routes prefix to STATE_UNKNOWN
        agent.respond(fact_s, n_candidates=1, max_new_tokens=8)
        _, tb_u = agent.respond(unk_q, n_candidates=1, max_new_tokens=8)
        assert tb_u.epistemic_state == STATE_UNKNOWN
        assert seen_prefix_states[-1] == STATE_UNKNOWN

        # After silent read_document, even a new entity question has grounded_unknown == True
        agent.reset_conversation()
        agent.read_document(fact_s, doc_id="wiki:test")
        agent.respond(unk_q, n_candidates=1, max_new_tokens=8)
        assert seen_prefix_states[-1] == STATE_UNKNOWN


def test_near_duplicate_containment_penalty_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat

    for prev_r, contained_dup, fresh_r, prompt in (
        ("楽しみにしてる。", "はい、楽しみにしてる。", "焼きたてのパンも買おうかな。", "また連絡するね。"),
        ("Looking forward to it.", "Yes, looking forward to it.", "I will bring some snacks too.", "Talk soon!"),
    ):
        chars = sorted(set(prev_r + contained_dup + fresh_r + prompt + "\n") | set(SPECIAL_TOKENS))
        vocab = CharVocab(chars)
        lm = ProtoMindLM(len(vocab), d_model=16, n_layers=1, n_heads=2, ctx=64, dropout=0.0)
        emb = ThoughtBoxEmbedder(d_model=16, n_prefix=4)
        proj = WorkspaceProjector(d_model=16)
        agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), UnsupervisedLanguageStats(), device=torch.device("cpu"))
        agent.history_turns = [(0, "u1"), (1, prev_r)]

        c_dup = vocab.encode(contained_dup + "\n")
        c_fresh = vocab.encode(fresh_r + "\n")
        calls = [0]

        def _fake_gen(*args, **kwargs):
            calls[0] += 1
            return c_dup if calls[0] <= 2 else c_fresh

        def _fake_score(prompt_ids, out_ids, device, thought_prefix=None):
            return -1.0 if out_ids == c_dup else -1.5

        lm.generate = _fake_gen  # type: ignore[method-assign]
        lm.score_continuation = _fake_score  # type: ignore[method-assign]
        reply, _ = agent.respond(prompt, n_candidates=2, max_new_tokens=32)
        assert reply == fresh_r, f"Expected {fresh_r!r}, got {reply!r}"


def test_stage4_epistemic_unknown_separation_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.protomind_core import STATE_SOCIAL, STATE_UNKNOWN
    from train_stage4_dialogue import build_stage4_examples

    cases = [
        {
            "stats": UnsupervisedLanguageStats(connectors=["は", "が"], topic_connectors=["は"], rel_connectors=["が"]),
            "casual": [
                {"doc_id": "c1", "speaker": "0", "text": "駅前にラーメン屋ができたよ。"},
                {"doc_id": "c1", "speaker": "1", "text": "そうなんだ、行ってみたいね。"},
                {"doc_id": "c1", "speaker": "0", "text": "ラーメン屋って混んでる？"},
                {"doc_id": "c1", "speaker": "1", "text": "週末は少し並ぶかもね。"},
            ],
            "epistemic": [
                {"doc_id": "e1", "speaker": "0", "text": "メロンはあまいよ。"},
                {"doc_id": "e1", "speaker": "1", "text": "覚えておくよ。"},
                {"doc_id": "e1", "speaker": "0", "text": "メロンはあまい？"},
                {"doc_id": "e1", "speaker": "1", "text": "うん、メロンはあまいよ。"},
                {"doc_id": "e1", "speaker": "0", "text": "コアラはあまい？"},
                {"doc_id": "e1", "speaker": "1", "text": "まだ聞いていないからわからないよ。"},
            ],
        },
        {
            "stats": UnsupervisedLanguageStats(connectors=["is", "are"], topic_connectors=["is"], rel_connectors=["are"]),
            "casual": [
                {"doc_id": "c2", "speaker": "0", "text": "A new cafe opened downtown."},
                {"doc_id": "c2", "speaker": "1", "text": "Nice, let us visit soon."},
                {"doc_id": "c2", "speaker": "0", "text": "Is the cafe busy today?"},
                {"doc_id": "c2", "speaker": "1", "text": "Maybe a little bit busy."},
            ],
            "epistemic": [
                {"doc_id": "e2", "speaker": "0", "text": "A melon is sweet."},
                {"doc_id": "e2", "speaker": "1", "text": "Got it, I will remember."},
                {"doc_id": "e2", "speaker": "0", "text": "Is a melon sweet?"},
                {"doc_id": "e2", "speaker": "1", "text": "Yes, a melon is sweet."},
                {"doc_id": "e2", "speaker": "0", "text": "Is a koala sweet?"},
                {"doc_id": "e2", "speaker": "1", "text": "I have not heard yet, so I do not know."},
            ],
        },
    ]
    for case in cases:
        all_txt = "".join(r["text"] + "\n" for d in (case["casual"], case["epistemic"]) for r in d)
        vocab = CharVocab(sorted(set(all_txt)) + SPECIAL_TOKENS)
        ex = build_stage4_examples(
            {"casual_src": [case["casual"]], "ep_src": [case["epistemic"]]},
            vocab,
            GrowingUnitTree(),
            case["stats"],
            ctx=128,
        )
        assert ex["casual_src"], "Expected casual examples"
        assert all(not r["epistemic_unknown"] for r in ex["casual_src"])
        assert all(r["state_id"] != STATE_UNKNOWN for r in ex["casual_src"])
        assert any(r["state_id"] == STATE_SOCIAL for r in ex["casual_src"])
        assert any(r["epistemic_unknown"] and r["state_id"] == STATE_UNKNOWN for r in ex["ep_src"])


    # Unused SPECIAL_TOKENS check kept cleanly for CharVocab baseline compatibility
    assert len(CharVocab(list("ab\n") + SPECIAL_TOKENS)) >= len(SPECIAL_TOKENS)


def test_turn_contrastive_cmi_prefers_latest_turn_answer_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat

    cases = [
        (
            [(0, "和菓子屋で買ったよ。"), (1, "桜餅とお茶が楽しみですね。")],
            "お茶は何を合わせるご予定ですか？",
            "和菓子屋さんの大福もおいしいよ。",
            "紅茶と合わせて飲むつもりだよ。",
        ),
        (
            [(0, "I bought pastries at the bakery."), (1, "Pastries with tea sounds lovely.")],
            "What kind of tea are you planning to pair?",
            "Bakery pastries are always tasty too.",
            "I plan to pair it with black tea.",
        ),
    ]
    for hist, prompt, stale_reply, fresh_reply in cases:
        all_txt = "".join(t for _, t in hist) + prompt + stale_reply + fresh_reply + "\n"
        vocab = CharVocab(sorted(set(all_txt)) + SPECIAL_TOKENS)
        lm = ProtoMindLM(len(vocab), d_model=16, n_layers=1, n_heads=2, ctx=256, dropout=0.0)
        emb = ThoughtBoxEmbedder(d_model=16, n_prefix=4)
        proj = WorkspaceProjector(d_model=16)
        agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), UnsupervisedLanguageStats(), device=torch.device("cpu"))
        agent.history_turns = list(hist)

        c_stale = vocab.encode(stale_reply + "\n")
        c_fresh = vocab.encode(fresh_reply + "\n")
        calls = [0]

        def _fake_gen(*args, **kwargs):
            calls[0] += 1
            return c_stale if calls[0] % 2 == 1 else c_fresh

        full_ids = agent._encode_turns_slice(hist + [(0, prompt)], False)

        def _fake_score(p_ids, out_ids, device, thought_prefix=None):
            is_full = (p_ids == full_ids)
            if out_ids == c_stale:
                return -1.15 if is_full else -1.30
            return -1.25 if is_full else -2.40

        lm.generate = _fake_gen  # type: ignore[method-assign]
        lm.score_continuation = _fake_score  # type: ignore[method-assign]
        reply, _ = agent.respond(prompt, n_candidates=2, max_new_tokens=32)
        assert reply == fresh_reply, f"Expected on-topic {fresh_reply!r}, got {reply!r}"


def test_unsupervised_inflection_negation_stem_parity_multilingual(tmp_path):
    import json
    from models.branching_units import GrowingUnitTree
    from models.protomind_core import ConceptRegistry
    from models.unified_agent import UnsupervisedLanguageStats, WorkspaceExtractor

    ja_lines = [
        "りんごはあまいよ。りんごはあまくないよ。",
        "りんごはあまい？ううん、あまくないよ。",
        "バナナはおそいよ。バナナはおそくないよ。",
        "バナナはおそい？ううん、おそくないよ。",
        "トマトはあかいよ。トマトはあかくないよ。",
        "トマトはあかい？ううん、あかくないよ。",
        "空はあおいよ。空はあおくないよ。",
        "空はあおい？ううん、あおくないよ。",
        "雪はしろいよ。雪はしろくないよ。",
    ] * 12
    ja_corp = tmp_path / "ja.jsonl"
    ja_corp.write_text(
        "\n".join(
            json.dumps({"source": "synth", "doc_id": f"d{i//2}", "turn": i % 2, "kind": "dialogue", "speaker": str(i % 2), "text": ln}, ensure_ascii=False)
            for i, ln in enumerate(ja_lines)
        ),
        encoding="utf-8",
    )
    tree = GrowingUnitTree()
    tree.paradigm_clusters = [["あまい", "あまくない", "い", "くない", "よ"]]
    ja_stats = UnsupervisedLanguageStats.fit(ja_corp, tree, tokenizer=None)
    assert "い" in ja_stats.inflection_suffixes, f"Expected 'い' in {ja_stats.inflection_suffixes}"
    ja_ext = WorkspaceExtractor(ja_stats, tree, ConceptRegistry(), tokenizer=None)
    for pos, neg in (("あまいよ", "あまくないよ"), ("おそいよ", "おそくないよ")):
        sp, pp = ja_ext.canonical_element_stem(pos)
        sn, pn = ja_ext.canonical_element_stem(neg)
        assert sp == sn and pp == 1 and pn == -1, (pos, sp, pp, neg, sn, pn)

    # English polarity parity
    en_ext = WorkspaceExtractor(UnsupervisedLanguageStats(neg_units=["not"], connectors=["is"]), GrowingUnitTree(), ConceptRegistry(), tokenizer=None)
    assert en_ext.canonical_element_stem("sweet") == ("sweet", 1)
    assert en_ext.canonical_element_stem("not sweet") == ("sweet", -1)
