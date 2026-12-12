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
    assert abs(float(emb.gate.item()) - 0.10) < 1e-6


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


def test_content_free_turns_stay_social_and_unknown_is_never_rerouted_multilingual():
    """Step 3A: whether a turn is small talk comes from the reader's own verdict (no facts read), not from a
    grounding rule. A question the reader does read keeps its UNKNOWN state, even about a never-mentioned entity."""
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.protomind_core import STATE_SOCIAL, STATE_UNKNOWN
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat

    def _fact(act, subj, rel, obj, pol):
        return {"act": act, "subject": subj, "relation": rel, "object": obj, "polarity": pol,
                "source_frame": "direct", "explicit_uncertain": False, "condition_exclusive": False,
                "condition_subject": "", "condition_text": "", "is_condition_obs": False}

    samples = [
        ("最近仕事忙しい？", "コアラはほにゅうるいだ。", ("コアラ", "ほにゅうるい"), "コアラはあまい？", ("コアラ", "あまい"),
         "ウォンバットはあまい？", ("ウォンバット", "あまい")),
        ("How was your weekend?", "A koala is a mammal.", ("koala", "mammal"), "Is a koala sweet?", ("koala", "sweet"),
         "Is a wombat sweet?", ("wombat", "sweet")),
    ]
    for casual_q, fact_s, fact_so, unk_q, unk_so, new_q, new_so in samples:
        chars = sorted(set(casual_q + fact_s + unk_q + new_q + "あいうabc\n") | set(SPECIAL_TOKENS))
        vocab = CharVocab(chars)
        lm = ProtoMindLM(len(vocab), d_model=16, n_layers=1, n_heads=2, ctx=64, dropout=0.0)
        emb = ThoughtBoxEmbedder(d_model=16, n_prefix=4)
        proj = WorkspaceProjector(d_model=16)
        agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), UnsupervisedLanguageStats(),
                                     device=torch.device("cpu"))
        table = {
            casual_q: [],
            fact_s: [_fact("A", fact_so[0], "is_a", fact_so[1], 1)],
            unk_q: [_fact("Q", unk_so[0], "property", unk_so[1], 0)],
            new_q: [_fact("Q", new_so[0], "property", new_so[1], 0)],
        }

        class _StubV4:
            version = 4

            def extract(self, sent, prev=""):
                return [dict(f) for f in table.get(sent.strip(), [])]

        agent.reading_extractor = _StubV4()
        stat_calls: list[str] = []
        orig_stat = agent.extractor.extract_propositions

        def _spy_stat(text, **kw):
            stat_calls.append(text)
            return orig_stat(text, **kw)

        agent.extractor.extract_propositions = _spy_stat  # type: ignore[method-assign]
        seen_prefix_states: list[int] = []
        orig_tp = agent._thought_prefix

        def _spy_tp(tb_in, surface_hint=""):
            seen_prefix_states.append(tb_in.epistemic_state)
            return orig_tp(tb_in, surface_hint=surface_hint)

        agent._thought_prefix = _spy_tp  # type: ignore[method-assign]
        _, tb_c = agent.respond(casual_q, n_candidates=1, max_new_tokens=8)
        assert tb_c.epistemic_state == STATE_SOCIAL and seen_prefix_states[-1] == STATE_SOCIAL
        assert stat_calls == []  # a content-free question is not re-read by the statistical extractor

        agent.respond(fact_s, n_candidates=1, max_new_tokens=8)
        _, tb_u = agent.respond(unk_q, n_candidates=1, max_new_tokens=8)
        assert tb_u.epistemic_state == STATE_UNKNOWN

        # A never-mentioned entity: the UNKNOWN is kept (no rerouting into small talk)
        agent.reset_conversation()
        _, tb_n = agent.respond(new_q, n_candidates=1, max_new_tokens=8)
        assert tb_n.epistemic_state == STATE_UNKNOWN
        if seen_prefix_states:
            assert seen_prefix_states[-1] != STATE_SOCIAL or tb_n.epistemic_state == STATE_SOCIAL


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
    from models.protomind_core import DESK_ANSWER, DESK_EMPTY
    from train_stage4_dialogue import build_stage4_examples

    cases = [
        {
            "stats": UnsupervisedLanguageStats(connectors=["は", "が"], topic_connectors=["は"], rel_connectors=["が"], copula_endings=["よ", "だよ"]),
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
        assert all(r["desk_sig"] == DESK_EMPTY and not r["desk_ent_ids"] and not r["desk_el_ids"] for r in ex["casual_src"])
        assert any(r["desk_sig"] == DESK_ANSWER and r["desk_ent_ids"] and r["desk_el_ids"] for r in ex["ep_src"])
        assert any(r["epistemic_unknown"] and r["desk_sig"] == DESK_EMPTY for r in ex["ep_src"])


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

        class _ContentFreeReader:  # the reader's verdict: this chat question carries no fact to look up
            version = 4

            def extract(self, sent, prev=""):
                return []

        agent.reading_extractor = _ContentFreeReader()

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


def test_unit_tokenizer_unicode_punctuation_language_agnostic():
    from models.unit_tokenizer import _iter_chunks

    samples = [
        "こんにちは！りんごは「あかい」ですね、きっと。",
        "Wait... What?! \"An apple,\" she said, (is red).",
        "¿Cómo estás? ¡Muy bien!",
        "«Bonjour, ça va ?» — Très bien.",
        "مرحبا، كيف حالك؟",
    ]
    for s in samples:
        chunks = list(_iter_chunks(s))
        assert "".join(chunks) == s
    # Verify non-ASCII punctuation splits cleanly without being glued to adjacent words
    assert "¿" in list(_iter_chunks("¿Cómo estás?"))
    assert "؟" in list(_iter_chunks("حالك؟"))

    tok = UnitTokenizer.fit(samples * 6, vocab_size=500, min_freq=2)
    for s in samples:
        ids = tok.encode(s)
        assert tok.decode(ids) == s
        assert "".join(tok.tokenize_units(s)) == s
        # Punctuation must not be merged into word chunks during fit()
        for piece in tok.token_bytes:
            try:
                ps = piece.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if len(ps) >= 2:
                has_p = any(ch in "¿¡«»؟،。、「」!?" for ch in ps)
                has_l = any(ch.isalpha() for ch in ps)
                assert not (has_p and has_l), f"Spurious punct+letter merge: {ps!r}"


def test_slot_separated_thought_embedder_concept_sensitivity_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.protomind_core import UNKNOWN_MISSING_PROPERTY, UNKNOWN_UNVERIFIED_IDENTITY
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder

    torch.manual_seed(11)
    chars = sorted(set("イルカコアラあまいあたたかいdolphin koala sweet warm\n") | set(SPECIAL_TOKENS))
    vocab = CharVocab(chars)
    lm = ProtoMindLM(len(vocab), d_model=32, n_layers=1, n_heads=2, ctx=32, dropout=0.0, n_prefix=4).eval()
    emb = ThoughtBoxEmbedder(d_model=32, n_prefix=4, slot_separated=True).eval()
    with torch.no_grad():
        emb.gate.fill_(1.0)
        emb.mlp[-1].weight.normal_(std=0.2)

    def _pool(txt: str) -> torch.Tensor:
        ids = vocab.encode(txt)
        x = torch.tensor([ids], dtype=torch.long)
        v, has_v = lm.pool_slot_embeddings(x, torch.ones_like(x, dtype=torch.bool))
        assert bool(has_v.item())
        return v

    for ent_a, ent_b, el_a, el_b in (
        ("イルカ", "コアラ", "あたたかい", "あまい"),
        ("dolphin", "koala", "warm", "sweet"),
    ):
        va, vb = _pool(ent_a), _pool(ent_b)
        ea, eb = _pool(el_a), _pool(el_b)
        st = torch.tensor([STATE_UNKNOWN])
        ac = torch.tensor([ACT_ASK_YN])
        po = torch.tensor([1])
        u0 = torch.tensor([UNKNOWN_MISSING_PROPERTY])
        u1 = torch.tensor([UNKNOWN_UNVERIFIED_IDENTITY])

        p_aa = emb(st, ac, po, entity_vec=va, element_vec=ea, unk_kind_ids=u0)
        p_ba = emb(st, ac, po, entity_vec=vb, element_vec=ea, unk_kind_ids=u0)
        p_ab = emb(st, ac, po, entity_vec=va, element_vec=eb, unk_kind_ids=u0)
        p_uk = emb(st, ac, po, entity_vec=va, element_vec=ea, unk_kind_ids=u1)

        assert p_aa.shape == (1, 4, 32)
        # Slot 0 (state+act) stays invariant while slot 2 (entity), slot 3 (element), slot 1 (unk_kind) respond
        assert (p_aa[0, 0] - p_ba[0, 0]).abs().max().item() < 1e-6
        assert (p_aa[0, 2] - p_ba[0, 2]).abs().max().item() > 1e-3
        assert (p_aa[0, 0] - p_ab[0, 0]).abs().max().item() < 1e-6
        assert (p_aa[0, 3] - p_ab[0, 3]).abs().max().item() > 1e-3
        assert (p_aa[0, 0] - p_uk[0, 0]).abs().max().item() < 1e-6
        assert (p_aa[0, 1] - p_uk[0, 1]).abs().max().item() > 1e-3

    # Backward compatibility: legacy fused checkpoint loads cleanly via from_state_dict()
    legacy = ThoughtBoxEmbedder(d_model=32, n_prefix=4, slot_separated=False)
    loaded_legacy = ThoughtBoxEmbedder.from_state_dict(legacy.state_dict(), d_model=32, n_prefix=4)
    assert not loaded_legacy.slot_separated
    loaded_new = ThoughtBoxEmbedder.from_state_dict(emb.state_dict(), d_model=32, n_prefix=4)
    assert loaded_new.slot_separated


def test_working_desk_content_alignment_penalizes_stale_echo_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat

    cases = [
        {
            "stats": UnsupervisedLanguageStats(connectors=["は", "が"], topic_connectors=["は"], rel_connectors=["が"], neg_units=["ない", "くない"], neg_base="ない", inflection_suffixes=["い"], copula_endings=["よ", "だよ"]),
            "doc": "イルカはほにゅうるいだよ。ほにゅうるいはあたたかいよ。",
            "q1": "イルカはほにゅうるい？",
            "q2": "コアラはあまい？",
            "stale": "うーん、イルカはあたたかいかどうかまだわからないな。",
            "aligned": "うーん、コアラはあまいかどうかまだわからないな。",
        },
        {
            "stats": UnsupervisedLanguageStats(connectors=["is", "are"], topic_connectors=["is"], rel_connectors=["are"], neg_units=["not"], neg_base="not"),
            "doc": "A dolphin is a mammal. A mammal is warm.",
            "q1": "Is a dolphin a mammal?",
            "q2": "Is a koala sweet?",
            "stale": "Hmm, I do not know if a dolphin is warm yet.",
            "aligned": "Hmm, I do not know if a koala is sweet yet.",
        },
    ]
    for case in cases:
        chars = sorted(set(case["doc"] + case["q1"] + case["q2"] + case["stale"] + case["aligned"] + "\n") | set(SPECIAL_TOKENS))
        vocab = CharVocab(chars)
        lm = ProtoMindLM(len(vocab), d_model=16, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
        emb = ThoughtBoxEmbedder(d_model=16, n_prefix=4)
        proj = WorkspaceProjector(d_model=16)
        agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), case["stats"], device=torch.device("cpu"))
        agent.read_document(case["doc"], doc_id="wiki:1")

        # Turn 1 populates desk with dolphin / mammal
        agent.respond(case["q1"], n_candidates=1, max_new_tokens=12)

        c_stale = vocab.encode(case["stale"] + "\n")
        c_aligned = vocab.encode(case["aligned"] + "\n")
        calls = [0]

        def _fake_gen(*args, **kwargs):
            calls[0] += 1
            return c_stale if calls[0] % 2 == 1 else c_aligned

        def _fake_score(p_ids, out_ids, device, thought_prefix=None):
            # Give stale entity echo a higher raw LM score so alignment bonus/penalty is decisive
            return -1.0 if out_ids == c_stale else -1.5

        lm.generate = _fake_gen  # type: ignore[method-assign]
        lm.score_continuation = _fake_score  # type: ignore[method-assign]
        reply, tb = agent.respond(case["q2"], n_candidates=2, max_new_tokens=32)
        assert tb.epistemic_state == STATE_UNKNOWN
        assert reply == case["aligned"], f"Expected entity/element-aligned reply {case['aligned']!r}, got {reply!r}"


def test_stage4_concept_slot_collation_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.protomind_core import DESK_ANSWER, DESK_EMPTY
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder
    from train_stage4_dialogue import _compute_slot_vecs, build_stage4_examples

    cases = [
        (
            UnsupervisedLanguageStats(connectors=["は"], topic_connectors=["は"], copula_endings=["よ", "だよ"]),
            [{"doc_id": "d1", "speaker": "0", "text": "こんにちは！"}, {"doc_id": "d1", "speaker": "1", "text": "こんにちは！"}],
            [
                {"doc_id": "e1", "speaker": "0", "text": "メロンはあまいよ。"},
                {"doc_id": "e1", "speaker": "1", "text": "覚えておくよ。"},
                {"doc_id": "e1", "speaker": "0", "text": "メロンはあまい？"},
                {"doc_id": "e1", "speaker": "1", "text": "うん、メロンはあまいよ。"},
                {"doc_id": "e1", "speaker": "0", "text": "コアラはあまい？"},
                {"doc_id": "e1", "speaker": "1", "text": "わからないな。"},
            ],
        ),
        (
            UnsupervisedLanguageStats(connectors=["is"], topic_connectors=["is"]),
            [{"doc_id": "d2", "speaker": "0", "text": "Hello!"}, {"doc_id": "d2", "speaker": "1", "text": "Hi there!"}],
            [
                {"doc_id": "e2", "speaker": "0", "text": "A melon is sweet."},
                {"doc_id": "e2", "speaker": "1", "text": "Got it."},
                {"doc_id": "e2", "speaker": "0", "text": "Is a melon sweet?"},
                {"doc_id": "e2", "speaker": "1", "text": "Yes, a melon is sweet."},
                {"doc_id": "e2", "speaker": "0", "text": "Is a koala sweet?"},
                {"doc_id": "e2", "speaker": "1", "text": "I do not know."},
            ],
        ),
    ]
    for stats, cas, ep in cases:
        txt = "".join(r["text"] + "\n" for r in cas + ep)
        vocab = CharVocab(sorted(set(txt)) + SPECIAL_TOKENS)
        ex = build_stage4_examples({"cas": [cas], "ep": [ep]}, vocab, GrowingUnitTree(), stats, ctx=128)
        assert all(r["desk_sig"] == DESK_EMPTY and not r["desk_ent_ids"] and not r["desk_el_ids"] and r["desk_unk_kind"] == 0 for r in ex["cas"])
        ep_ans = [r for r in ex["ep"] if r["desk_sig"] == DESK_ANSWER]
        assert len(ep_ans) >= 1 and ep_ans[-1]["desk_ent_ids"] and ep_ans[-1]["desk_el_ids"]

        # Mixed casual + epistemic batch compiles cleanly through pool_slot_embeddings + ThoughtBoxEmbedder(desk_mode=True)
        batch = collate_stage4_batch(
            [ex["cas"][0], ep_ans[-1]], pad_id=0, ctx=128, device=torch.device("cpu"), drop_prob=0.0, rng=random.Random(0), desk_mode=True
        )
        lm = ProtoMindLM(len(vocab), d_model=16, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
        emb = ThoughtBoxEmbedder(d_model=16, n_prefix=4, desk_mode=True)
        ent_v, has_ent, el_v, has_el = _compute_slot_vecs(lm, batch)
        assert not bool(has_ent[0].item()) and bool(has_ent[1].item())
        assert not bool(has_el[0].item()) and bool(has_el[1].item())
        pref = emb(
            batch["desk_sig"], batch["act_id"], batch["desk_pol_idx"],
            entity_vec=ent_v, element_vec=el_v, unk_kind_ids=batch["desk_unk_kind"],
            has_entity=has_ent, has_element=has_el,
        )
        assert pref.shape == (2, 4, 16)


def test_token_level_10slot_thought_embedder_and_resize_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder

    torch.manual_seed(21)
    chars = sorted(set("コアライルカあまいあたたかいkoaladolphinsweetwarm\n") | set(SPECIAL_TOKENS))
    vocab = CharVocab(chars)
    lm = ProtoMindLM(len(vocab), d_model=32, n_layers=1, n_heads=2, ctx=32, dropout=0.0, n_prefix=4)
    orig_ctx_pos = lm.pos.weight[:lm.ctx].detach().clone()
    lm.resize_prefix_positions(10)
    assert lm.n_prefix == 10 and lm.pos.weight.shape == (42, 32)
    assert torch.allclose(lm.pos.weight[:lm.ctx], orig_ctx_pos)
    assert float(lm.pos.weight[lm.ctx:].abs().max().item()) == 0.0

    emb10 = ThoughtBoxEmbedder(d_model=32, n_prefix=10, slot_separated=True).eval()
    assert emb10.token_slots and emb10.n_ent_slots == 4 and emb10.n_el_slots == 4
    with torch.no_grad():
        emb10.gate.fill_(1.0)
        emb10.mlp[-1].weight.normal_(std=0.2)

    for w1, w2, el1, el2 in (
        ("コアラ", "コアイ", "あまい", "あたたかい"),
        ("koa", "koi", "sweet", "warm"),
    ):
        i1 = torch.tensor([vocab.encode(w1)], dtype=torch.long)
        i2 = torch.tensor([vocab.encode(w2)], dtype=torch.long)
        e1_v, e1_m = lm.slot_token_embeddings(i1, torch.ones_like(i1, dtype=torch.bool), max_slots=4)
        e2_v, e2_m = lm.slot_token_embeddings(i2, torch.ones_like(i2, dtype=torch.bool), max_slots=4)

        l1 = torch.tensor([vocab.encode(el1)], dtype=torch.long)
        l2 = torch.tensor([vocab.encode(el2)], dtype=torch.long)
        p1_v, p1_m = lm.slot_token_embeddings(l1, torch.ones_like(l1, dtype=torch.bool), max_slots=4)
        p2_v, p2_m = lm.slot_token_embeddings(l2, torch.ones_like(l2, dtype=torch.bool), max_slots=4)

        st = torch.tensor([STATE_UNKNOWN])
        ac = torch.tensor([ACT_ASK_YN])
        po = torch.tensor([1])
        out_a = emb10(st, ac, po, entity_vec=e1_v, element_vec=p1_v, has_entity=e1_m, has_element=p1_m)
        out_b = emb10(st, ac, po, entity_vec=e2_v, element_vec=p1_v, has_entity=e2_m, has_element=p1_m)
        out_c = emb10(st, ac, po, entity_vec=e1_v, element_vec=p2_v, has_entity=e1_m, has_element=p2_m)

        assert out_a.shape == (1, 10, 32)
        # Slot 0 (state+act) and element slots (6..9) stay identical when only entity changes
        assert (out_a[0, 0] - out_b[0, 0]).abs().max().item() < 1e-6
        assert (out_a[0, 6:] - out_b[0, 6:]).abs().max().item() < 1e-6
        # Entity slot changes at differing token position (`ラ`/`イ` or `a`/`i`)
        assert (out_a[0, 2:6] - out_b[0, 2:6]).abs().max().item() > 1e-3
        # Element slots (6..9) change cleanly when predicate changes while entity slots stay intact
        assert (out_a[0, 2:6] - out_c[0, 2:6]).abs().max().item() < 1e-6
        assert (out_a[0, 6:] - out_c[0, 6:]).abs().max().item() > 1e-3

    # All 3 formats round-trip cleanly through from_state_dict()
    for np_c, ss_c in ((4, False), (4, True), (10, True)):
        m = ThoughtBoxEmbedder(d_model=32, n_prefix=np_c, slot_separated=ss_c)
        loaded = ThoughtBoxEmbedder.from_state_dict(m.state_dict(), d_model=32, n_prefix=4)
        assert loaded.n_prefix == np_c and loaded.slot_separated == ss_c


def test_stage4_distractor_history_augmentation_multilingual():
    rng = random.Random(7)
    base_ep = {
        "u_ids": [4, 5],
        "ids_full": [1, 10, 11, 12, 13, 14],
        "mask_full": [0, 0, 0, 1, 1, 1],
        "ids_drop": [2, 20, 21],
        "mask_drop": [0, 1, 1],
        "state_id": STATE_UNKNOWN,
        "act_id": ACT_ASK_YN,
        "pol_idx": 1,
        "epistemic_unknown": True,
        "ent_ids": [30, 31],
        "el_ids": [40],
        "unk_kind_id": 1,
    }
    other_ep = {
        **base_ep,
        "ids_drop": [2, 50, 51, 52],
        "mask_drop": [0, 1, 1, 1],
        "ent_ids": [60, 61],
    }
    casual_item = {
        "u_ids": [4, 5],
        "ids_full": [1, 70, 71, 72],
        "mask_full": [0, 0, 1, 1],
        "ids_drop": [2, 71, 72],
        "mask_drop": [0, 1, 1],
        "state_id": STATE_SOCIAL,
        "act_id": 3,
        "pol_idx": 1,
        "epistemic_unknown": False,
        "ent_ids": [],
        "el_ids": [],
        "unk_kind_id": 0,
    }
    batch = collate_stage4_batch(
        [base_ep, other_ep, casual_item],
        pad_id=0,
        ctx=64,
        device=torch.device("cpu"),
        drop_prob=0.0,
        rng=rng,
        distractor_prob=1.0,
    )
    # Epistemic item 0 now begins with distractor tokens [2, 50, 51, 52] all masked 0, followed by its own [2, 20, 21]
    assert int(batch["x"][0, 0].item()) == 2 and int(batch["x"][0, 1].item()) in (50, 71)
    assert int(batch["loss_mask"][0].sum().item()) == 2
    # Casual item 2 keeps its untouched ids_full [1, 70, 71, 72]
    assert batch["x"][2, :4].tolist() == [1, 70, 71, 72]


def test_working_desk_focused_candidate_and_long_token_stutter_guard_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat

    torch.manual_seed(3)
    vocab_small = CharVocab(list("abc\n") + SPECIAL_TOKENS)
    lm_s = ProtoMindLM(len(vocab_small), d_model=16, n_layers=1, n_heads=2, ctx=16, dropout=0.0)
    a_id = vocab_small.stoi["a"]
    out = lm_s.generate([vocab_small.stoi["b"]], torch.device("cpu"), max_new_tokens=4, temperature=0.0,
                        no_repeat_ngram_size=2, no_immediate_repeat_ids={a_id}, stop_ids=set())
    for j in range(1, len(out)):
        assert not (out[j] == a_id and out[j - 1] == a_id)

    for prev_q, prev_a, cur_q, stale_r, fresh_r, stats in (
        (
            "イルカはほにゅうるい？", "うん、イルカはほにゅうるいだよ。", "コアラはあまい？",
            "うーん、イルカはあたたかいかどうかまだわからないな。",
            "うーん、コアラはあまいかどうかまだ聞いていないからわからないな。",
            UnsupervisedLanguageStats(connectors=["は"], topic_connectors=["は"], neg_units=["ない", "くない"], neg_base="ない", inflection_suffixes=["い"], copula_endings=["だよ", "よ"]),
        ),
        (
            "Is a dolphin a mammal?", "Yes, a dolphin is a mammal.", "Is a koala sweet?",
            "I do not know if a dolphin is warm.",
            "I have not heard yet if a koala is sweet.",
            UnsupervisedLanguageStats(connectors=["is"], topic_connectors=["is"], neg_units=["not"], neg_base="not"),
        ),
    ):
        txt = "".join([prev_q, prev_a, cur_q, stale_r, fresh_r, "\n"])
        vocab = CharVocab(sorted(set(txt)) + SPECIAL_TOKENS)
        lm = ProtoMindLM(len(vocab), d_model=16, n_layers=1, n_heads=2, ctx=256, dropout=0.0, n_prefix=10)
        emb = ThoughtBoxEmbedder(d_model=16, n_prefix=10, slot_separated=True)
        proj = WorkspaceProjector(d_model=16)
        agent = UnifiedProtoMindChat(vocab, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
        agent.read_document(prev_a, doc_id="wiki:1")
        agent.history_turns = [(0, prev_q), (1, prev_a)]

        seen_prompts: list[int] = []
        c_stale = vocab.encode(stale_r + "\n")
        c_fresh = vocab.encode(fresh_r + "\n")

        def _fake_gen(prompt_ids_in, *args, **kwargs):
            seen_prompts.append(len(prompt_ids_in))
            # Short desk-focused prompt yields fresh_r; long full-history prompt yields stale_r
            return c_fresh if len(prompt_ids_in) < len(vocab.encode(prev_q + prev_a + cur_q)) else c_stale

        def _fake_score(p_ids, out_ids, *args, **kwargs):
            return -1.0 if out_ids == c_stale else -1.5

        lm.generate = _fake_gen  # type: ignore[method-assign]
        lm.score_continuation = _fake_score  # type: ignore[method-assign]
        reply, tb = agent.respond(cur_q, n_candidates=2, max_new_tokens=32)
        assert tb.epistemic_state == STATE_UNKNOWN
        assert len(seen_prompts) >= 2 and min(seen_prompts) < max(seen_prompts)
        assert reply == fresh_r, f"Expected desk-focused reply {fresh_r!r}, got {reply!r}"


def test_full_surface_element_preservation_and_override_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.protomind_core import ACT_ASSERT, ACT_ASK_YN, META_AMBIGUOUS, STATE_UNKNOWN, ThoughtBox
    from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
    from models.unified_agent import UnifiedProtoMindChat, _resolve_thought_slot_strings

    ja_stats = UnsupervisedLanguageStats(
        connectors=["は"], topic_connectors=["は"], neg_units=["ない", "くない"], neg_base="ない",
        inflection_suffixes=["い"], copula_endings=["だよ", "よ"],
    )
    en_stats = UnsupervisedLanguageStats(
        connectors=["is"], topic_connectors=["is"], neg_units=["not"], neg_base="not",
        leading_determiners=["a", "an", "the"],
    )

    for stats, pos_s, neg_s, q_s, exp_stem, exp_surf in (
        (ja_stats, "りんごはあまいよ。", "りんごはあまくないよ。", "コアラはあまい？", "あま", "あまい"),
        (en_stats, "An apple is sweet.", "An apple is not sweet.", "Is a koala sweet?", "sweet", "sweet"),
    ):
        core = ProtoMindCore()
        ext = WorkspaceExtractor(stats, GrowingUnitTree(), core.registry, tokenizer=None)
        p_pos = ext.extract_propositions(pos_s, speaker_id=0, turn_id=1)[0]
        p_neg = ext.extract_propositions(neg_s, speaker_id=0, turn_id=2)[0]
        assert p_pos.element_id == p_neg.element_id
        assert core.registry.element_name(p_pos.element_id) == exp_stem
        assert core.registry.element_surface(p_pos.element_id) == exp_surf

        tb_q = core.step(ext.extract_propositions(q_s, speaker_id=0, turn_id=3)[0])
        _, el_s = _resolve_thought_slot_strings(tb_q, core.registry)
        assert el_s == exp_surf

        # Round-trip dict & Core save/load preserves element_surfaces
        reg_rt = core.registry.from_dict(core.registry.to_dict())
        assert reg_rt.element_surface(p_pos.element_id) == exp_surf

        # override_thought in respond() inherits full surface_element and missing_property unknown_kind
        chars = sorted(set(pos_s + neg_s + q_s + "\n") | set(SPECIAL_TOKENS))
        vocab = CharVocab(chars)
        lm = ProtoMindLM(len(vocab), d_model=16, n_layers=1, n_heads=2, ctx=64, dropout=0.0, n_prefix=10)
        emb = ThoughtBoxEmbedder(d_model=16, n_prefix=10, slot_separated=True)
        proj = WorkspaceProjector(d_model=16)
        agent = UnifiedProtoMindChat(vocab, lm, emb, proj, core, GrowingUnitTree(), stats, device=torch.device("cpu"))
        ov = ThoughtBox(ACT_ASK_YN, STATE_UNKNOWN, META_AMBIGUOUS, polarity=0)
        _, tb_ov = agent.respond(q_s, override_thought=ov, n_candidates=1, max_new_tokens=8)
        assert tb_ov.surface_element == exp_surf
        assert tb_ov.unknown_kind == "missing_property"
        _, el_ov = _resolve_thought_slot_strings(tb_ov, agent.core.registry)
        assert el_ov == exp_surf


def test_build_stage4_examples_per_speaker_isolation_multilingual():
    from models.char_lm import SPECIAL_TOKENS, CharVocab
    from models.protomind_core import DESK_EMPTY
    from train_stage4_dialogue import build_stage4_examples

    ja_docs = {
        "ep_ja": [[
            {"source": "ep_ja", "doc_id": "d1", "turn": 0, "speaker": "0", "text": "イルカはほにゅうるいだよ。"},
            {"source": "ep_ja", "doc_id": "d1", "turn": 1, "speaker": "1", "text": "なるほど、イルカはほにゅうるいなんだね。"},
            {"source": "ep_ja", "doc_id": "d1", "turn": 2, "speaker": "0", "text": "イルカはほにゅうるい？"},
            {"source": "ep_ja", "doc_id": "d1", "turn": 3, "speaker": "1", "text": "うん、イルカはほにゅうるいだよ。"},
            {"source": "ep_ja", "doc_id": "d1", "turn": 4, "speaker": "0", "text": "コアラはあまい？"},
            {"source": "ep_ja", "doc_id": "d1", "turn": 5, "speaker": "1", "text": "うーん、コアラがあまいかどうかはまだ聞いていないな。"},
        ]],
        "soc_ja": [[
            {"source": "soc_ja", "doc_id": "s1", "turn": 0, "speaker": "0", "text": "こんにちは、いい天気ですね。"},
            {"source": "soc_ja", "doc_id": "s1", "turn": 1, "speaker": "1", "text": "ほんと、お散歩日和だね。"},
            {"source": "soc_ja", "doc_id": "s1", "turn": 2, "speaker": "0", "text": "公園に行こうかな。"},
        ]],
    }
    en_docs = {
        "ep_en": [[
            {"source": "ep_en", "doc_id": "e1", "turn": 0, "speaker": "0", "text": "A dolphin is warm."},
            {"source": "ep_en", "doc_id": "e1", "turn": 1, "speaker": "1", "text": "Got it, a dolphin is warm."},
            {"source": "ep_en", "doc_id": "e1", "turn": 2, "speaker": "0", "text": "Is a dolphin warm?"},
            {"source": "ep_en", "doc_id": "e1", "turn": 3, "speaker": "1", "text": "Yes, a dolphin is warm."},
            {"source": "ep_en", "doc_id": "e1", "turn": 4, "speaker": "0", "text": "Is a koala sweet?"},
            {"source": "ep_en", "doc_id": "e1", "turn": 5, "speaker": "1", "text": "I have not heard if a koala is sweet."},
        ]],
        "soc_en": [[
            {"source": "soc_en", "doc_id": "s2", "turn": 0, "speaker": "0", "text": "Hello, nice weather today."},
            {"source": "soc_en", "doc_id": "s2", "turn": 1, "speaker": "1", "text": "Yes, great day for a walk."},
            {"source": "soc_en", "doc_id": "s2", "turn": 2, "speaker": "0", "text": "Maybe I will visit the park."},
        ]],
    }
    ja_stats = UnsupervisedLanguageStats(
        connectors=["は"], topic_connectors=["は"], neg_units=["ない", "くない"], neg_base="ない",
        inflection_suffixes=["い"], copula_endings=["だよ", "よ"],
    )
    en_stats = UnsupervisedLanguageStats(
        connectors=["is"], topic_connectors=["is"], neg_units=["not"], neg_base="not",
        leading_determiners=["a", "an", "the"],
    )

    for docs, stats, ep_key, soc_key, exp_unk_el in (
        (ja_docs, ja_stats, "ep_ja", "soc_ja", "あまい"),
        (en_docs, en_stats, "ep_en", "soc_en", "sweet"),
    ):
        txt = "".join(t["text"] for dlist in docs.values() for d in dlist for t in d) + "\n"
        vocab = CharVocab(sorted(set(txt)) + SPECIAL_TOKENS)
        exs = build_stage4_examples(docs, vocab, GrowingUnitTree(), stats, ctx=128)

        # Asymmetric teaching dialogue: ONLY Learner's 3 responses (ACCEPT, KNOWN, UNKNOWN) emitted
        ep_exs = exs[ep_key]
        assert [e["state_id"] for e in ep_exs] == [STATE_ACCEPT, STATE_KNOWN, STATE_UNKNOWN], ep_exs
        assert ep_exs[1]["pol_idx"] == 2
        assert ep_exs[2]["epistemic_unknown"] is True and ep_exs[2]["unk_kind_id"] == 1
        assert vocab.decode(ep_exs[2]["el_ids"]) == exp_unk_el

        # Symmetric casual dialogue keeps both speakers as DESK_EMPTY with empty desk slots
        soc_exs = exs[soc_key]
        assert len(soc_exs) == 2
        assert all(e["desk_sig"] == DESK_EMPTY and e["desk_el_ids"] == [] and e["desk_ent_ids"] == [] and e["desk_unk_kind"] == 0 for e in soc_exs)
