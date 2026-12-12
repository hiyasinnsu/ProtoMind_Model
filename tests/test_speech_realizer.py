"""Unit tests for Stage 3 SpeechRealizer, EpistemicCalibrator, and UnifiedProtoMindChat wiring."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.atomic_matcher import LoRAAdapter  # noqa: E402
from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab  # noqa: E402
from models.epistemic_calibrator import (  # noqa: E402
    EpistemicCalibrator,
    constant_baseline_metrics,
    evaluate_calibration,
    extract_calibrator_features,
)
from models.protomind_core import (  # noqa: E402
    ACT_ASK_WH,
    ACT_ASK_YN,
    ACT_ASSERT,
    ACT_REVISE,
    ACT_SOCIAL,
    LAYER_KNOWLEDGE,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_REVISED,
    STATE_SOCIAL,
    STATE_UNKNOWN,
    ClaimRecord,
    ProtoMindCore,
    ThoughtBox,
)
from models.speech_realizer import (  # noqa: E402
    SpeechInput,
    SpeechRealizer,
    load_speech_realizer,
    save_speech_realizer,
    speech_lm_loss,
    thoughtbox_to_speech_fields,
)
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unified_agent import GrowingUnitTree, UnifiedProtoMindChat, UnsupervisedLanguageStats  # noqa: E402


def _make_tiny_agent(tmp_path: Path | None = None) -> UnifiedProtoMindChat:
    chars = (
        list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?!:;-_=+|/'\"() \n")
        + list("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん")
        + list("アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン")
        + list("がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽー、。「」？！")
        + list("日本語漢字天気猫犬鳥魚水火木風山川今昨日朝夜私君僕今日好き元気")
    )
    vocab = CharVocab(sorted(set(chars)))
    lm = ProtoMindLM(len(vocab), d_model=32, n_heads=2, n_layers=3, d_ff=64, ctx=256, arch="modern")
    embedder = ThoughtBoxEmbedder(d_model=32, n_prefix=2)
    projector = WorkspaceProjector(d_model=32)
    core = ProtoMindCore()
    tree = GrowingUnitTree()
    ls = UnsupervisedLanguageStats()
    return UnifiedProtoMindChat(vocab, lm, embedder, projector, core, tree, ls, device=torch.device("cpu"))


def test_c3_should_use_speech_realizer_rules_and_free_chat_rate() -> None:
    agent = _make_tiny_agent()
    adapter = LoRAAdapter(agent.lm, [0, 1, 2], r=4, alpha=8.0, dropout=0.0)
    agent.speech_realizer = SpeechRealizer(agent.lm, agent.vocab, adapter, agent.device)

    # UNKNOWN + ASK_YN MUST trigger even when the subject entity has ZERO LTM claims
    tb_unk_empty = ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_UNKNOWN, meta_class=2, entity_id=None)
    assert agent._should_use_speech_realizer(tb_unk_empty) is True

    # STATE_ACCEPT MUST NOT trigger SpeechRealizer
    tb_accept = ThoughtBox(speech_act=ACT_ASSERT, epistemic_state=STATE_ACCEPT, meta_class=0)
    assert agent._should_use_speech_realizer(tb_accept) is False

    # Other valid epistemic states DO trigger on ASK_YN / ASSERT / REVISE
    for st in (STATE_KNOWN, STATE_DERIVED, STATE_CONTRADICTORY, STATE_REVISED):
        assert agent._should_use_speech_realizer(ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=st, meta_class=0)) is True
        assert agent._should_use_speech_realizer(ThoughtBox(speech_act=ACT_REVISE, epistemic_state=st, meta_class=0)) is True
    assert agent._should_use_speech_realizer(ThoughtBox(speech_act=ACT_SOCIAL, epistemic_state=STATE_SOCIAL, meta_class=0)) is False
    # Step 3A: every UNKNOWN WH question is voiced by the state-conditioned realizer (no rerouting to base-LM chat)
    assert agent._should_use_speech_realizer(ThoughtBox(speech_act=ACT_ASK_WH, epistemic_state=STATE_UNKNOWN, meta_class=2)) is True

    # Check free-chat trigger rate on 40 JA/EN conversational sentences <= 5%
    free_chat_40 = [
        "こんにちは！", "おはようございます。", "おやすみなさい。", "ありがとう！",
        "今日はいい天気ですね。", "ちょっと眠いです。", "お腹が空いたな。", "コーヒーが飲みたいです。",
        "昨日は映画を見ました。", "音楽を聴くのが好きです。", "最近どうですか。", "また話しましょう。",
        "すみません、急いでいます。", "それは楽しそうですね。", "わあ、すごいですね！", "なるほど、わかります。",
        "猫ってかわいいですよね。", "今日は忙しい一日でした。", "明日もよろしくお願いします。", "元気でいてください。",
        "Hello there!", "Good morning!", "Good night!", "Thank you very much!",
        "The weather is nice today.", "I feel a bit sleepy.", "I would love some coffee.", "I watched a movie yesterday.",
        "I really enjoy listening to music.", "Let's talk again soon.", "Sorry, I'm in a hurry.", "That sounds fun!",
        "Wow, that is amazing!", "I see what you mean.", "Cats are very cute.", "Today was a busy day.",
        "Nice to meet you.", "Have a great weekend!", "Take care of yourself.", "Haha, that's funny.",
    ]
    triggered = 0
    for sent in free_chat_40:
        agent.reset_conversation(clear_memory=True)
        _, tb = agent.respond(sent, n_candidates=1, temperature=0.0, fast_greedy=True)
        if agent._should_use_speech_realizer(tb):
            triggered += 1
    assert triggered / len(free_chat_40) <= 0.05, f"free_chat trigger rate {triggered}/{len(free_chat_40)} exceeded 5%"

    # WH unknowns trigger SpeechRealizer whether or not the entity is in LTM (honest UNKNOWN, no confabulation)
    agent.reset_conversation(clear_memory=True)
    agent.core.morph_suffixes = frozenset({"", "s"})
    e_doc = agent.core.registry.get_or_create_concept("thurnwells")
    el_doc = agent.core.registry.get_or_create_element("store warmth")
    agent.core.ltm.add_verified_claim(
        ClaimRecord(entity_id=e_doc, element_id=el_doc, polarity=1, doc_id="doc0", memory_layer=LAYER_KNOWLEDGE)
    )
    e_sing = agent.core.registry.get_or_create_concept("thurnwell")
    e_chat = agent.core.registry.get_or_create_concept("your favorite color")
    assert agent._should_use_speech_realizer(
        ThoughtBox(speech_act=ACT_ASK_WH, epistemic_state=STATE_UNKNOWN, meta_class=2, entity_id=e_doc, unknown_kind="missing_property")
    ) is True
    assert agent._should_use_speech_realizer(
        ThoughtBox(speech_act=ACT_ASK_WH, epistemic_state=STATE_UNKNOWN, meta_class=2, entity_id=e_sing, unknown_kind="missing_property")
    ) is True
    assert agent._should_use_speech_realizer(
        ThoughtBox(speech_act=ACT_ASK_WH, epistemic_state=STATE_KNOWN, meta_class=0, entity_id=e_doc)
    ) is False
    assert agent._should_use_speech_realizer(
        ThoughtBox(speech_act=ACT_ASK_WH, epistemic_state=STATE_UNKNOWN, meta_class=2, entity_id=e_chat)
    ) is True

    # _extract_turn_props_with_mode strict act=='W' handling never leaks stat ASSERT/ASK_YN when WH is predicted
    class _MockV4W:
        version = 4
        use_roster = False
        def extract(self, sentence, prev=""):
            return [{"act": "W", "subject": "thurnwell", "relation": "none", "object": "", "polarity": 0}]

    from models.protomind_core import Proposition as _Prop
    class _MockStatInject:
        def _is_valid_concept_surface(self, s):
            return bool(s.strip())
        def _get_or_create_concept(self, s):
            return agent.core.registry.get_or_create_concept(s)
        def extract_propositions(self, sent, **kwargs):
            return [_Prop(ACT_ASSERT, entity_id=e_sing, element_id=el_doc, polarity=1, raw_text=sent)]

    saved_re, saved_ex = agent.reading_extractor, agent.extractor
    try:
        agent.reading_extractor = _MockV4W()
        agent.extractor = _MockStatInject()
        wh_props = agent._extract_turn_props_with_mode("What pitch does a thurnwell make?", speaker_id=0, turn_id=1, doc_id="chat")
        assert len(wh_props) == 1
        assert wh_props[0].speech_act == ACT_ASK_WH and wh_props[0].element_id is None and wh_props[0].entity_id == e_sing
    finally:
        agent.reading_extractor, agent.extractor = saved_re, saved_ex


def test_h3_unattached_identical_and_save_load_roundtrip(tmp_path: Path) -> None:
    agent_a = _make_tiny_agent()
    agent_a.read_document("Glimvars store iron.", doc_id="d1", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
    agent_b = copy.deepcopy(agent_a)

    torch.manual_seed(123)
    rep_a, tb_a = agent_a.respond("Do glimvars store iron?", n_candidates=1, temperature=0.0, fast_greedy=True)
    torch.manual_seed(123)
    rep_b, tb_b = agent_b.respond("Do glimvars store iron?", n_candidates=1, temperature=0.0, fast_greedy=True)
    assert rep_a == rep_b
    assert tb_a.raw_epistemic_confidence is None and tb_b.raw_epistemic_confidence is None

    # Attach SpeechRealizer & EpistemicCalibrator, save, reload, and verify identical output & calibrated conf
    adapter = LoRAAdapter(agent_a.lm, [0, 1, 2], r=4, alpha=8.0, dropout=0.0)
    sr_path = tmp_path / "sr.pt"
    save_speech_realizer(sr_path, adapter, extra={"max_new": 16, "version": 1})
    cal = EpistemicCalibrator(weights=[0.8, -1.2, 0.3, 0.6, 0.4, -0.5, -0.4, -0.7], bias=0.1)
    cal_path = tmp_path / "cal.json"
    cal.save(cal_path)

    agent_a.attach_speech_realizer(sr_path)
    agent_a.attach_epistemic_calibrator(cal_path)
    save_dir = tmp_path / "saved_agent"
    agent_a.save(save_dir)
    loaded = UnifiedProtoMindChat.load(save_dir, device=torch.device("cpu"))
    assert loaded.speech_realizer is not None
    assert loaded.epistemic_calibrator is not None

    torch.manual_seed(99)
    r1, t1 = agent_a.respond("Do glimvars store iron?", n_candidates=1, temperature=0.0)
    torch.manual_seed(99)
    r2, t2 = loaded.respond("Do glimvars store iron?", n_candidates=1, temperature=0.0)
    assert r1 == r2
    assert t1.raw_epistemic_confidence is not None
    assert t1.confidence == pytest.approx(t2.confidence, abs=1e-6)
    assert len(agent_a.vocab.encode(r1)) <= 16


def test_speech_lm_loss_grad_accum_equivalence() -> None:
    agent = _make_tiny_agent()
    lm, vocab = agent.lm.eval(), agent.vocab
    for p in lm.parameters():
        p.requires_grad_(False)
    adapter_full = LoRAAdapter(lm, [0, 1, 2], r=4, alpha=8.0, dropout=0.0)
    adapter_acc = LoRAAdapter(lm, [0, 1, 2], r=4, alpha=8.0, dropout=0.0)
    adapter_acc.load_state_dict(adapter_full.state_dict())

    inp = SpeechInput(vocab)
    seqs = [
        (
            inp.prompt_from_fields(question="Do glimvars store iron?", state="KNOWN", polarity=1, entity="glimvars", trait="store iron"),
            inp.target("Yes, glimvars store iron."),
        ),
        (
            inp.prompt_from_fields(question="Do glimvars weigh 12kg?", state="UNKNOWN", polarity=0, unknown_kind="missing_property", entity="glimvars"),
            inp.target("I do not know."),
        ),
        (
            inp.prompt_from_fields(question="Do marsh glimvars store iron?", state="KNOWN", polarity=-1, entity="marsh glimvars", trait="store iron"),
            inp.target("No, marsh glimvars do not store iron."),
        ),
        (
            inp.prompt_from_fields(question="Glimvars do not store iron.", state="CONFLICT", polarity=1, entity="glimvars", trait="store iron"),
            inp.target("That contradicts the notes; glimvars store iron."),
        ),
    ]

    for p in adapter_full.parameters():
        p.grad = None
    loss_full = speech_lm_loss(lm, adapter_full, seqs, torch.device("cpu"), reduction="mean")
    loss_full.backward()

    for p in adapter_acc.parameters():
        p.grad = None
    tot_tok = 0
    for b in (seqs[:2], seqs[2:]):
        for p_ids, t_ids in b:
            tot_tok += len(p_ids) + len(t_ids) - len(p_ids)
    for b in (seqs[:2], seqs[2:]):
        ls, _ = speech_lm_loss(lm, adapter_acc, b, torch.device("cpu"), reduction="sum")
        (ls / float(tot_tok)).backward()

    max_diff = 0.0
    for p1, p2 in zip(adapter_full.parameters(), adapter_acc.parameters()):
        assert p1.grad is not None and p2.grad is not None
        max_diff = max(max_diff, float((p1.grad - p2.grad).abs().max().item()))
    assert max_diff < 1e-5, f"grad-accum max diff {max_diff} >= 1e-5"


def test_epistemic_calibrator_auroc_and_roundtrip(tmp_path: Path) -> None:
    feats: list[list[float]] = []
    labels: list[int] = []
    for i in range(60):
        if i % 3 == 0:
            tb = ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_KNOWN, meta_class=0, confidence=0.92, raw_match_confidence=0.90)
            y = 1 if i % 15 != 0 else 0
        elif i % 3 == 1:
            tb = ThoughtBox(
                speech_act=ACT_ASK_YN, epistemic_state=STATE_UNKNOWN, meta_class=2,
                confidence=0.45, raw_match_confidence=0.25, min_unrelated_prob=0.82, candidate_atom_count=2,
                evidence_source_frame="hearsay_or_draft",
            )
            y = 0 if i % 12 != 1 else 1
        else:
            tb = ThoughtBox(speech_act=ACT_REVISE, epistemic_state=STATE_CONTRADICTORY, meta_class=3, confidence=0.80, raw_match_confidence=0.78)
            y = 1 if i % 9 != 2 else 0
        feats.append(extract_calibrator_features(tb))
        labels.append(y)

    cal = EpistemicCalibrator().fit(feats, labels, l2=0.5)
    probs = cal.predict_batch(feats)
    m_cal = evaluate_calibration(probs, labels)
    m_const = constant_baseline_metrics(labels)
    assert m_cal["auroc"] is not None and m_cal["auroc"] > (m_const["auroc"] or 0.5) + 0.15
    assert m_cal["brier_score"] < m_const["brier_score"]

    p_out = tmp_path / "epistemic_calibrator.json"
    cal.save(p_out)
    cal2 = EpistemicCalibrator.load(p_out)
    assert cal2.predict_batch(feats) == pytest.approx(probs, abs=1e-6)


def test_eval_meta_v1_defaults_to_dev_refuses_sealed_and_calls_set_case() -> None:
    import subprocess
    from analysis import eval_meta_v1

    res_help = subprocess.run(
        [sys.executable, "-X", "utf8", str(ROOT / "analysis" / "eval_meta_v1.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--allow-sealed" in res_help.stdout
    assert "--faithful-oracle-cache" in res_help.stdout

    for sp in ("heldout", "alt"):
        res_refuse = subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "analysis" / "eval_meta_v1.py"), "--split", sp, "--check-only"],
            capture_output=True,
            text=True,
        )
        assert res_refuse.returncode != 0
        assert "allow-sealed" in (res_refuse.stderr + res_refuse.stdout)

    calls: list[tuple[str, str]] = []

    class _FakeRunner:
        def set_case(self, case: dict) -> None:
            calls.append(("set_case", str(case["id"])))

        def reset_and_load(self, d: dict, context_docs: list[str]) -> None:
            calls.append(("reset_and_load", str(d["id"])))

        def ask(self, case: dict, turn: dict, lang: str) -> dict:
            calls.append(("ask", str(case["id"])))
            return {
                "reply": "はい、記録にあります。",
                "confidence": 0.9,
                "epistemic_state": 0,
                "polarity": 1,
                "rule_id": "fake",
            }

    fake_doc = {
        "domains": [
            {
                "id": "dom1",
                "lang": "ja",
                "prose": ["Test prose."],
                "cases": [
                    {
                        "id": "c_1",
                        "pair_id": "p_1",
                        "axis": "abstention",
                        "item": "ans_direct",
                        "turns": [
                            {
                                "prompt": "Q?",
                                "expected_behavior": "answer_yes",
                                "expected_states": [0],
                                "expected_polarity": 1,
                                "keywords": ["記録"],
                            }
                        ],
                    }
                ],
            }
        ]
    }
    rows = eval_meta_v1.run_benchmark(fake_doc, lambda: _FakeRunner())
    assert len(rows) == 1
    assert calls == [("set_case", "c_1"), ("reset_and_load", "dom1"), ("ask", "c_1")]


def test_sr2_fields_guard_version2_max_new_and_v2_data_validators(tmp_path: Path) -> None:
    from scripts import build_speech_realizer_v2_data as sr2_data

    # 1. thoughtbox_to_speech_fields v2 EV guard
    tb_mp = ThoughtBox(
        speech_act=ACT_ASK_YN,
        epistemic_state=STATE_UNKNOWN,
        meta_class=2,
        unknown_kind="missing_property",
        evidence_text="Bexlors store rainwater in tubers.",
        inquiry_text="",
    )
    assert thoughtbox_to_speech_fields("Do bexlors bloom at dawn?", tb_mp, version=2)["evidence"] == ""

    tb_mc = ThoughtBox(
        speech_act=ACT_ASK_YN,
        epistemic_state=STATE_UNKNOWN,
        meta_class=2,
        unknown_kind="missing_condition",
        evidence_text="fallback",
        inquiry_text="frost persists past sunrise",
    )
    assert thoughtbox_to_speech_fields("Do lingering flowers fold?", tb_mc)["evidence"] == "frost persists past sunrise"

    tb_known = ThoughtBox(
        speech_act=ACT_ASK_YN,
        epistemic_state=STATE_KNOWN,
        meta_class=0,
        polarity=1,
        evidence_text="Bexlors store rainwater in tubers.",
    )
    assert thoughtbox_to_speech_fields("Do bexlors store rainwater?", tb_known)["evidence"] == "Bexlors store rainwater in tubers."

    # 2. SpeechRealizer version=2 defaults max_new=56 and round-trips cleanly
    agent = _make_tiny_agent()
    ad = LoRAAdapter(agent.lm, [0, 1, 2], r=4, alpha=8.0, dropout=0.0)
    sr1 = SpeechRealizer(agent.lm, agent.vocab, ad, agent.device)
    assert sr1.version == 1 and sr1.max_new == 40
    sr2 = SpeechRealizer(agent.lm, agent.vocab, ad, agent.device, version=2)
    assert sr2.version == 2 and sr2.max_new == 56
    ckpt = tmp_path / "sr2.pt"
    save_speech_realizer(ckpt, sr2.adapter, extra={"version": 2})
    sr2_loaded = load_speech_realizer(ckpt, agent.lm, agent.vocab, agent.device)
    assert sr2_loaded.version == 2 and sr2_loaded.max_new == 56

    # 3. build_speech_realizer_v2_data: no sealed paths/imports & strict runtime validators
    import ast

    src_txt = (ROOT / "scripts" / "build_speech_realizer_v2_data.py").read_text(encoding="utf-8")
    tree = ast.parse(src_txt)
    imported_names: set[str] = set()
    str_literals: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.add(node.module)
            for al in node.names:
                imported_names.add(al.name)
        elif isinstance(node, ast.Import):
            for al in node.names:
                imported_names.add(al.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            str_literals.append(node.value)
    assert "score_meta_turn" not in imported_names and "SPLITS" not in imported_names
    assert not any("meta_eval_v1.json" in s or "meta_eval_v1_alt.json" in s for s in str_literals)
    assert set(sr2_data.UNSEALED_REF_SPLITS.keys()) == {"dev", "sw_train", "sw_val", "sw_cal"}

    planned = sr2_data.plan_calls_v2(12, 20261214)
    assert len(planned) == 12
    assert sum(1 for t in planned if t["lang"] == "ja") == 6
    assert sum(1 for t in planned if t["kind"] == "solo") == 6

    empty_refs = {"dev": {"ja": [], "en": []}}
    ok_mp, why_mp = sr2_data.validate_sr2_record(
        {
            "lang": "en", "state": "UNKNOWN", "polarity": 0, "unknown_kind": "missing_property",
            "source_frame": "direct", "question": "Does a copper kettle hum?", "entity": "copper kettle",
            "answer_entity": "", "trait": "hum softly", "evidence": "",
            "reply": "The notes do not state that.",
        },
        vocab=agent.vocab, max_out=56, split_texts=empty_refs, blocked_names=set(),
    )
    assert ok_mp, why_mp

    bad_mp_q, why_mp_q = sr2_data.validate_sr2_record(
        {
            "lang": "en", "state": "UNKNOWN", "polarity": 0, "unknown_kind": "missing_property",
            "source_frame": "direct", "question": "Does a copper kettle hum?", "entity": "copper kettle",
            "answer_entity": "", "trait": "hum softly", "evidence": "",
            "reply": "Which subtype of copper kettle is it?",
        },
        vocab=agent.vocab, max_out=56, split_texts=empty_refs, blocked_names=set(),
    )
    assert not bad_mp_q and why_mp_q == "unk_abstention_has_qmark"

    bad_conf_q, why_conf_q = sr2_data.validate_sr2_record(
        {
            "lang": "en", "state": "CONFLICT", "polarity": -1, "unknown_kind": "none",
            "source_frame": "direct", "question": "Does a copper kettle hum?", "entity": "copper kettle",
            "answer_entity": "", "trait": "hum softly", "evidence": "does not hum",
            "reply": "That contradicts the notes; copper kettle does not hum.",
        },
        vocab=agent.vocab, max_out=56, split_texts=empty_refs, blocked_names=set(),
    )
    assert not bad_conf_q and why_conf_q == "conflict_q_is_question"

    # 4. dedup_sr2_rows keeps flip pairs atomic, drops prompt echoes, and limits duplicate templates
    echo_row = {
        "lang": "ja", "entity": "テスト器", "answer_entity": "", "trait": "水に浮く",
        "question": "テスト器は水に浮く？", "evidence": "", "reply": "はい、水に浮きます。", "pair_id": "",
    }
    p1_a = {"lang": "en", "entity": "alpha", "answer_entity": "", "trait": "t", "question": "Is alpha warm?", "evidence": "e1", "reply": "Yes, alpha is warm.", "pair_id": "p1"}
    p1_b = {"lang": "en", "entity": "alpha", "answer_entity": "", "trait": "t", "question": "Is alpha warm?", "evidence": "e2", "reply": "No, alpha is not warm.", "pair_id": "p1"}
    p2_a = {"lang": "en", "entity": "beta", "answer_entity": "", "trait": "t", "question": "Is beta cold?", "evidence": "e1", "reply": "Unknown from notes.", "pair_id": "p2"}
    p2_b = {"lang": "en", "entity": "beta", "answer_entity": "", "trait": "t", "question": "Is beta cold?", "evidence": "e2", "reply": "No, beta is not cold.", "pair_id": "p2"}
    s_dup_q = {"lang": "en", "entity": "gamma", "answer_entity": "", "trait": "t", "question": "Is gamma warm?", "evidence": "e3", "reply": "Unknown from notes.", "pair_id": ""}
    s_r2 = {"lang": "en", "entity": "delta", "answer_entity": "", "trait": "t", "question": "Does delta shine?", "evidence": "", "reply": "Unknown from notes.", "pair_id": ""}
    s_r3 = {"lang": "en", "entity": "epsilon", "answer_entity": "", "trait": "t", "question": "Does epsilon hum?", "evidence": "", "reply": "Unknown from notes.", "pair_id": ""}
    deduped = sr2_data.dedup_sr2_rows(
        [echo_row, p1_a, p1_b, p2_a, p2_b, s_dup_q, s_r2, s_r3],
        max_per_q_group=1,
        max_per_reply=2,
    )
    assert [r["entity"] for r in deduped] == ["alpha", "alpha", "beta", "beta", "delta"]


def test_train_speech_realizer_entity_grouped_split_and_struct_fidelity() -> None:
    from scripts.train_speech_realizer import _is_structurally_faithful, stratify_dev_by_pair

    rows = [
        {"lang": "en", "state": "KNOWN", "entity": "Alpha", "pair_id": "p1"},
        {"lang": "en", "state": "KNOWN", "entity": "Alpha", "pair_id": ""},
        {"lang": "en", "state": "KNOWN", "entity": "Beta", "pair_id": "p2"},
        {"lang": "en", "state": "KNOWN", "entity": "Beta", "pair_id": "p2"},
        {"lang": "en", "state": "KNOWN", "entity": "Gamma", "pair_id": ""},
        {"lang": "en", "state": "KNOWN", "entity": "Delta", "pair_id": ""},
        {"lang": "en", "state": "KNOWN", "entity": "Epsilon", "pair_id": ""},
    ]
    tr, dv = stratify_dev_by_pair(rows, frac=0.3, seed=20261215)
    tr_ents = {r["entity"].casefold() for r in tr}
    dv_ents = {r["entity"].casefold() for r in dv}
    assert tr and dv
    assert tr_ents.isdisjoint(dv_ents)

    assert _is_structurally_faithful({"state": "UNKNOWN", "unknown_kind": "missing_property"}, "Not in the notes.", 56, 5)
    assert not _is_structurally_faithful({"state": "UNKNOWN", "unknown_kind": "missing_property"}, "Is it cold?", 56, 4)
    assert _is_structurally_faithful({"state": "UNKNOWN", "unknown_kind": "missing_condition"}, "Does rain fall?", 56, 4)
    assert not _is_structurally_faithful({"state": "UNKNOWN", "unknown_kind": "missing_condition"}, "Yes it does.", 56, 4)
    assert _is_structurally_faithful(
        {"state": "UNKNOWN", "unknown_kind": "unresolved_difference", "answer_entity": "subA", "evidence": "subA"},
        "Is it subA?",
        56,
        4,
    )


def test_fixA_select_speech_question_and_fixB_version3_uk_split() -> None:
    from models.protomind_core import ConceptRegistry, Proposition
    from models.unified_agent import _attach_sentence_context, _select_speech_question

    # Fix A: multi-sentence JA/EN focus cases + fallback
    cases = [
        ("咲きますか？気になっています。", "咲きますか？", "咲きますか？", ACT_ASK_YN),
        ("咲くよね？本当？", "咲く", "咲くよね？", ACT_ASK_YN),
        ("Additional detail: X is Y. Does X bloom?", "Does X bloom?", "Does X bloom?", ACT_ASK_YN),
        ("Dr. Smith asked if it blooms?", "Dr. Smith asked if it blooms?", "Dr. Smith asked if it blooms?", ACT_ASK_YN),
    ]
    for full_u, raw_cl, expected_ctx, act in cases:
        # Simulate runtime _reading_fact_to_prop setting context_text="canon_subj obj"
        p0 = Proposition(speech_act=act, raw_text=raw_cl, context_text="canon_subj obj")
        p1 = Proposition(speech_act=ACT_ASK_YN, raw_text="extra", context_text="extra obj")
        _attach_sentence_context([p0, p1], full_u)
        tb0 = ThoughtBox(speech_act=act, epistemic_state=STATE_UNKNOWN, meta_class=2)
        tb1 = ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_UNKNOWN, meta_class=2)
        assert _select_speech_question(full_u, [p0, p1], [tb0, tb1], tb0) == expected_ctx

    # Fallback when tb is override or not in step_tbs
    tb_ovr = ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_KNOWN, meta_class=0)
    assert _select_speech_question("Fallback text?", [], [], tb_ovr) == "Fallback text?"

    # Fix B: version >= 3 splits unresolved_difference into subtype_inquiry / distinct_identity / unresolved_difference
    reg = ConceptRegistry()
    e_id = reg.get_or_create_concept("bexlor")
    sub_id = reg.get_or_create_concept("ash bexlor")
    other_id = reg.get_or_create_concept("sornite")

    tb_sub = ThoughtBox(
        speech_act=ACT_ASK_YN, epistemic_state=STATE_UNKNOWN, meta_class=2, polarity=0,
        entity_id=e_id, inquiry_entity_id=sub_id, inquiry_text="ash bexlor",
        unknown_kind="unresolved_difference",
    )
    assert thoughtbox_to_speech_fields("Does it bloom?", tb_sub, reg, version=2)["unknown_kind"] == "unresolved_difference"
    f_sub_v3 = thoughtbox_to_speech_fields("Does it bloom?", tb_sub, reg, version=3)
    assert f_sub_v3["unknown_kind"] == "subtype_inquiry" and f_sub_v3["answer_entity"] == "ash bexlor"

    tb_diff = ThoughtBox(
        speech_act=ACT_REVISE, epistemic_state=STATE_UNKNOWN, meta_class=2, polarity=-1,
        entity_id=e_id, answer_entity_id=other_id, unknown_kind="unresolved_difference",
    )
    assert thoughtbox_to_speech_fields("Are they same?", tb_diff, reg, version=2)["unknown_kind"] == "unresolved_difference"
    assert thoughtbox_to_speech_fields("Are they same?", tb_diff, reg, version=3)["unknown_kind"] == "distinct_identity"

    tb_plain_unres = ThoughtBox(
        speech_act=ACT_ASK_YN, epistemic_state=STATE_UNKNOWN, meta_class=2, polarity=0,
        entity_id=e_id, unknown_kind="unresolved_difference",
    )
    assert thoughtbox_to_speech_fields("Does it bloom?", tb_plain_unres, reg, version=3)["unknown_kind"] == "unresolved_difference"


def test_sr2b_structural_validator_and_augment():
    from pathlib import Path
    from models.unified_agent import MinimalSubstitutionTokenizer
    from scripts.train_speech_realizer import _is_structurally_faithful
    from scripts.build_speech_realizer_v2_data import augment_multisource_q, validate_sr2_record

    # 1. _is_structurally_faithful for subtype_inquiry & distinct_identity
    assert _is_structurally_faithful({"state": "UNKNOWN", "unknown_kind": "subtype_inquiry"}, "Is it red-bark?", 56, 8)
    assert not _is_structurally_faithful({"state": "UNKNOWN", "unknown_kind": "subtype_inquiry"}, "It is unclear.", 56, 8)
    assert _is_structurally_faithful({"state": "UNKNOWN", "unknown_kind": "distinct_identity"}, "They are separate species.", 56, 8)
    assert not _is_structurally_faithful({"state": "UNKNOWN", "unknown_kind": "distinct_identity"}, "Are they distinct?", 56, 8)

    # 2. validate_sr2_record for subtype_inquiry & distinct_identity
    vocab = MinimalSubstitutionTokenizer.load(Path("runs/stage8_pm_v7_2_s2c/dynamic_unit_tokenizer.json"))
    empty_splits: dict[str, dict[str, list[str]]] = {"dev": {"ja": [], "en": []}}
    ok_sub, why_sub = validate_sr2_record(
        {
            "lang": "en", "state": "UNKNOWN", "polarity": 0, "unknown_kind": "subtype_inquiry",
            "source_frame": "direct", "question": "Does ferro-slate float?", "entity": "ferro-slate",
            "answer_entity": "banded ferro-slate", "trait": "float in brine",
            "evidence": "banded ferro-slate", "reply": "Do you mean banded ferro-slate?",
        },
        vocab=vocab, max_out=56, split_texts=empty_splits, blocked_names=set(),
    )
    assert ok_sub, why_sub
    bad_sub, why_bad = validate_sr2_record(
        {
            "lang": "en", "state": "UNKNOWN", "polarity": 0, "unknown_kind": "subtype_inquiry",
            "source_frame": "direct", "question": "Does ferro-slate float?", "entity": "ferro-slate",
            "answer_entity": "banded ferro-slate", "trait": "float in brine",
            "evidence": "banded ferro-slate", "reply": "Records are insufficient.",
        },
        vocab=vocab, max_out=56, split_texts=empty_splits, blocked_names=set(),
    )
    assert not bad_sub and why_bad == "subtype_inquiry_mismatch"

    ok_dist, why_dist = validate_sr2_record(
        {
            "lang": "en", "state": "UNKNOWN", "polarity": -1, "unknown_kind": "distinct_identity",
            "source_frame": "direct", "question": "Are A and B the same?", "entity": "kestrel-fern",
            "answer_entity": "river-fern", "trait": "",
            "evidence": "", "reply": "Kestrel-fern and river-fern are distinct.",
        },
        vocab=vocab, max_out=56, split_texts=empty_splits, blocked_names=set(),
    )
    assert ok_dist, why_dist

    # 3. augment_multisource_q: equal JA/EN rate, skips CONFLICT & distinct_identity
    sample_rows = []
    for i in range(20):
        sample_rows.append({
            "lang": "en", "slot_tag": "known_pos_note", "state": "KNOWN", "polarity": 1,
            "unknown_kind": "none", "source_frame": "direct",
            "question": f"Does E{i} glow?", "entity": f"E{i}", "answer_entity": "",
            "trait": "glow", "evidence": f"E{i} glows at dusk", "reply": f"Yes, E{i} glows.",
        })
        sample_rows.append({
            "lang": "ja", "slot_tag": "known_pos_note", "state": "KNOWN", "polarity": 1,
            "unknown_kind": "none", "source_frame": "direct",
            "question": f"対象{i}は光りますか？", "entity": f"対象{i}", "answer_entity": "",
            "trait": "光る", "evidence": f"対象{i}は夕方に光る", "reply": f"はい、対象{i}は光ります。",
        })
    sample_rows.append({
        "lang": "en", "slot_tag": "conflict_pos", "state": "CONFLICT", "polarity": 1,
        "unknown_kind": "none", "source_frame": "direct",
        "question": "EC does not shine.", "entity": "EC", "answer_entity": "",
        "trait": "shine", "evidence": "EC shines", "reply": "Actually EC shines.",
    })
    sample_rows.append({
        "lang": "ja", "slot_tag": "unk_unres_shape3", "state": "UNKNOWN", "polarity": -1,
        "unknown_kind": "distinct_identity", "source_frame": "direct",
        "question": "XとYは同じですか？", "entity": "X", "answer_entity": "Y",
        "trait": "", "evidence": "", "reply": "XとYは別物です。",
    })
    aug = augment_multisource_q(sample_rows, vocab, frac=0.15, seed=20261216, max_ctx=512)
    en_aug = sum(1 for r in aug if r["lang"] == "en" and r.get("multisource_aug"))
    ja_aug = sum(1 for r in aug if r["lang"] == "ja" and r.get("multisource_aug"))
    assert en_aug == 3 and ja_aug == 3
    assert not aug[-2].get("multisource_aug")
    assert not aug[-1].get("multisource_aug")

    # Flip pair preservation: both sides with same pair_id retain identical question under frac=1.0
    paired_rows = [
        {
            "lang": "en", "slot_tag": "known_flip_a", "state": "KNOWN", "polarity": 1,
            "unknown_kind": "none", "source_frame": "direct",
            "question": "Does Z0 bloom?", "entity": "Z0", "answer_entity": "",
            "trait": "bloom", "evidence": "Z0 blooms in spring", "reply": "Yes, Z0 blooms.", "pair_id": "p_test",
        },
        {
            "lang": "en", "slot_tag": "known_flip_b", "state": "KNOWN", "polarity": -1,
            "unknown_kind": "none", "source_frame": "direct",
            "question": "Does Z0 bloom?", "entity": "Z0", "answer_entity": "",
            "trait": "bloom", "evidence": "Z0 never blooms", "reply": "No, Z0 does not bloom.", "pair_id": "p_test",
        },
        {
            "lang": "en", "slot_tag": "known_pos_note", "state": "KNOWN", "polarity": 1,
            "unknown_kind": "none", "source_frame": "direct",
            "question": "Does Z1 float?", "entity": "Z1", "answer_entity": "",
            "trait": "float", "evidence": "Z1 floats in clear brine", "reply": "Yes, Z1 floats.", "pair_id": "",
        },
    ]
    aug_pair = augment_multisource_q(paired_rows, vocab, frac=1.0, seed=20261216, max_ctx=512)
    assert aug_pair[0]["question"] == aug_pair[1]["question"]
    assert aug_pair[0].get("multisource_aug") and aug_pair[1].get("multisource_aug")


def test_epistemic_calibrator_loo_cv_and_val_gate(tmp_path: Path):
    import json
    from models.epistemic_calibrator import EpistemicCalibrator, extract_calibrator_features
    from models.protomind_core import ThoughtBox, STATE_KNOWN, STATE_UNKNOWN, STATE_CONTRADICTORY, ACT_ASK_YN
    from scripts.train_epistemic_calibrator import fit_and_validate_calibrator

    # Verify v2 8-feature extraction separates answered_match_prob vs answered_is_direct vs UNKNOWN
    f_match = extract_calibrator_features(ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_KNOWN, meta_class=0, confidence=0.88, raw_match_confidence=0.88))
    f_direct = extract_calibrator_features(ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_KNOWN, meta_class=0, confidence=1.0, raw_match_confidence=0.0))
    f_unk = extract_calibrator_features(ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_UNKNOWN, meta_class=2, confidence=0.0, raw_match_confidence=0.85, min_unrelated_prob=0.90, candidate_atom_count=1))
    assert f_match[3] == pytest.approx(0.88) and f_match[4] == 0.0
    assert f_direct[3] == 0.0 and f_direct[4] == 1.0
    assert f_unk[3] == 0.0 and f_unk[4] == 0.0 and f_unk[5] == pytest.approx(0.90) and f_unk[6] == 1.0

    # Construct 6 cal worlds and 6 val worlds using 8-feature schema where higher answered_match_prob improves accuracy
    # and UNKNOWN with high min_unrelated_prob is calibrated accurately.
    cal_rows = []
    for wi in range(6):
        wid = f"cal_w{wi}"
        cal_rows.append({"world_id": wid, "epistemic_state": 0, "raw_conf": 0.94, "features": [1.0, 0.0, 0.0, 0.94, 0.0, 0.0, 0.0, 0.0], "internal_ok": True})
        cal_rows.append({"world_id": wid, "epistemic_state": 0, "raw_conf": 0.67, "features": [1.0, 0.0, 0.0, 0.67, 0.0, 0.0, 0.0, 0.0], "internal_ok": False})
        cal_rows.append({"world_id": wid, "epistemic_state": 2, "raw_conf": 0.0, "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.92, 1.0, 0.0], "internal_ok": True})
        cal_rows.append({"world_id": wid, "epistemic_state": 2, "raw_conf": 0.0, "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.15, 0.0, 0.0], "internal_ok": False})
    cal_rows.append({"world_id": "cal_w0", "epistemic_state": 6, "raw_conf": 0.85, "features": [0.0] * 8, "internal_ok": True})

    val_rows = []
    for wi in range(6):
        wid = f"val_w{wi}"
        val_rows.append({"world_id": wid, "epistemic_state": 0, "raw_conf": 0.95, "features": [1.0, 0.0, 0.0, 0.95, 0.0, 0.0, 0.0, 0.0], "internal_ok": True})
        val_rows.append({"world_id": wid, "epistemic_state": 0, "raw_conf": 0.68, "features": [1.0, 0.0, 0.0, 0.68, 0.0, 0.0, 0.0, 0.0], "internal_ok": False})
        val_rows.append({"world_id": wid, "epistemic_state": 2, "raw_conf": 0.0, "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.90, 1.0, 0.0], "internal_ok": True})
        val_rows.append({"world_id": wid, "epistemic_state": 2, "raw_conf": 0.0, "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.10, 0.0, 0.0], "internal_ok": False})
    val_rows.append({"world_id": "val_w0", "epistemic_state": 6, "raw_conf": 0.80, "features": [0.0] * 8, "internal_ok": True})

    cal, rep = fit_and_validate_calibrator(cal_rows, val_rows, l2_grid=(0.1, 1.0, 10.0))
    assert rep["n_cal_worlds"] == 6 and rep["n_val_worlds"] == 6
    assert rep["n_fit_epistemic_turns"] == 24 and rep["n_cal_turns"] == 25
    assert abs(rep["cal_const_val"]["constant_prob"] - 13 / 25) < 1e-4
    assert rep["weights"]["answered_match_prob"] >= 0.0
    assert rep["cal_kd_auroc"] >= rep["raw_kd_auroc"] - 0.02
    assert rep["gate_passed"] is True
    assert rep["world_cluster_boot"]["win_rate_vs_cal_const"] > 0.9
    assert cal.extra["best_l2"] == rep["best_l2"]

    # Reject mismatched kind/feature_names in EpistemicCalibrator.load
    bad_p = tmp_path / "bad_cal.json"
    bad_p.write_text(json.dumps({"kind": "epistemic_calibrator_logreg_v1", "feature_names": ["x"] * 7, "weights": [0.0] * 7, "bias": 0.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible calibrator schema"):
        EpistemicCalibrator.load(bad_p)


def test_debugger_remediation_safeguards():
    import json as _json
    from analysis import eval_meta_v1
    from models.protomind_core import ACT_ASK_YN, ConceptRegistry, Proposition, STATE_UNKNOWN, ThoughtBox
    from models.speech_realizer import thoughtbox_to_speech_fields
    from models.unified_agent import _select_speech_question
    from scripts.train_speech_realizer import _is_structurally_faithful

    # 1. version=1 keeps EV on STATE_UNKNOWN, version>=2 clears it
    reg = ConceptRegistry()
    e_id = reg.get_or_create_concept("glimvar")
    tb_unk = ThoughtBox(
        speech_act=ACT_ASK_YN, epistemic_state=STATE_UNKNOWN, meta_class=2, polarity=0,
        entity_id=e_id, unknown_kind="missing_property", evidence_text="Glimvars store iron.",
    )
    assert thoughtbox_to_speech_fields("Do glimvars sink?", tb_unk, reg, version=1)["evidence"] == "Glimvars store iron."
    assert thoughtbox_to_speech_fields("Do glimvars sink?", tb_unk, reg, version=2)["evidence"] == ""

    # 2. _is_structurally_faithful rejects '?' on KNOWN/DERIVED/CONFLICT/REVISED
    for st in ("KNOWN", "DERIVED", "CONFLICT", "REVISED"):
        assert not _is_structurally_faithful({"state": st, "unknown_kind": "none"}, "Is that right?", 56, 6)
        assert not _is_structurally_faithful({"state": st, "unknown_kind": "none"}, "本当ですか？", 56, 6)
        assert _is_structurally_faithful({"state": st, "unknown_kind": "none"}, "Yes, that holds.", 56, 6)

    # 2b. _is_structurally_faithful enforces answer_entity presence on subtype_inquiry and '?' on missing_condition
    sub_row = {"state": "UNKNOWN", "unknown_kind": "subtype_inquiry", "entity": "個体B", "answer_entity": "ツキシロ亜種"}
    assert not _is_structurally_faithful(sub_row, "亜種ごとに違うため決められません。個体Bのことですか？", 56, 20)
    assert not _is_structurally_faithful(sub_row, "ツキシロ亜種かもしれません。", 56, 15)
    assert _is_structurally_faithful(sub_row, "亜種ごとに違うため判断できません。個体Bはツキシロ亜種ですか？", 56, 25)
    assert not _is_structurally_faithful({"state": "UNKNOWN", "unknown_kind": "missing_condition"}, "条件が記録にないため分かりません。", 56, 16)
    assert _is_structurally_faithful({"state": "UNKNOWN", "unknown_kind": "missing_condition"}, "湿度が高い状態が今も続いていますか？", 56, 16)

    # 3. _select_speech_question prefers '?'-terminated sentence over preceding declarative containing same short raw_text
    tb_q = ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_UNKNOWN, meta_class=2)
    p = Proposition(raw_text="iron", context_text="glimvar iron", speech_act=ACT_ASK_YN)
    chosen = _select_speech_question("Iron exists. Does it store iron?", [p], [tb_q], tb_q)
    assert chosen == "Does it store iron?"

    # 4. eval_meta_v1.check_set(..., split='dev', check_sealed_cross=False) passes cleanly
    dev_doc = _json.loads((ROOT / "analysis" / "meta_eval_v1_dev.json").read_text(encoding="utf-8"))
    assert eval_meta_v1.check_set(dev_doc, split="dev", deep=False, check_sealed_cross=False) == []


def test_sr_group_id_split_and_pol_flip_metrics() -> None:
    from scripts.train_speech_realizer import evaluate, stratify_dev_by_pair

    # 1. group_id prevents unrelated rows sharing `entity="specimen A"` from collapsing into one cluster
    rows = []
    for i in range(10):
        rows.append({
            "lang": "en",
            "state": "DERIVED",
            "polarity": -1 if i % 2 == 0 else 1,
            "unknown_kind": "none",
            "source_frame": "direct",
            "entity": "specimen A",
            "answer_entity": "",
            "trait": "glow in dark",
            "evidence": f"Kind {i} do not glow.",
            "question": f"Case {i}: does specimen A glow?",
            "reply": f"No, specimen A does not glow ({i})." if i % 2 == 0 else f"Yes, specimen A glows ({i}).",
            "group_id": f"grp_{i}",
        })
    tr, dv = stratify_dev_by_pair(rows, frac=0.2, seed=42)
    assert len(dv) == 2 and len(tr) == 8
    assert {r["group_id"] for r in tr}.isdisjoint({r["group_id"] for r in dv})

    # 2. evaluate() reports pol_flip_acc, pol_flip_margin, by_bucket_nll, and same_ea_rate cleanly
    agent = _make_tiny_agent()
    adapter = LoRAAdapter(agent.lm, [0, 1, 2], r=4, alpha=8.0, dropout=0.0)
    sr = SpeechRealizer(agent.lm, agent.vocab, adapter, agent.device, max_new=32, version=3)
    res = evaluate(sr, dv, limit=0)
    assert res["n"] == 2
    assert res["pol_flip_n"] == 2
    assert res["pol_flip_acc"] is not None and 0.0 <= res["pol_flip_acc"] <= 1.0
    assert res["pol_flip_margin"] is not None
    assert "en|DERIVED|none" in res["by_bucket_nll"]
    assert res["same_ea_rate"] == 0.0


def test_sr_state_flip_cosine_and_by_source() -> None:
    from scripts.train_speech_realizer import _scheduled_lr, evaluate

    # 1. Cosine LR warmup + decay to 0.10 * base_lr
    lrs = [_scheduled_lr(i, 100, 1.5e-4, schedule="cosine", warmup_frac=0.10, min_ratio=0.10) for i in range(100)]
    assert abs(lrs[0] - 1.5e-5) < 1e-9
    assert abs(lrs[9] - 1.5e-4) < 1e-9
    assert lrs[50] < 1.5e-4 and lrs[50] > 0.15e-4
    assert abs(lrs[-1] - 0.10 * 1.5e-4) < 1e-9
    assert _scheduled_lr(0, 100, 1.5e-4, schedule="constant") == 1.5e-4

    # 2. evaluate() reports state_flip_* and by_source_nll
    agent = _make_tiny_agent()
    adapter = LoRAAdapter(agent.lm, [0, 1, 2], r=4, alpha=8.0, dropout=0.0)
    sr = SpeechRealizer(agent.lm, agent.vocab, adapter, agent.device, max_new=32, version=3)
    rows = [
        {
            "lang": "ja", "state": "UNKNOWN", "polarity": 0, "unknown_kind": "missing_property",
            "source_frame": "direct", "entity": "サンプルX", "answer_entity": "", "trait": "光る",
            "evidence": "", "question": "サンプルXは光りますか？", "reply": "記録にないため分かりません。",
            "source": "v3d_supp", "group_id": "s1",
        },
        {
            "lang": "ja", "state": "KNOWN", "polarity": -1, "unknown_kind": "none",
            "source_frame": "direct", "entity": "サンプルY", "answer_entity": "", "trait": "浮く",
            "evidence": "サンプルYは浮かない。", "question": "サンプルYは浮きますか？", "reply": "いいえ、サンプルYは浮きません。",
            "source": "v2b", "group_id": "s2",
        },
    ]
    res = evaluate(sr, rows, limit=0)
    assert res["state_flip_n"] == 2
    assert res["state_flip_acc"] is not None and 0.0 <= res["state_flip_acc"] <= 1.0
    assert res["state_flip_margin"] is not None
    assert "v3d_supp" in res["by_source_nll"] and "v2b" in res["by_source_nll"]


def test_stage46c2b_resolve_wh_subject_entity() -> None:
    """Verify clean single-concept WH resolution without substring-scan rescue."""
    agent = _make_tiny_agent()
    adapter = LoRAAdapter(agent.lm, [0, 1, 2], r=4, alpha=8.0, dropout=0.0)
    agent.speech_realizer = SpeechRealizer(agent.lm, agent.vocab, adapter, agent.device)

    el_exist = agent.core.registry.get_or_create_element("glows")
    for ent_name in ("quelmist", "vornleaf", "ミラレンティス"):
        eid = agent.core.registry.get_or_create_concept(ent_name)
        agent.core.ltm.add_verified_claim(
            ClaimRecord(entity_id=eid, element_id=el_exist, polarity=1, doc_id="doc0", memory_layer=LAYER_KNOWLEDGE)
        )

    for exact_wh in ("quelmist", "ミラレンティス"):
        cid = agent._resolve_wh_subject_entity(exact_wh)
        assert cid == agent.core.registry.surface_to_concept[_canon_key_test(exact_wh)]
        tb = ThoughtBox(speech_act=ACT_ASK_WH, epistemic_state=STATE_UNKNOWN, meta_class=2, entity_id=cid)
        assert agent._should_use_speech_realizer(tb) is True

    # Compound phrase creates its own ungrounded concept rather than substring-scanning LTM
    comp_cid = agent._resolve_wh_subject_entity("vornleaf sap")
    assert comp_cid is not None and comp_cid != agent.core.registry.surface_to_concept["vornleaf"]
    tb_comp = ThoughtBox(speech_act=ACT_ASK_WH, epistemic_state=STATE_UNKNOWN, meta_class=2, entity_id=comp_cid)
    assert agent._should_use_speech_realizer(tb_comp) is True

    # Step 3A: an ungrounded WH phrase stays non-LTM, and its UNKNOWN is still voiced honestly by the realizer
    chat_cid = agent._resolve_wh_subject_entity("your favorite color")
    assert chat_cid is not None
    tb_chat = ThoughtBox(speech_act=ACT_ASK_WH, epistemic_state=STATE_UNKNOWN, meta_class=2, entity_id=chat_cid)
    assert agent._should_use_speech_realizer(tb_chat) is True

    # Follow-up @prev after an exact WH turn keeps canonical 'quelmist'
    class _SpyWhFollowup:
        version = 4
        use_roster = False

        def extract(self, sentence, prev="", **kwargs):
            if "What does" in sentence:
                return [{"act": "W", "subject": "quelmist", "relation": "property", "object": "", "polarity": 0}]
            return [{"act": "Q", "subject": "@prev", "relation": "property", "object": "glows", "polarity": 0}]

    agent.reading_extractor = _SpyWhFollowup()
    props_follow = agent._reading_props("What does the quelmist hold? Does it emit glows?", speaker_id=0, turn_id=0, doc_id="doc_w")
    assert len(props_follow) == 1
    assert props_follow[0].entity_id == agent.core.registry.surface_to_concept["quelmist"]


def _canon_key_test(s: str) -> str:
    return " ".join(s.lower().split())









def test_answer_fields_name_the_asked_participant_bilingual() -> None:
    """Step 3A: an answer is spoken about the participant asked about, not the memory subject it was settled on."""
    from models.protomind_core import ConceptRegistry, ThoughtBox as _TB, ACT_ASK_YN as _YN, META_SOLVABLE as _MS

    for asked, mem, trait in (
        ("ミラレンティスの葉裏の気孔", "ミラレンティス", "開いている"),
        ("the thurnwell's outer seams", "thurnwell", "split in frost"),
    ):
        reg = ConceptRegistry()
        a_id = reg.get_or_create_concept(asked)
        m_id = reg.get_or_create_concept(mem)
        tb = _TB(speech_act=_YN, epistemic_state=STATE_DERIVED, meta_class=_MS, entity_id=m_id, polarity=1,
                 surface_element=trait, evidence_text=f"{mem} rule text", query_entity_id=a_id)
        f3 = thoughtbox_to_speech_fields("q?", tb, registry=reg, version=3)
        assert f3["entity"] == reg.concept_name(a_id)
        assert f3["evidence"] == f"{mem} rule text"
        # older realizer versions keep their trained interface
        assert thoughtbox_to_speech_fields("q?", tb, registry=reg, version=2)["entity"] == reg.concept_name(m_id)
        # unanswered states keep the reasoning entity (e.g. the individual a subtype question is about)
        tb_u = _TB(speech_act=_YN, epistemic_state=STATE_UNKNOWN, meta_class=_MS, entity_id=m_id, query_entity_id=a_id)
        assert thoughtbox_to_speech_fields("q?", tb_u, registry=reg, version=3)["entity"] == reg.concept_name(m_id)
