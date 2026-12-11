"""Reading extractor (memory entrance, 2026-12-05): line format, detachable LoRA, and storage into ProtoMind."""

from __future__ import annotations

import torch

from models.reading_extractor import ReadingExtractor, ReadingInput, linearize, parse_lines, reading_lm_loss


class _Vocab:
    """Byte vocabulary with the 4 special units first (pad, turn A, turn B, document separator)."""

    def __init__(self) -> None:
        from models.char_lm import DOC_SEP, TURN_A, TURN_B

        self.special_to_id = {"<pad>": 0, TURN_A: 1, TURN_B: 2, DOC_SEP: 3}

    def encode(self, s: str) -> list[int]:
        return [4 + (b % 60) for b in s.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        return bytes((i - 4) for i in ids if i >= 4).decode("utf-8", errors="ignore")


def _tiny_lm():
    from models.thought_lm import ProtoMindLM

    torch.manual_seed(0)
    cfg = {"arch": "modern", "d_model": 32, "n_layers": 3, "n_heads": 4, "n_kv_heads": 2, "d_ff": 64, "ctx": 128, "dropout": 0.0}
    return ProtoMindLM.from_config(64, cfg).eval()


def test_line_format_round_trip_ja_en() -> None:
    facts = [
        {"subject": "ユキブリンドルモク", "relation": "is_a", "object": "ブリンドルモク", "polarity": 1},
        {"subject": "ユキブリンドルモク", "relation": "property", "object": "種を食べる", "polarity": -1},
        {"subject": "snow brindlemok", "relation": "property", "object": "eat seeds", "polarity": -1},
    ]
    assert parse_lines(linearize(facts)) == facts
    # malformed lines are ignored, duplicates collapse
    assert parse_lines("x | ? | y | +\nbad line\n" + linearize(facts[:1]) + "\n" + linearize(facts[:1])) == facts[:1]
    assert parse_lines("") == []


def test_reading_lora_is_detachable_and_trains_only_lora() -> None:
    from models.atomic_matcher import LoRAAdapter

    lm = _tiny_lm()
    for p in lm.parameters():
        p.requires_grad_(False)
    x = torch.tensor([[1, 5, 9, 12, 3]])
    with torch.no_grad():
        before = lm(x).clone()
    adapter = LoRAAdapter(lm, layers=[0, 1, 2], r=4, alpha=8, dropout=0.0)
    for d in adapter.deltas.values():
        torch.nn.init.normal_(d.B, std=0.5)
    inp = ReadingInput(_Vocab(), max_out=16)
    seqs = [(inp.prompt("Snow brindlemoks are a kind of brindlemok.", ""), inp.target([{"subject": "a", "relation": "is_a", "object": "b", "polarity": 1}]))]
    loss = reading_lm_loss(lm, adapter, seqs, torch.device("cpu"))
    loss.backward()
    assert all(p.grad is None for p in lm.parameters())
    assert any(d.B.grad is not None for d in adapter.deltas.values())
    ext = ReadingExtractor(lm, _Vocab(), adapter, torch.device("cpu"), max_new=6)
    ext.extract("ブリンドルモクは冬眠せず、冬も木の実を集める。", "")
    with torch.no_grad():
        assert torch.equal(lm(x), before)  # bit-identical outside extraction
    assert all("forward" not in mod.__dict__ for blk in lm.blocks for mod in blk.modules())


def test_extracted_facts_are_stored_with_their_own_polarity_and_no_double_registration_ja_en() -> None:
    """Storage path of `UnifiedProtoMindChat._reading_props` on a scripted extractor (no LM needed)."""
    from models.protomind_core import REL_IS_A
    from models.unified_agent import UnifiedProtoMindChat

    class Scripted:
        def __init__(self, table):
            self.table = table

        def extract(self, sentence, prev=""):
            return [dict(f) for f in self.table.get(sentence.strip(), [])]

    for text, table, child, parent, pred in (
        ("ユキブリンドルモクはブリンドルモクの一種だ。ブリンドルモクは種を食べるが、ユキブリンドルモクは種を食べない。",
         {"ユキブリンドルモクはブリンドルモクの一種だ。": [{"subject": "ユキブリンドルモク", "relation": "is_a", "object": "ブリンドルモク", "polarity": 1}],
          "ブリンドルモクは種を食べるが、ユキブリンドルモクは種を食べない。": [
              {"subject": "ブリンドルモク", "relation": "property", "object": "種を食べる", "polarity": 1},
              {"subject": "ユキブリンドルモク", "relation": "property", "object": "種を食べる", "polarity": -1}]},
         "ユキブリンドルモク", "ブリンドルモク", "種を食べる"),
        ("Snow brindlemoks are a kind of brindlemok. Although brindlemoks eat seeds, snow brindlemoks do not eat seeds.",
         {"Snow brindlemoks are a kind of brindlemok.": [{"subject": "snow brindlemok", "relation": "is_a", "object": "brindlemok", "polarity": 1}],
          "Although brindlemoks eat seeds, snow brindlemoks do not eat seeds.": [
              {"subject": "brindlemok", "relation": "property", "object": "eat seeds", "polarity": 1},
              {"subject": "snow brindlemok", "relation": "property", "object": "eat seeds", "polarity": -1}]},
         "snow brindlemok", "brindlemok", "eat seeds"),
    ):
        agent = UnifiedProtoMindChat.__new__(UnifiedProtoMindChat)
        props_store: dict = {}

        class _Ext:
            def __init__(self):
                self.names: dict[str, int] = {}

            def _is_valid_concept_surface(self, s):
                return bool(s.strip())

            def _get_or_create_concept(self, s):
                return self.names.setdefault(s, len(self.names))

            def canonical_element_surface(self, s):
                return s.lower(), s, 1

            def _register_element_with_tokens(self, stem, surf, pol=1, raw_pred=""):
                return props_store.setdefault(stem, 100 + len(props_store))

        agent.extractor = _Ext()
        agent.reading_extractor = Scripted(table)
        props = agent._reading_props(text, doc_id="t", speaker_id=2)
        names = agent.extractor.names
        isa = [p for p in props if p.element_id == REL_IS_A]
        assert len(isa) == 1 and isa[0].entity_id == names[child] and isa[0].target_entity_id == names[parent]
        el = props_store[pred.lower()]
        by = {(p.entity_id, p.polarity) for p in props if p.element_id == el}
        assert by == {(names[parent], 1), (names[child], -1)}
        # the classification sentence did not also become a property of the child
        assert not any(p.element_id != REL_IS_A and p.entity_id == names[child] and p.element_id != el for p in props)


def test_v4_syntax_failure_retries_without_prev() -> None:
    from models.atomic_matcher import LoRAAdapter
    from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab

    lm = _tiny_lm()
    chars = sorted(set("AQWCR:=+-?u!| abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\n")) + [TURN_A, TURN_B, DOC_SEP]
    vocab = CharVocab(chars)
    ext = ReadingExtractor(lm, vocab, LoRAAdapter(lm, layers=[0], r=2, alpha=4, dropout=0.0), torch.device("cpu"), version=4)

    calls: list[str] = []

    def _stub_decode(sentence: str, prev: str = "") -> list[int]:
        calls.append(prev)
        if prev:
            return vocab.encode("Q | Sample A | Sample A | : | bloom | 0 | - | - | -") if "Sample" in sentence else []
        return vocab.encode("Q | Sample A | : | bloom | 0 | - | - | -")

    ext._decode_raw = _stub_decode  # type: ignore[method-assign]
    # 1. Non-empty malformed output with prev != "" -> retries with prev == ""
    out1 = ext.extract("Does Sample A bloom?", "Additional detail.")
    assert calls == ["Additional detail.", ""]
    assert len(out1) == 1 and out1[0]["act"] == "Q" and out1[0]["subject"] == "Sample A"

    # 2. Legitimate empty output (out == []) -> MUST NOT retry
    calls.clear()
    out2 = ext.extract("Just a greeting.", "Earlier remark.")
    assert calls == ["Earlier remark."]
    assert out2 == []


def test_reading_lm_loss_token_weighted_grad_accum() -> None:
    from models.atomic_matcher import LoRAAdapter
    from models.reading_extractor import reading_lm_loss

    torch.manual_seed(42)
    lm = _tiny_lm().eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    # Build two adapters with identical weights and zero dropout
    ad_full = LoRAAdapter(lm, layers=[0, 1], r=2, alpha=4.0, dropout=0.0)
    ad_acc = LoRAAdapter(lm, layers=[0, 1], r=2, alpha=4.0, dropout=0.0)
    ad_acc.load_state_dict(ad_full.state_dict())

    seqs = [
        ([1, 2, 3], [4, 5]),
        ([1, 2, 3, 4], [5, 6, 7, 8, 9, 10]),
        ([2, 3], [6]),
        ([1, 3, 5, 7], [8, 9, 10, 11]),
    ]
    dev = torch.device("cpu")
    ad_full.train()
    loss_full = reading_lm_loss(lm, ad_full, seqs, dev, reduction="mean")
    loss_full.backward()

    ad_acc.train()
    tot_tok = sum(len(t) for _, t in seqs)
    loss_acc_total = 0.0
    for mb in (seqs[:2], seqs[2:]):
        ls, n_tok = reading_lm_loss(lm, ad_acc, mb, dev, reduction="sum")
        assert n_tok == sum(len(t) for _, t in mb)
        (ls / float(tot_tok)).backward()
        loss_acc_total += float(ls.item())
    assert abs((loss_acc_total / float(tot_tok)) - float(loss_full.item())) < 1e-6

    grads_full = [p.grad.detach().clone() for p in ad_full.parameters() if p.grad is not None]
    grads_acc = [p.grad.detach().clone() for p in ad_acc.parameters() if p.grad is not None]
    assert len(grads_full) == len(grads_acc) and len(grads_full) > 0
    for gf, ga in zip(grads_full, grads_acc):
        assert torch.max(torch.abs(gf - ga)).item() < 1e-5


def test_rows_to_examples_drop_empty_preserves_prev_on_train_and_dev() -> None:
    from scripts.train_reading_extractor import _rows_to_examples, is_dev

    tr_pid = next(f"tr_{i}" for i in range(100) if not is_dev(f"tr_{i}"))
    dv_pid = next(f"dv_{i}" for i in range(100) if is_dev(f"dv_{i}"))
    rows = [
        {
            "passage_id": tr_pid,
            "lang": "en",
            "sentences": [
                {"text": "Children play here.", "facts": []},
                {"text": "They climb oaks.", "facts": [{"subject": "Children", "relation": "property", "object": "climb oaks", "polarity": 1}]},
            ],
        },
        {
            "passage_id": dv_pid,
            "lang": "en",
            "sentences": [
                {"text": "First dev filler.", "facts": []},
                {"text": "Bears sleep here.", "facts": [{"subject": "Bears", "relation": "property", "object": "sleep here", "polarity": 1}]},
            ],
        },
    ]
    tr, dv = _rows_to_examples(rows, drop_empty=True)
    assert len(tr) == 1 and tr[0]["text"] == "They climb oaks." and tr[0]["prev"] == "Children play here."
    assert len(dv) == 1 and dv[0]["text"] == "Bears sleep here." and dv[0]["prev"] == "First dev filler."

    # Strictly prior-sentence entities (sentences 0..i-1 only, zero future leakage)
    rows_multi = [{
        "passage_id": tr_pid,
        "lang": "en",
        "sentences": [
            {"text": "Alpha exists.", "facts": [{"subject": "Alpha", "relation": "is_a", "object": "Mineral", "polarity": 1}]},
            {"text": "Beta glows.", "facts": [{"subject": "Beta", "relation": "property", "object": "glows", "polarity": 1}]},
            {"text": "Gamma waits.", "facts": [{"subject": "Gamma", "relation": "property", "object": "waits", "polarity": 1}]},
        ],
    }]
    tr_m, _ = _rows_to_examples(rows_multi)
    assert tr_m[0]["prior_entities"] == []
    assert tr_m[1]["prior_entities"] == ["alpha", "mineral"]
    assert tr_m[2]["prior_entities"] == ["alpha", "mineral", "beta"]

    # Nested passage-level subsampling: 25% <= 50% <= 100%
    from scripts.train_reading_extractor import subsample_new_train_passages

    synth = [{"pid": f"p_{i:02d}", "lang": "en", "text": f"s{j}"} for i in range(40) for j in range(3)]
    sub25, pids25, tot = subsample_new_train_passages(synth, 0.25, 20261205)
    sub50, pids50, _ = subsample_new_train_passages(synth, 0.50, 20261205)
    sub100, pids100, _ = subsample_new_train_passages(synth, 1.0, 20261205)
    assert tot == 40 and len(pids25) == 10 and len(pids50) == 20 and len(pids100) == 40
    assert pids25 < pids50 < pids100
    assert len(sub25) == 30 and len(sub50) == 60 and len(sub100) == 120


def test_build_adjacent_join_examples_respects_rules_and_bounds() -> None:
    from scripts.train_reading_extractor import build_adjacent_join_examples

    bv = _Vocab()
    inp = ReadingInput(bv, max_prev=80, max_sent=96, max_out=200)
    f1 = {"act": "A", "subject": "Alpha", "relation": "is_a", "object": "Mineral", "polarity": 1, "source_frame": "direct"}
    f2 = {"act": "A", "subject": "Alpha", "relation": "property", "object": "glow", "polarity": 1, "source_frame": "direct"}
    ex_orig = [
        {"pid": "p1", "lang": "en", "src": "s1", "idx": 0, "prev": "", "text": "Is Alpha unknown?", "facts": [f1], "prior_entities": []},
        {"pid": "p1", "lang": "en", "src": "s1", "idx": 1, "prev": "Is Alpha unknown?", "text": "Alpha glows.", "facts": [f1, f2], "prior_entities": ["alpha"]},
        {"pid": "p1", "lang": "en", "src": "s1", "idx": 2, "prev": "Alpha glows.", "text": "It warms stones.", "facts": [f2], "prior_entities": ["alpha"]},
        # Too-long pair must be skipped without truncation
        {"pid": "p2", "lang": "en", "src": "s1", "idx": 0, "prev": "", "text": "A " + "x" * 70 + ".", "facts": [f1]},
        {"pid": "p2", "lang": "en", "src": "s1", "idx": 1, "prev": "x", "text": "B " + "y" * 70 + ".", "facts": [f2]},
    ]
    snap = [dict(x) for x in ex_orig]
    joined = build_adjacent_join_examples(ex_orig, 0.25, 42, bv, inp, version=4)
    # idx 0 ends with '?' so skipped; p2 exceeds max_sent so skipped; only p1 (1, 2) qualifies
    assert len(joined) == 1
    j0 = joined[0]
    assert j0["prev"] == "Is Alpha unknown?"
    assert j0["text"].startswith("Alpha glows") and j0["text"].endswith("It warms stones.")
    # Deduplicated union of f1+f2 and f2 -> 2 facts
    assert len(j0["facts"]) == 2
    assert j0["prior_entities"] == ["alpha"]
    # Input untouched
    assert ex_orig == snap


def test_constrain_subject_span_blocks_hallucination_and_preserves_multibyte_ja_en() -> None:
    from models.atomic_matcher import LoRAAdapter
    from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab
    from models.reading_extractor import _build_span_sources

    lm = _tiny_lm()
    chars = sorted(set("AQWCR:=+-?u!| abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\n")) + [TURN_A, TURN_B, DOC_SEP]
    vocab = CharVocab(chars)
    ext = ReadingExtractor(
        lm, vocab, LoRAAdapter(lm, layers=[0], r=2, alpha=4, dropout=0.0), torch.device("cpu"),
        version=4, constrain_subject_span=True,
    )
    srcs_low, srcs_bytes = _build_span_sources("Do quorils bloom?", "Old note here.", ["ash quorils"])

    def logits_with(top_char: str, runner_up: str) -> torch.Tensor:
        v = torch.full((len(vocab.itos),), -10.0)
        v[vocab.stoi[top_char]] = 10.0
        v[vocab.stoi[runner_up]] = 5.0
        return v

    # In column 1 (`Q | `): hallucinated 'z' is blocked and 'q' (in 'Do quorils bloom?') wins
    prefix = vocab.encode("Q | ")
    picked = ext._pick_next_token(logits_with("z", "q"), prefix, srcs_low, srcs_bytes)
    assert vocab.decode([picked]) == "q"

    # Multi-word roster candidate ('ash quorils') is accepted; trailing space before '|' is legal
    prefix_ash = vocab.encode("Q | ash ")
    picked_pipe = ext._pick_next_token(logits_with("?", "|"), prefix_ash, srcs_low, srcs_bytes)
    assert vocab.decode([picked_pipe]) == "|"

    # 'C | -' is legal even though '-' is not in the sentence
    prefix_c = vocab.encode("C | ")
    picked_dash = ext._pick_next_token(logits_with("-", "q"), prefix_c, srcs_low, srcs_bytes)
    assert vocab.decode([picked_dash]) == "-"

    # Simulate byte-token vocab (multi-byte Japanese UTF-8 split into single bytes)
    class _ByteVocab:
        special_to_id = {"<pad>": 0, TURN_A: 1, TURN_B: 2, DOC_SEP: 3}
        n_special = 4
        token_bytes = [b"", b"", b"", b""] + [bytes([b]) for b in range(256)]

        def encode(self, s: str) -> list[int]:
            return [4 + b for b in s.encode("utf-8")]

        def decode(self, ids: list[int]) -> str:
            return bytes(i - 4 for i in ids if i >= 4).decode("utf-8", errors="replace")

    ext_b = ReadingExtractor(
        lm, _ByteVocab(), LoRAAdapter(lm, layers=[0], r=2, alpha=4, dropout=0.0), torch.device("cpu"),
        version=4, constrain_subject_span=True,
    )
    ja_srcs, ja_bytes = _build_span_sources("クォリルは夜に咲きますか？", "", None)
    b_prefix = [4 + b for b in b"Q | "]
    # First byte of 'ク' (0xE3) is legal even before full 3-byte UTF-8 sequence finishes
    first_ku_byte = "ク".encode("utf-8")[0]
    blogits = torch.full((260,), -10.0)
    blogits[4 + ord("z")] = 10.0
    blogits[4 + first_ku_byte] = 5.0
    assert ext_b._pick_next_token(blogits, b_prefix, ja_srcs, ja_bytes) == 4 + first_ku_byte

    # Top-32 fallback: if no candidate in top-32 is legal, returns argmax cleanly
    bad_logits = torch.full((260,), -10.0)
    for idx in range(4 + ord("0"), 4 + ord("0") + 32):
        bad_logits[idx] = 2.0
    bad_logits[4 + ord("9")] = 9.0
    assert ext_b._pick_next_token(bad_logits, b_prefix, ja_srcs, ja_bytes) == 4 + ord("9")

    # Cache keys stay isolated between constrain=False/True and distinct rosters
    calls: list[tuple[str, str]] = []

    def _stub(s: str, p: str = "", *, roster=None) -> list[int]:
        calls.append((s, str(roster)))
        return vocab.encode("A | quorils | : | bloom | + | - | - | -")

    ext._decode_raw = _stub  # type: ignore[method-assign]
    ext.extract("Do quorils bloom?", "")
    ext.extract("Do quorils bloom?", "", roster=["ash quorils"])
    ext.constrain_subject_span = False
    ext.extract("Do quorils bloom?", "")
    assert len(calls) == 3


def test_reading_fact_to_prop_c2_canonical_case_and_c4_condition_subject() -> None:
    from models.protomind_core import ACT_ASK_YN, ACT_ASSERT
    from models.unified_agent import UnifiedProtoMindChat

    class _Reg:
        def __init__(self, mapping):
            self.mapping = mapping

        def concept_name(self, eid):
            return self.mapping.get(eid, "")

    class _Core:
        def __init__(self, mapping):
            self.registry = _Reg(mapping)

    class _Ext:
        def __init__(self):
            self.names = {}
            self.rev = {}

        def _is_valid_concept_surface(self, s):
            return bool(s.strip())

        def _get_or_create_concept(self, s):
            if s not in self.names:
                eid = len(self.names) + 1
                self.names[s] = eid
                self.rev[eid] = s
            return self.names[s]

        def canonical_element_surface(self, s):
            return s.lower(), s, 1

        def _register_element_with_tokens(self, stem, surf, pol=1, raw_pred=""):
            return 200

    # 1. C2 with core.registry
    agent = UnifiedProtoMindChat.__new__(UnifiedProtoMindChat)
    agent.extractor = _Ext()
    eid_ja = agent.extractor._get_or_create_concept("個体a")
    eid_en = agent.extractor._get_or_create_concept("specimen b")
    agent.core = _Core({eid_ja: "個体a", eid_en: "specimen b"})

    p_ja = agent._reading_fact_to_prop(
        {"act": "A", "subject": "個体A", "relation": "property", "object": "熱を保つ", "polarity": 1},
        "個体Aは熱を保つ。",
        s_idx=0, doc_id="d", speaker_id=2, is_v4=True,
    )
    assert p_ja is not None and p_ja.speech_act == ACT_ASSERT and p_ja.affirmed_context is True
    assert p_ja.context_text == "個体a 熱を保つ"

    p_en_q = agent._reading_fact_to_prop(
        {"act": "Q", "subject": "Specimen B", "relation": "property", "object": "bloom", "polarity": 0},
        "Does Specimen B bloom?",
        s_idx=1, doc_id="d", speaker_id=2, is_v4=True,
    )
    assert p_en_q is not None and p_en_q.speech_act == ACT_ASK_YN and p_en_q.affirmed_context is False
    assert p_en_q.context_text == "specimen b bloom"

    # 2. C2 fallback without core (`__new__`)
    agent_bare = UnifiedProtoMindChat.__new__(UnifiedProtoMindChat)
    agent_bare.extractor = _Ext()
    p_bare = agent_bare._reading_fact_to_prop(
        {"act": "A", "subject": "Specimen B", "relation": "property", "object": "bloom", "polarity": 1},
        "Specimen B blooms.",
        s_idx=0, doc_id="d", speaker_id=2, is_v4=True,
    )
    assert p_bare is not None and p_bare.context_text == "specimen b bloom"

    # 3. C4: condition_subject and condition_text stay cleanly separated (context_text keeps full clause)
    p_c_ja = agent._reading_fact_to_prop(
        {"act": "C", "subject": "霜", "relation": "none", "object": "降りた", "polarity": 1},
        "霜が降りた。",
        s_idx=0, doc_id="d", speaker_id=2, is_v4=True,
    )
    assert p_c_ja is not None and p_c_ja.is_condition_obs is True
    assert p_c_ja.condition_subject == "霜"
    assert p_c_ja.condition_text == "降りた"
    assert p_c_ja.context_text == "霜 降りた"

    p_c_en = agent._reading_fact_to_prop(
        {"act": "C", "subject": "night frost", "relation": "none", "object": "Night frost lingers", "polarity": 1},
        "Night frost lingers.",
        s_idx=1, doc_id="d", speaker_id=2, is_v4=True,
    )
    assert p_c_en is not None
    assert p_c_en.condition_text == "Night frost lingers"
    assert p_c_en.context_text == "Night frost lingers"

    # Non-tautological condition_text stays intact
    p_nontaut = agent._reading_fact_to_prop(
        {
            "act": "A", "subject": "bexlor", "relation": "property",
            "object": "bloom", "polarity": 1,
            "condition_subject": "frost", "condition_text": "frost stays", "condition_exclusive": True,
        },
        "Bexlor blooms only when frost stays.",
        s_idx=0, doc_id="d", speaker_id=2, is_v4=True,
    )
    assert p_nontaut is not None
    assert p_nontaut.condition_text == "frost stays"
    assert p_nontaut.condition_subject == "frost"
    assert p_nontaut.condition_exclusive is True


def test_v5_stage1_linearize_parse_and_roster_prompt() -> None:
    from models.char_lm import DOC_SEP, TURN_A, TURN_B
    from models.reading_extractor import lcs_predicate_anchor, linearize_v5_stage1, parse_lines_v5_stage1

    # 1. Duplicate-frame disambiguation + R->A+* + ?u + ~ + !/? + C + Q + JA/EN
    sent_en = "Specimen A glows in amber caves only when night frost falls, not blue caves."
    facts_en = [
        {"act": "A", "subject": "Specimen A", "relation": "is_a", "object": "ash vellimoss", "polarity": 1, "explicit_uncertain": True},
        {"act": "A", "subject": "Specimen A", "relation": "property", "object": "glow in amber caves", "polarity": 1, "condition_exclusive": True, "condition_text": "night frost fall"},
        {"act": "A", "subject": "Specimen A", "relation": "property", "object": "grow in blue caves", "polarity": -1, "source_frame": "hearsay_or_draft"},
        {"act": "R", "subject": "Specimen A", "relation": "property", "object": "repel cold mist", "polarity": 1, "source_frame": "correction"},
        {"act": "C", "subject": "night frost", "relation": "none", "object": "fall", "polarity": 1},
        {"act": "Q", "subject": "Specimen A", "relation": "property", "object": "glows in amber caves", "polarity": 0, "condition_text": "frost"},
    ]
    lin_en = linearize_v5_stage1(facts_en, sent_en)
    lines_en = lin_en.split("\n")
    assert len(lines_en) == 6
    assert lines_en[0] == "A | Specimen A | = | ash vellimoss | + | ?u | -"
    assert lines_en[1] == "A | Specimen A | : | in amber caves | + | - | !"
    assert lines_en[2].endswith("| - | ~ | -")
    assert lines_en[3].startswith("A | Specimen A | : |") and lines_en[3].endswith("| + | * | -")
    assert lines_en[4] == "C | night frost | - | fall | + | - | -"
    assert lines_en[5].endswith("| 0 | - | ?")

    parsed_en = parse_lines_v5_stage1(lin_en)
    assert len(parsed_en) == 6
    assert parsed_en[0]["relation"] == "is_a" and parsed_en[0]["object"] == "ash vellimoss" and parsed_en[0]["explicit_uncertain"] is True
    assert parsed_en[0]["anchor"] == ""
    assert parsed_en[1]["condition_exclusive"] is True and parsed_en[1]["has_condition"] is True
    assert parsed_en[2]["source_frame"] == "hearsay_or_draft" and parsed_en[2]["polarity"] == -1
    assert parsed_en[3]["act"] == "A" and parsed_en[3]["source_frame"] == "correction"
    assert parsed_en[4]["act"] == "C" and parsed_en[4]["is_condition_obs"] is True
    assert parsed_en[5]["act"] == "Q" and parsed_en[5]["has_condition"] is True and parsed_en[5]["condition_exclusive"] is False

    # JA round-trip
    sent_ja = "ユキノヴァレンはノヴァレンの一種で、夜間に光を放つ。"
    facts_ja = [
        {"act": "A", "subject": "ユキノヴァレン", "relation": "is_a", "object": "ノヴァレン", "polarity": 1},
        {"act": "A", "subject": "ユキノヴァレン", "relation": "property", "object": "夜間に光を放つ", "polarity": 1},
    ]
    lin_ja = linearize_v5_stage1(facts_ja, sent_ja)
    parsed_ja = parse_lines_v5_stage1(lin_ja)
    assert len(parsed_ja) == 2
    assert parsed_ja[0]["subject"] == "ユキノヴァレン" and parsed_ja[0]["object"] == "ノヴァレン"
    assert lcs_predicate_anchor("夜間に光を放つ", sent_ja) == "夜間に光を放つ"

    # ReadingInput roster prompt format & max_roster=48 clamp (byte vocab)
    class _ByteVocab:
        special_to_id = {"<pad>": 0, TURN_A: 1, TURN_B: 2, DOC_SEP: 3}

        def encode(self, s: str) -> list[int]:
            return [4 + b for b in s.encode("utf-8")]

        def decode(self, ids: list[int]) -> str:
            return bytes(i - 4 for i in ids if i >= 4).decode("utf-8", errors="replace")

    bv = _ByteVocab()
    ri = ReadingInput(bv, max_prev=80, max_sent=128, max_out=240, max_roster=48)
    ids_full = ri.prompt("Cur.", "Prev.", roster=["a", "A", "b", "c"])
    dec_full = bv.decode([i for i in ids_full if i >= 4])
    assert dec_full == "@ a ; b ; c\nPrev.\nCur."
    ids_empty = ri.prompt("Cur.", "", roster=[])
    assert bv.decode([i for i in ids_empty if i >= 4]) == "@ -\nCur."
    long_roster = ["entity_" + "x" * 60]
    ids_long = ri.prompt("S", "", roster=long_roster)
    # 1 (turn_a) + <=48 (roster) + 1 (\n) + 1 (S) + 1 (turn_b) <= 52
    assert len(ids_long) <= 52


def test_v4_use_roster_save_load_and_unified_agent_ltm_wiring(tmp_path) -> None:
    from models.atomic_matcher import LoRAAdapter
    from models.char_lm import DOC_SEP, TURN_A, TURN_B
    from models.protomind_core import ClaimRecord, LAYER_KNOWLEDGE, LAYER_PERSONALITY
    from models.reading_extractor import load_reading_extractor, save_reading_extractor
    from models.unified_agent import UnifiedProtoMindChat

    class _BVocab:
        special_to_id = {"<pad>": 0, TURN_A: 1, TURN_B: 2, DOC_SEP: 3}

        def encode(self, s: str) -> list[int]:
            return [4 + (b % 60) for b in s.encode("utf-8")]

        def decode(self, ids: list[int]) -> str:
            return bytes((i - 4) for i in ids if i >= 4).decode("utf-8", errors="replace")

    lm = _tiny_lm()
    ad = LoRAAdapter(lm, layers=[0], r=2, alpha=4, dropout=0.0)
    bv = _BVocab()

    # 1. v4 + use_roster=True shapes & save/load persistence
    ext_r = ReadingExtractor(lm, bv, ad, torch.device("cpu"), version=4, use_roster=True)
    assert ext_r.use_roster is True
    assert ext_r.inp.max_roster == 44 and ext_r.inp.max_out == 280
    ck_r = tmp_path / "v4_roster.pt"
    save_reading_extractor(ck_r, ad, extra={"version": 4, "use_roster": True})
    loaded_r = load_reading_extractor(ck_r, lm, bv, torch.device("cpu"))
    assert loaded_r.use_roster is True and loaded_r.inp.max_roster == 44

    # Default v4 checkpoint remains use_roster=False
    ck_plain = tmp_path / "v4_plain.pt"
    save_reading_extractor(ck_plain, ad, extra={"version": 4})
    loaded_plain = load_reading_extractor(ck_plain, lm, bv, torch.device("cpu"))
    assert loaded_plain.use_roster is False and loaded_plain.inp.max_roster == 0

    # 2. UnifiedProtoMindChat._reading_props passes LTM + paragraph entities ONLY when use_roster=True
    class _Reg:
        def __init__(self, m):
            self.m = m

        def concept_name(self, eid):
            return self.m.get(eid, "")

    class _Ltm:
        def __init__(self):
            self.claims = {
                (1, 10): [ClaimRecord(1, 10, 1, speaker_id=2, turn_id=0, doc_id="d0", memory_layer=LAYER_KNOWLEDGE)],
                (9, 10): [ClaimRecord(9, 10, 1, speaker_id=0, turn_id=0, doc_id="p", memory_layer=LAYER_PERSONALITY)],
            }
            self.is_a = {1: {2}}

    class _Core:
        def __init__(self, m):
            self.ltm = _Ltm()
            self.registry = _Reg(m)

    class _Ext:
        def __init__(self):
            self.names = {"bexlor": 1, "plant": 2, "ash bexlor": 3, "me": 9}
            self.rev = {v: k for k, v in self.names.items()}
            self.props_store = {}

        def _is_valid_concept_surface(self, s):
            return bool(s.strip())

        def _get_or_create_concept(self, s):
            if s not in self.names:
                eid = len(self.names) + 10
                self.names[s] = eid
                self.rev[eid] = s
            return self.names[s]

        def canonical_element_surface(self, s):
            return s.lower(), s, 1

        def _register_element_with_tokens(self, stem, surf, pol=1, raw_pred=""):
            return self.props_store.setdefault(stem, 200 + len(self.props_store))

    seen_rosters = []

    class _SpyExt:
        def __init__(self, use_roster_flag):
            self.version = 4
            self.use_roster = use_roster_flag

        def extract(self, sent, prev="", *, roster=None):
            seen_rosters.append((sent, roster))
            if "Ash bexlor" in sent:
                return [{"act": "A", "subject": "Ash bexlor", "relation": "property", "object": "glows", "polarity": 1}]
            return [{"act": "A", "subject": "Ash bexlor", "relation": "property", "object": "blooms", "polarity": 1}]

    agent = UnifiedProtoMindChat.__new__(UnifiedProtoMindChat)
    agent.extractor = _Ext()
    agent.core = _Core(agent.extractor.rev)
    agent.reading_extractor = _SpyExt(True)
    agent._reading_props("Ash bexlor grows here. It blooms.", doc_id="d1", speaker_id=2)
    # Sent 0 sees LTM + is_a parent (bexlor, plant), with sent-mentioned 'bexlor' first
    assert seen_rosters[0][1] == ["bexlor", "plant"]
    # Sent 1 also sees entity introduced in Sent 0 (`ash bexlor`), prioritized by extra_props + prev mention
    assert seen_rosters[1][1] == ["ash bexlor", "bexlor", "plant"]

    seen_rosters.clear()
    agent.reading_extractor = _SpyExt(False)
    agent._reading_props("Ash bexlor grows here.", doc_id="d1", speaker_id=2)
    assert seen_rosters[0][1] is None

    # 3. _extract_turn_props_with_mode passes roster ONLY when use_roster=True, ordered by mention/recency
    agent.history_turns = [(0, "Earlier note about plant."), (0, "Ash bexlor is here. Does it bloom?")]
    agent._v4_total_sents = 0
    agent._v4_fallback_sents = 0
    agent.core.ltm.claims[(4, 10)] = [ClaimRecord(4, 10, 1, speaker_id=2, turn_id=9, doc_id="d9", memory_layer=LAYER_KNOWLEDGE)]
    agent.core.ltm.claims[(5, 10)] = [ClaimRecord(5, 10, 1, speaker_id=2, turn_id=0, doc_id="d0", memory_layer=LAYER_KNOWLEDGE)]
    agent.extractor._get_or_create_concept("recent topic")
    agent.extractor.rev[4] = "recent topic"
    agent.extractor.rev[5] = "old fossil"

    seen_rosters.clear()
    agent.reading_extractor = _SpyExt(True)
    agent._extract_turn_props_with_mode("Ash bexlor is here. Does it bloom?", speaker_id=0, turn_id=10, doc_id="chat")
    assert seen_rosters[0][1] == ["bexlor", "plant", "recent topic", "old fossil"]
    assert seen_rosters[1][1] == ["ash bexlor", "bexlor", "recent topic", "old fossil", "plant"]

    seen_rosters.clear()
    agent.reading_extractor = _SpyExt(False)
    agent._extract_turn_props_with_mode("Ash bexlor is here.", speaker_id=0, turn_id=11, doc_id="chat")
    assert seen_rosters[0][1] is None

    # 4. ReadingInput.prompt whole-item boundary truncation (never chops an entity mid-name)
    class _RawByteVocab:
        special_to_id = {"<pad>": 0, TURN_A: 1, TURN_B: 2, DOC_SEP: 3}

        def encode(self, s: str) -> list[int]:
            return [4 + b for b in s.encode("utf-8")]

        def decode(self, ids: list[int]) -> str:
            return bytes(i - 4 for i in ids if i >= 4).decode("utf-8", errors="replace")

    rbv = _RawByteVocab()
    ri_cut = ReadingInput(rbv, max_prev=32, max_sent=64, max_out=120, max_roster=16)
    ids_cut = ri_cut.prompt("Q?", "", roster=["alpha", "beta", "gamma_long"])
    dec_cut = rbv.decode([i for i in ids_cut if i >= 4])
    assert dec_cut == "@ alpha ; beta\nQ?"


def test_rows_to_examples_drop_sents_set_preserves_prev_and_dev() -> None:
    from scripts.train_reading_extractor import _rows_to_examples, is_dev

    train_pid = next(f"p_tr_{i}" for i in range(100) if not is_dev(f"p_tr_{i}"))
    dev_pid = next(f"p_dv_{i}" for i in range(100) if is_dev(f"p_dv_{i}"))
    rows = [
        {
            "passage_id": train_pid,
            "lang": "en",
            "sentences": [
                {"text": "First train sentence.", "facts": []},
                {"text": "Second train sentence.", "facts": [{"act": "A", "subject": "oak", "relation": "property", "object": "grow tall", "polarity": 1}]},
            ],
        },
        {
            "passage_id": dev_pid,
            "lang": "en",
            "sentences": [
                {"text": "Dev sentence zero.", "facts": []},
                {"text": "Dev sentence one.", "facts": []},
            ],
        },
    ]
    tr, dv = _rows_to_examples(
        rows,
        skip_dropped_sents=True,
        drop_sents_set={(train_pid, 0), (dev_pid, 0)},
    )
    assert len(tr) == 1
    assert tr[0]["idx"] == 1 and tr[0]["prev"] == "First train sentence."
    assert len(dv) == 2 and dv[0]["idx"] == 0


def test_check_template_overlap_rejects_empty_and_sw_names(tmp_path) -> None:
    from scripts.check_template_overlap import audit_file

    # Unmatched schema -> n_items == 0 -> must fail
    empty_schema = tmp_path / "clauses_only.jsonl"
    empty_schema.write_text('{"clauses": [{"text": "hello"}]}\n', encoding="utf-8")
    rep_empty = audit_file(empty_schema)
    assert rep_empty["n_items"] == 0
    assert rep_empty["empty_input"] is True
    assert rep_empty["passed"] is False

    # small_world coined entity name -> sw_leak_hits > 0 -> fails by default, allowed only with flag
    sw_hit = tmp_path / "sw_hit.jsonl"
    sw_hit.write_text('{"passage_id": "t1", "lang": "en", "sentences": [{"text": "Glimmerfern grows softly in shade.", "facts": []}]}\n', encoding="utf-8")
    rep_hit = audit_file(sw_hit)
    assert rep_hit["sw_leak_hits"] == 1
    assert rep_hit["passed"] is False
    rep_allowed = audit_file(sw_hit, allow_sw_name_overlap=True)
    assert rep_allowed["sw_leak_hits"] == 1
    assert rep_allowed["core_passed"] is True


def test_self_contradiction_beam_fallback(tmp_path) -> None:
    import torch.nn as nn
    from models.atomic_matcher import LoRAAdapter
    from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab
    from models.reading_extractor import _has_self_contradiction, load_reading_extractor, save_reading_extractor

    # 1. Unit tests for _has_self_contradiction
    f_pos = {"act": "A", "subject": "Oak", "relation": "is_a", "object": "Tree", "polarity": 1, "source_frame": "direct"}
    f_neg = {"act": "A", "subject": "oak ", "relation": "is_a", "object": "tree", "polarity": -1, "source_frame": "direct"}
    f_diff_obj = {"act": "A", "subject": "oak", "relation": "is_a", "object": "shrub", "polarity": -1, "source_frame": "direct"}
    f_q = {"act": "Q", "subject": "oak", "relation": "is_a", "object": "tree", "polarity": 0, "source_frame": "direct"}
    assert _has_self_contradiction([f_pos, f_neg]) is True
    assert _has_self_contradiction([f_pos, f_diff_obj]) is False
    assert _has_self_contradiction([f_pos, f_q]) is False

    # 2. Beam fallback picks clean runner-up when greedy emits +1/-1 contradiction
    bad_str = "A | Oak | = | Tree | + | - | - | -\nA | Oak | = | Tree | - | - | - | -"
    good_str = "A | Oak | = | Tree | + | - | - | -"
    bad2_str = "A | Oak | = | Shrub | + | - | - | -\nA | Oak | = | Shrub | - | - | - | -"
    chars = sorted(set(bad_str + good_str + bad2_str + "\n abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")) + [TURN_A, TURN_B, DOC_SEP]
    vocab = CharVocab(chars)
    end_id = vocab.encode(DOC_SEP)[0]
    turn_b_id = vocab.encode(TURN_B)[0]
    bad_ids = vocab.encode(bad_str) + [end_id]
    good_ids = vocab.encode(good_str) + [end_id]

    class _MockLM(nn.Module):
        def __init__(self, targets: list[tuple[list[int], float]]) -> None:
            super().__init__()
            self.targets = targets
            self.ctx = 256
            self.arch = "toy"
            self.vocab_size = len(vocab.itos)
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T = x.shape
            logits = torch.full((B, T, self.vocab_size), -30.0)
            prompt_len = (x[0] == turn_b_id).nonzero(as_tuple=True)[0][-1].item() + 1
            generated = x[0, prompt_len:].tolist()
            # Emit target token probs at position -1 matching prefix `generated`
            best_scores: dict[int, float] = {}
            for seq, score in self.targets:
                if len(generated) < len(seq) and seq[: len(generated)] == generated:
                    nxt = seq[len(generated)]
                    if nxt not in best_scores or score > best_scores[nxt]:
                        best_scores[nxt] = score
            if not best_scores:
                best_scores[end_id] = 0.0
            for tok, sc in best_scores.items():
                logits[0, -1, tok] = sc
            return logits

    class _NoopAdp:
        from contextlib import contextmanager
        @contextmanager
        def active(self, lm):
            yield
        def to(self, dev):
            return self
        def eval(self):
            return self

    # Branch happens at index len(good_str): bad keeps going (`\n` -> sc=5.0), good ends (`DOC_SEP` -> sc=4.5)
    # Wait: step-by-step greedy picks `\n` (5.0 > 4.5), emitting bad_str; beam explores `DOC_SEP` (good_str) -> clean!
    lm = _MockLM([(bad_ids, 5.0), (good_ids, 4.5)])
    ext = ReadingExtractor(lm, vocab, _NoopAdp(), torch.device("cpu"), version=4, resolve_contradiction_beam=True)  # type: ignore[arg-type]
    facts = ext.extract("Oak is an ordinary tree.")
    assert len(facts) == 1 and facts[0]["polarity"] == 1
    assert ext.beam_contradiction_triggers == 1 and ext.beam_contradiction_resolved == 1

    # 3. If ALL beams contradict or are empty, keep original greedy facts (never return [])
    bad2_ids = vocab.encode(bad2_str) + [end_id]
    ext_bad = ReadingExtractor(lm, vocab, _NoopAdp(), torch.device("cpu"), version=4, resolve_contradiction_beam=True)  # type: ignore[arg-type]
    ext_bad._decode_beam_candidates = lambda *a, **kw: [bad_ids[:-1], bad2_ids[:-1], []]  # type: ignore[method-assign]
    facts_bad = ext_bad.extract("Oak test.")
    assert len(facts_bad) == 2 and {f["polarity"] for f in facts_bad} == {-1, 1}
    assert ext_bad.beam_contradiction_triggers == 1 and ext_bad.beam_contradiction_resolved == 0

    # 4. Clean greedy output NEVER triggers beam search
    lm_clean = _MockLM([(good_ids, 5.0)])
    ext_clean = ReadingExtractor(lm_clean, vocab, _NoopAdp(), torch.device("cpu"), version=4, resolve_contradiction_beam=True)  # type: ignore[arg-type]
    beam_called = []
    ext_clean._decode_beam_candidates = lambda *a, **kw: beam_called.append(1) or []  # type: ignore[method-assign]
    facts_clean = ext_clean.extract("Oak is a tree.")
    assert len(facts_clean) == 1 and beam_called == [] and ext_clean.beam_contradiction_triggers == 0

    # 5. Save/load passes resolve_contradiction_beam flag cleanly
    base_lm = _tiny_lm()
    ad = LoRAAdapter(base_lm, layers=[0], r=2, alpha=4, dropout=0.0)
    ck = tmp_path / "ext_beam.pt"
    save_reading_extractor(ck, ad, extra={"version": 4})
    loaded_def = load_reading_extractor(ck, base_lm, vocab, torch.device("cpu"))
    loaded_on = load_reading_extractor(ck, base_lm, vocab, torch.device("cpu"), resolve_contradiction_beam=True)
    assert loaded_def.resolve_contradiction_beam is False and loaded_on.resolve_contradiction_beam is True


def test_rotating_old_deck_has_zero_cross_epoch_overlap() -> None:
    import pytest
    from scripts.train_reading_extractor import RotatingOldDeck, _dedup_old_examples, validate_fresh_old_args

    with pytest.raises(SystemExit):
        validate_fresh_old_args(True, 2)
    validate_fresh_old_args(True, 1)
    validate_fresh_old_args(False, 2)

    raw = [
        {"pid": "p1", "idx": 0, "text": "A"},
        {"pid": "p1", "idx": 1, "text": "B"},
        {"pid": "p1", "idx": 0, "text": "A"},  # duplicate from upweight
        {"pid": "p2", "idx": 0, "text": "C"},
    ]
    deduped = _dedup_old_examples(raw)
    assert [(x["pid"], x["idx"]) for x in deduped] == [("p1", 0), ("p1", 1), ("p2", 0)]

    deck = RotatingOldDeck(10000, seed=20261205)
    e1 = set(deck.draw(1668))
    e2 = set(deck.draw(1668))
    e3 = set(deck.draw(1668))
    assert len(e1) == 1668 and len(e2) == 1668 and len(e3) == 1668
    assert not (e1 & e2) and not (e2 & e3) and not (e1 & e3)
    assert deck.refills == 1


def test_validate_v4k_item_guards() -> None:
    from models.char_lm import DOC_SEP, TURN_A, TURN_B
    from scripts.build_reading_v4k_dialogue_data import MODE_SCHEDULE, plan_calls, validate_v4k_item

    class _BVocab:
        special_to_id = {"<pad>": 0, TURN_A: 1, TURN_B: 2, DOC_SEP: 3}

        def encode(self, s: str) -> list[int]:
            return [4 + b for b in s.encode("utf-8")]

    bv = _BVocab()

    def _mk(sentences):
        return {"sentences": sentences}

    good_f = {
        "act": "A", "subject": "oak", "relation": "is_a", "object": "tree",
        "polarity": 1, "source_frame": "direct", "explicit_uncertain": False,
        "condition_subject": "", "condition_text": "", "condition_exclusive": False,
    }
    good_q = dict(good_f, act="Q", relation="property", object="lose leaves", polarity=0)
    good_c = dict(good_f, act="C", relation="none", object="rain fall", polarity=-1)
    good_item = _mk([
        {"text": "Oak is a tree.", "facts": [good_f]},
        {"text": "Does oak lose leaves?", "facts": [good_q]},
        {"text": "No rain fell.", "facts": [good_c]},
    ])
    clean, reason, coined = validate_v4k_item(
        good_item, bv, name_kind="invented", sw_names={"glimmerfern"}, existing_invented={"bexlor"}, seen_invented=set(),
    )
    assert clean is not None and reason == "ok" and coined == ["oak"]

    # Reject act=="R", pipe char, >128 input tokens, >287 output tokens, self-contradiction, small_world hit, reused coined name
    bad_r = _mk([{"text": "A.", "facts": [dict(good_f, act="R", source_frame="correction")]}, {"text": "B.", "facts": []}, {"text": "C.", "facts": []}])
    assert validate_v4k_item(bad_r, bv)[1] == "invalid_fact_schema"

    bad_pipe = _mk([{"text": "A.", "facts": [dict(good_f, object="a | b")]}, {"text": "B.", "facts": []}, {"text": "C.", "facts": []}])
    assert validate_v4k_item(bad_pipe, bv)[1] == "invalid_fact_schema"

    bad_sent_len = _mk([{"text": "a " * 70 + ".", "facts": []}, {"text": "B.", "facts": []}, {"text": "C.", "facts": []}])
    assert validate_v4k_item(bad_sent_len, bv)[1] == "sent_over_128_toks"

    bad_out_len = _mk([{"text": "A.", "facts": [dict(good_f, relation="property", object="x" * 300)]}, {"text": "B.", "facts": []}, {"text": "C.", "facts": []}])
    assert validate_v4k_item(bad_out_len, bv)[1] == "out_over_287_toks"

    bad_contra = _mk([{"text": "A.", "facts": [good_f, dict(good_f, polarity=-1)]}, {"text": "B.", "facts": []}, {"text": "C.", "facts": []}])
    assert validate_v4k_item(bad_contra, bv)[1] == "self_contradiction"

    bad_sw = _mk([{"text": "Glimmerfern glows.", "facts": [dict(good_f, subject="Glimmerfern", relation="property", object="glow")]}, {"text": "B.", "facts": []}, {"text": "C.", "facts": []}])
    assert validate_v4k_item(bad_sw, bv, sw_names={"glimmerfern"})[1] == "small_world_name_hit"

    bad_coined = validate_v4k_item(good_item, bv, name_kind="invented", seen_invented={"oak"})
    assert bad_coined[1] == "duplicate_v4k_invented_name"

    # Pilot 24-call plan covers all 7 modes with 12 JA / 12 EN
    p24 = plan_calls(24, 2, 20261209)
    assert len({p["mode"] for p in p24}) == 7
    assert sum(1 for p in p24 if p["lang"] == "ja") == 12
    assert sum(1 for p in p24 if p["name_kind"] == "invented") == 12
    assert len(MODE_SCHEDULE) == 20


def test_v4k_two_stage_validators_and_text_prompts() -> None:
    from models.char_lm import DOC_SEP, TURN_A, TURN_B
    from scripts.build_reading_v4k_dialogue_data import (
        MODES,
        _validate_single_fact_v4k,
        build_text_prompt,
        validate_v4k_item,
    )

    class _BVocab:
        special_to_id = {"<pad>": 0, TURN_A: 1, TURN_B: 2, DOC_SEP: 3}

        def encode(self, s: str) -> list[int]:
            return [4 + b for b in s.encode("utf-8")]

    bv = _BVocab()

    base_f = {
        "act": "A", "subject": "oak", "relation": "is_a", "object": "oak",
        "polarity": 1, "source_frame": "direct", "explicit_uncertain": False,
        "condition_subject": "", "condition_text": "", "condition_exclusive": False,
    }
    # 1. Reject self-is_a (EN and JA) and condition_text == object
    assert _validate_single_fact_v4k(base_f) is None
    assert _validate_single_fact_v4k(dict(base_f, subject="建物", object="建物")) is None
    assert _validate_single_fact_v4k(
        dict(base_f, relation="property", object="stay dry", condition_subject="lid", condition_text="stay dry")
    ) is None

    # 2. Reject ungrounded_subject when entity absent from both text and prev
    ungrounded = {
        "sentences": [
            {"text": "Does this pot hold heat well?", "facts": [dict(base_f, act="Q", subject="Zorban pot", relation="property", object="hold heat well", polarity=0)]},
            {"text": "Yes, it cools down slowly.", "facts": []},
            {"text": "Got it, thanks.", "facts": []},
        ]
    }
    assert validate_v4k_item(ungrounded, bv)[1] == "ungrounded_subject"

    # 3. Accept valid prev anaphora resolution and EN plural inflection
    grounded = {
        "sentences": [
            {"text": "The trolleybuses roll quietly past the station.", "facts": [dict(base_f, subject="trolleybus", relation="property", object="roll quietly", polarity=1)]},
            {"text": "Do they carry sixty passengers?", "facts": [dict(base_f, act="Q", subject="trolleybuses", relation="property", object="carry sixty passengers", polarity=0)]},
            {"text": "Got it, thanks.", "facts": []},
        ]
    }
    clean_g, reason_g, _ = validate_v4k_item(grounded, bv)
    assert clean_g is not None and reason_g == "ok"

    # 4. Stage-1 text prompts exist and mention JSON sentences for all 7 modes x 2 langs (zero English filler quotes in JA)
    for m in MODES:
        for lg in ("ja", "en"):
            pr = build_text_prompt(lg, "animals", "invented", m, 2)
            assert isinstance(pr, str) and len(pr) > 200 and '"sentences"' in pr
            if lg == "ja":
                for banned in ("Good to know", "Understood, thanks", "Are you sure", "Really?"):
                    assert banned not in pr

    # 5. Reject condition_subject == condition_text
    assert _validate_single_fact_v4k(
        dict(base_f, relation="property", object="glow", condition_subject="空気", condition_text="空気")
    ) is None

    # 6. _prefilter_stage1_item rejects wrong_language
    from scripts.build_reading_v4k_dialogue_data import _prefilter_stage1_item, load_reference_names

    assert _prefilter_stage1_item({"sentences": ["Hello there.", "Nice weather.", "See you."]}, bv, None, lang="ja")[1] == "wrong_language"
    assert _prefilter_stage1_item({"sentences": ["こんにちは。", "いい天気ですね。", "また後で。"]}, bv, None, lang="en")[1] == "wrong_language"

    # 7. load_reference_names excludes common real categories from existing_invented
    _, existing_inv, _ = load_reference_names()
    for real_cat in ("bird", "plant", "stone", "mineral"):
        assert real_cat not in existing_inv


def test_v4k_reason_normalization_and_overlap_common_spans(tmp_path) -> None:
    import json
    from scripts.build_reading_v4k_dialogue_data import _validate_single_fact_v4k_reason
    from scripts.check_template_overlap import _is_common_span, _load_passage_blobs, lcs_match

    # 1. Normalize unambiguous JSON types cleanly
    f_str_pol, r1 = _validate_single_fact_v4k_reason({
        "act": "A", "subject": "cedar", "relation": "property", "object": "resist rot",
        "polarity": "1", "source_frame": None, "explicit_uncertain": "false",
        "condition_subject": None, "condition_text": None, "condition_exclusive": "false",
    })
    assert r1 == "ok" and f_str_pol is not None
    assert f_str_pol["polarity"] == 1 and f_str_pol["explicit_uncertain"] is False and f_str_pol["source_frame"] == "direct"

    f_neg_flt, r2 = _validate_single_fact_v4k_reason({
        "act": "C", "subject": "soil", "relation": "none", "object": "be wet",
        "polarity": -1.0, "source_frame": "direct", "explicit_uncertain": False,
        "condition_subject": None, "condition_text": None, "condition_exclusive": False,
    })
    assert r2 == "ok" and f_neg_flt is not None and f_neg_flt["polarity"] == -1

    f_w_null, r3 = _validate_single_fact_v4k_reason({
        "act": "W", "subject": "oak", "relation": "none", "object": None,
        "polarity": "0", "source_frame": "direct", "explicit_uncertain": False,
    })
    assert r3 == "ok" and f_w_null is not None and f_w_null["object"] == ""

    # 2. Exact subreasons & unresolved pronouns
    assert _validate_single_fact_v4k_reason({"act": "A", "subject": "it", "relation": "property", "object": "glow", "polarity": 1})[1] == "unresolved_pronoun"
    assert _validate_single_fact_v4k_reason({"act": "A", "subject": "それ", "relation": "property", "object": "光る", "polarity": 1})[1] == "unresolved_pronoun"
    assert _validate_single_fact_v4k_reason({"act": "A", "subject": "mug", "relation": "is_a", "object": "mug", "polarity": 1})[1] == "self_isa"
    assert _validate_single_fact_v4k_reason({
        "act": "A", "subject": "mug", "relation": "property", "object": "crack", "polarity": 1,
        "condition_subject": "cold air", "condition_text": "cold air",
    })[1] == "cs_eq_ct"
    assert _validate_single_fact_v4k_reason({
        "act": "C", "subject": "mug", "relation": "none", "object": "be warm", "polarity": 1,
        "source_frame": "hearsay_or_draft",
    })[1] == "c_non_direct"

    # 3. Language-independent common-phrase detection via passage_blobs (>= 3 passages)
    corpus = tmp_path / "train.jsonl"
    rows = [
        {"passage_id": "p1", "sentences": [{"text": "Some rare phrase after heavy rain appears."}]},
        {"passage_id": "p2", "sentences": [{"text": "Another note after heavy rain falls."}]},
        {"passage_id": "p3", "sentences": [{"text": "The garden after heavy rain looks green."}]},
    ]
    corpus.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    blobs = _load_passage_blobs([corpus])
    assert len(blobs) == 3
    ratio, span = lcs_match("do ferns wilt after heavy rain", "does @ bloom after heavy rain", "en")
    assert ratio > 0.35 and span.strip() == "after heavy rain"
    assert _is_common_span(span, "en", blobs, 3) is True
    assert _is_common_span(" wilt after heavy rain", "en", blobs, 3) is False
    assert _is_common_span("unique whimsical phrase here", "en", blobs, 3) is False


def test_v4m_blueprint_schedule_build_and_fidelity() -> None:
    import random
    from models.reading_extractor import _norm_fact_v4, linearize_v4, parse_lines
    from scripts.build_reading_v4k_dialogue_data import _validate_single_fact_v4k_reason
    from scripts.build_reading_v4m_blueprint import (
        _validate_card,
        build_turn_blueprint,
        char_lcs_cov,
        compute_v4_u6_overlap_p5,
        plan_calls_v4m,
        validate_v4m_realization,
    )

    planned = plan_calls_v4m(16, 2, 20261213)
    assert len(planned) == 16
    mode_langs = {(s["mode"], s["lang"]) for s in planned}
    expected_modes = {
        "open_dialogue",
        "framed_questions",
        "conditional_dialogues",
        "concise_prose_exceptions",
        "contrastive_taxonomy",
        "grounded_corrections",
        "hearsay_pushback",
    }
    assert mode_langs == {(m, l) for m in expected_modes for l in ("ja", "en")}
    tax_cnt = sum(1 for s in planned if s["world_archetype"] == "taxonomy")
    assert tax_cnt / len(planned) <= 0.25
    assert sum(1 for s in planned if s["name_kind"] == "real") == 8
    assert sum(1 for s in planned if s["name_kind"] == "invented") == 8

    ja_card = {
        "topic": "携帯湯沸かし器の手入れ",
        "entities": ["湯沸かしポット", "断熱タンブラー", "折り畳みケトル"],
        "parent": "保温調理器",
        "foil_category": "手動計量器",
        "props": ["沸騰後に自動停止する", "ステンレス製である", "湿気を溜める", "底が焦げやすい"],
        "conds": [{"subject": "", "text": "水量が少ないとき"}, {"subject": "", "text": "寒冷地で使うとき"}],
        "obs": ["側面に水滴が付いている", "電源ランプが点灯している"],
    }
    en_card = {
        "topic": "field lantern upkeep",
        "entities": ["brass lantern", "wind-up torch", "storm lamp"],
        "parent": "camping light",
        "foil_category": "pocket barometer",
        "props": ["burn lamp oil", "resist light rain", "flicker in high wind", "store spare wicks"],
        "conds": [{"subject": "", "text": "in strong gusts"}, {"subject": "", "text": "when fuel runs low"}],
        "obs": ["sit on the porch table", "show soot on the glass"],
    }

    rng = random.Random(20261213)
    for mode in sorted(expected_modes):
        for lang, card in (("ja", ja_card), ("en", en_card)):
            arch = "taxonomy" if mode in ("concise_prose_exceptions", "contrastive_taxonomy") else "everyday"
            turns = build_turn_blueprint(card, mode, arch, lang, rng)
            assert 3 <= len(turns) <= 8
            assert any(len(t["facts"]) >= 2 for t in turns)
            all_facts = [f for t in turns for f in t["facts"]]
            for f in all_facts:
                normed, status = _validate_single_fact_v4k_reason(f)
                assert normed is not None and status == "ok"
                rt = parse_lines(linearize_v4([f]))
                assert len(rt) == 1 and _norm_fact_v4(rt[0]) == _norm_fact_v4(f)
            if mode == "contrastive_taxonomy":
                assert any(f["explicit_uncertain"] for f in all_facts)
                assert any(f["relation"] == "is_a" and f["polarity"] == -1 for f in all_facts)

    p5 = compute_v4_u6_overlap_p5()
    assert 0.4 <= p5["ja"] <= 0.8 and 0.7 <= p5["en"] <= 0.98
    assert char_lcs_cov("burn lamp oil", "Does the brass lantern still burn lamp oil reliably?") >= p5["en"]
    assert char_lcs_cov("burn lamp oil", "It runs on kerosene fuel.") < p5["en"]

    sample_bp = [
        {"speaker": "user", "style": "a", "facts": [{"act": "A", "subject": "brass lantern", "relation": "property", "object": "burn lamp oil", "polarity": 1, "condition_text": ""}]},
        {"speaker": "assistant", "style": "filler", "facts": []},
    ]
    ok_en, st_en = validate_v4m_realization(
        sample_bp,
        ["A brass lantern will burn lamp oil cleanly.", "Hold on, let me check my notes."],
        "en",
        p5,
        card_nouns=["brass lantern", "camping light"],
    )
    assert ok_en and st_en == "ok"

    bad_para, reason_para = validate_v4m_realization(
        sample_bp,
        ["A brass lantern illuminates cabins using paraffin fuel.", "Hold on, let me check my notes."],
        "en",
        p5,
    )
    assert not bad_para and "low_predicate_overlap" in reason_para

    bad_multi, reason_multi = validate_v4m_realization(
        sample_bp,
        ["A brass lantern can burn lamp oil. It is bright.", "Let me check."],
        "en",
        p5,
    )
    assert not bad_multi and "multi_sentence_turn" in reason_multi

    bad_card, reason_card = _validate_card(en_card, "en", "invented", {"smallworld"}, {"brass lantern"}, set())
    assert bad_card is None and reason_card == "existing_invented_collision"


def test_constrain_v4_schema_enforces_columns_and_isolates_cache() -> None:
    from models.atomic_matcher import LoRAAdapter
    from models.char_lm import DOC_SEP, TURN_A, TURN_B

    class _SymVocab:
        def __init__(self) -> None:
            # Multi-char distractor tokens plus exact single-char symbols so top-32 can be filled cleanly
            toks = [TURN_A, TURN_B, DOC_SEP, " ", "|", "\n", "=", ":", "-", "+", "0", "~", "*", "?", "u", "!"]
            toks += [
                "A", "Q", "W", "C", "R", "S", "Specimen", "bexlor", "night", "frost", "x", "y",
                "Yes", "I", "am", "sure", "bloom",
            ]
            toks += [f"junk{i}" for i in range(40)]
            self.itos = toks
            self.stoi = {t: i for i, t in enumerate(toks)}
            self.special_to_id = {TURN_A: 0, TURN_B: 1, DOC_SEP: 2}
            self.n_special = 3

        def encode(self, s: str) -> list[int]:
            if s in self.stoi:
                return [self.stoi[s]]
            out = []
            for p in s.split():
                if p in self.stoi:
                    out.append(self.stoi[p])
                else:
                    for ch in p:
                        if ch in self.stoi:
                            out.append(self.stoi[ch])
                out.append(self.stoi[" "])
            if out and not s.endswith(" "):
                out.pop()
            return out

        def decode(self, ids: list[int]) -> str:
            return "".join(self.itos[i] for i in ids if 0 <= i < len(self.itos))

    lm = _tiny_lm()
    vocab = _SymVocab()
    ext = ReadingExtractor(
        lm, vocab, LoRAAdapter(lm, layers=[0], r=2, alpha=4, dropout=0.0), torch.device("cpu"),
        version=4, constrain_v4_schema=True,
    )

    def make_logits(prefs: dict[str, float], fill_junk: bool = True) -> torch.Tensor:
        v = torch.full((len(vocab.itos),), -50.0)
        if fill_junk:
            for i in range(40):
                v[vocab.stoi[f"junk{i}"]] = 5.0
        for tok, val in prefs.items():
            v[vocab.stoi[tok]] = val
        return v

    # 1. Even with 40 distractors + 'bexlor'/'Specimen' high, col 2 on 'A | Specimen A | ' MUST pick '=' or ':'
    pref_col2 = [vocab.stoi["A"], vocab.stoi[" "], vocab.stoi["|"], vocab.stoi[" "], vocab.stoi["Specimen"], vocab.stoi[" "], vocab.stoi["A"], vocab.stoi[" "], vocab.stoi["|"], vocab.stoi[" "]]
    picked_rel = ext._pick_next_token(
        make_logits({"bexlor": 30.0, "Specimen": 25.0, "=": -10.0, ":": -15.0}),
        pref_col2, (), (),
    )
    assert vocab.decode([picked_rel]) == "="

    # 2. Q | Specimen A |  -> col2 {'=', ':'}; col4 {'0'}; col5 {'-'}; col6 {'-'}; col7 {'-' -> '\n' or EOS}
    def prefix_ids(s: str) -> list[int]:
        out = []
        i = 0
        while i < len(s):
            matched = False
            for kw in ("Specimen", "night", "frost", "bloom", "Yes"):
                if s.startswith(kw, i):
                    out.append(vocab.stoi[kw])
                    i += len(kw)
                    matched = True
                    break
            if not matched:
                out.append(vocab.stoi[s[i]])
                i += 1
        return out

    q_col2 = ext._pick_next_token(make_logits({"-": 20.0, ":": -12.0, "=": -14.0}), prefix_ids("Q | Specimen A | "), (), ())
    assert vocab.decode([q_col2]) == ":"
    q_col4 = ext._pick_next_token(make_logits({"+": 20.0, "-": 19.0, "0": -20.0}), prefix_ids("Q | Specimen A | : | bloom | "), (), ())
    assert vocab.decode([q_col4]) == "0"
    q_col5 = ext._pick_next_token(make_logits({"?": 20.0, "*": 19.0, "-": -20.0}), prefix_ids("Q | Specimen A | : | bloom | 0 | "), (), ())
    assert vocab.decode([q_col5]) == "-"
    q_col6 = ext._pick_next_token(make_logits({"!": 20.0, "-": -20.0}), prefix_ids("Q | Specimen A | : | bloom | 0 | - | "), (), ())
    assert vocab.decode([q_col6]) == "-"
    q_col7_end = ext._pick_next_token(make_logits({"|": 20.0, DOC_SEP: -5.0, "\n": -10.0}), prefix_ids("Q | Specimen A | : | bloom | 0 | - | - | -"), (), ())
    assert q_col7_end == vocab.stoi[DOC_SEP]

    # 3. C | night frost |  -> col2 {'-'}; col4 {'+', '-'}; col5/6/7 {'-'}
    c_col2 = ext._pick_next_token(make_logits({":": 20.0, "=": 19.0, "-": -20.0}), prefix_ids("C | night frost | "), (), ())
    assert vocab.decode([c_col2]) == "-"
    c_col4 = ext._pick_next_token(make_logits({"0": 20.0, "+": -10.0, "-": -15.0}), prefix_ids("C | night frost | - | frost | "), (), ())
    assert vocab.decode([c_col4]) == "+"
    c_col5 = ext._pick_next_token(make_logits({"~": 20.0, "-": -20.0}), prefix_ids("C | night frost | - | frost | + | "), (), ())
    assert vocab.decode([c_col5]) == "-"

    # 4. 2-token '?u' transition in col 5
    f5_start = ext._pick_next_token(make_logits({"?": 10.0, "-": 1.0}, fill_junk=False), prefix_ids("A | x | : | y | + | "), (), ())
    assert vocab.decode([f5_start]) == "?"
    f5_u = ext._pick_next_token(make_logits({"|": 30.0, " ": 25.0, "u": -10.0}), prefix_ids("A | x | : | y | + | ?"), (), ())
    assert vocab.decode([f5_u]) == "u"
    f5_close = ext._pick_next_token(make_logits({"x": 30.0, "|": -5.0, " ": -10.0}), prefix_ids("A | x | : | y | + | ?u"), (), ())
    assert vocab.decode([f5_close]) == "|"

    # 5. Malformed col 0 ('Yes, I am sure of it | ') stays unconstrained
    malformed_tok = ext._pick_next_token(make_logits({"sure": 30.0, ":": -10.0}), prefix_ids("Yes | "), (), ())
    assert vocab.decode([malformed_tok]) == "sure"

    # 6. Cache isolation between constrain_v4_schema=True vs False
    calls: list[str] = []

    def _stub(s: str, p: str = "", *, roster=None) -> list[int]:
        calls.append(f"{ext.constrain_v4_schema}:{s}")
        return prefix_ids("A | x | : | y | + | - | - | -")

    ext._decode_raw = _stub  # type: ignore[method-assign]
    ext.extract("x y", "")
    ext.constrain_v4_schema = False
    ext.extract("x y", "")
    assert len(calls) == 2


def test_contrastive_upweight_and_dev_diagnostics() -> None:
    from scripts.train_reading_extractor import _is_contrastive_isa, evaluate

    ctr_ex = {
        "lang": "en", "text": "Specimen A is an ordinary Y, not X.", "prev": "",
        "facts": [
            {"act": "A", "subject": "Specimen A", "relation": "is_a", "object": "Y", "polarity": 1},
            {"act": "A", "subject": "Specimen A", "relation": "is_a", "object": "X", "polarity": -1},
        ],
    }
    same_obj_contra = {
        "lang": "en", "text": "Specimen A is Y, not Y.", "prev": "",
        "facts": [
            {"act": "A", "subject": "Specimen A", "relation": "is_a", "object": "Y", "polarity": 1},
            {"act": "A", "subject": "Specimen A", "relation": "is_a", "object": "Y", "polarity": -1},
        ],
    }
    plain_isa = {
        "lang": "ja", "text": "個体AはYの一種です。", "prev": "",
        "facts": [
            {"act": "A", "subject": "個体A", "relation": "is_a", "object": "Y", "polarity": 1},
        ],
    }
    assert _is_contrastive_isa(ctr_ex) is True
    assert _is_contrastive_isa(same_obj_contra) is False
    assert _is_contrastive_isa(plain_isa) is False

    class _FakeExt:
        version = 4
        use_roster = False

        def extract(self, text: str, prev: str = "", *, roster=None):
            if "ordinary Y" in text:
                return [
                    {"act": "A", "subject": "Specimen A", "relation": "is_a", "object": "Y", "polarity": 1},
                    {"act": "A", "subject": "Specimen A", "relation": "is_a", "object": "Y", "polarity": -1},
                ]
            return [
                {"act": "A", "subject": "個体A", "relation": "is_a", "object": "Y", "polarity": 1},
                {"act": "A", "subject": "個体A", "relation": "is_a", "object": "Z", "polarity": -1},
                {"act": "A", "subject": "個体A", "relation": "property", "object": "の一種", "polarity": 1},
            ]

    res = evaluate(_FakeExt(), [ctr_ex, plain_isa], limit=10)
    assert res["self_contradiction_rate"] == 0.5
    assert res["spurious_isa_neg_rate"] == 1.0
    assert 0.9 <= res["obj_span_fidelity"] <= 1.0


def test_beam_contradiction_grounded_coverage_and_dedup() -> None:
    from models.reading_extractor import _beam_candidate_quality_key, _has_duplicate_facts

    dup_rows = [
        {"act": "A", "subject": "個体B", "relation": "is_a", "object": "ベクスロア", "polarity": -1},
        {"act": "A", "subject": "個体B", "relation": "is_a", "object": "ベクスロア", "polarity": -1},
    ]
    assert _has_duplicate_facts(dup_rows)

    ja_sent = "個体Bはハイベクスロアではなく普通のベクスロアです。"
    ja_drop = [{"act": "A", "subject": "個体B", "relation": "is_a", "object": "ベクスロア", "polarity": 1}]
    ja_full = [
        {"act": "A", "subject": "個体B", "relation": "is_a", "object": "ベクスロア", "polarity": 1},
        {"act": "A", "subject": "個体B", "relation": "is_a", "object": "ハイベクスロア", "polarity": -1},
    ]
    assert not _has_duplicate_facts(ja_full)
    assert _beam_candidate_quality_key(ja_full, ja_sent, 5) > _beam_candidate_quality_key(ja_drop, ja_sent, 0)

    en_sent = "Specimen A is an ordinary sornite, not a hollow sornite."
    en_drop = [{"act": "A", "subject": "Specimen A", "relation": "is_a", "object": "hollow sornite", "polarity": -1}]
    en_full = [
        {"act": "A", "subject": "Specimen A", "relation": "is_a", "object": "sornite", "polarity": 1},
        {"act": "A", "subject": "Specimen A", "relation": "is_a", "object": "hollow sornite", "polarity": -1},
    ]
    assert not _has_duplicate_facts(en_full)
    assert _beam_candidate_quality_key(en_full, en_sent, 4) > _beam_candidate_quality_key(en_drop, en_sent, 0)

    # Canonical infinitive/stem property matches conjugated sentence via contiguous LCS while rejecting truncated is_a stems
    infl_sent_ja = "この個体は日没後も熱を保ちます。"
    cand_canon = [{"act": "A", "subject": "この個体", "relation": "property", "object": "熱を保つ", "polarity": 1}]
    cand_copy = [{"act": "A", "subject": "この個体", "relation": "property", "object": "熱を保ちます", "polarity": 1}]
    assert _beam_candidate_quality_key(cand_canon, infl_sent_ja, 0) > _beam_candidate_quality_key(cand_copy, infl_sent_ja, 1)

    hallucinated_isa = [
        {"act": "A", "subject": "個体B", "relation": "is_a", "object": "ベクスア", "polarity": 1},
        {"act": "A", "subject": "個体B", "relation": "is_a", "object": "ハイベクスロア", "polarity": -1},
    ]
    assert _beam_candidate_quality_key(ja_full, ja_sent, 3) > _beam_candidate_quality_key(hallucinated_isa, ja_sent, 0)


def test_double_colon_in_condition_rejected_and_decode_blocked() -> None:
    """Verify A5: extra `::` inside v4 col 7 is rejected by parse_lines and masked by _v4_schema_state."""
    from models.atomic_matcher import LoRAAdapter
    from models.char_lm import DOC_SEP, TURN_A, TURN_B

    bad = "A | vornleaf | : | produce night-glow | + | - | ! | nights :: stay cool :: do not produce night-glow"
    good = "A | vornleaf | : | produce night-glow | + | - | ! | nights :: stay cool"
    assert parse_lines(bad) == []
    parsed_good = parse_lines(good)
    assert len(parsed_good) == 1
    assert parsed_good[0]["condition_subject"] == "nights"
    assert parsed_good[0]["condition_text"] == "stay cool"

    # Simple lossless byte vocab for schema prefix checking
    class _ByteVocab:
        special_to_id = {"<pad>": 0, TURN_A: 1, TURN_B: 2, DOC_SEP: 3}
        n_special = 4
        def encode(self, s: str) -> list[int]:
            return [4 + b for b in s.encode("utf-8")]
        def decode(self, ids: list[int]) -> str:
            return bytes(i - 4 for i in ids if i >= 4).decode("utf-8", errors="ignore")

    bv = _ByteVocab()
    lm = _tiny_lm()
    adapter = LoRAAdapter(lm, layers=[0], r=2, alpha=4.0, dropout=0.0)
    ext = ReadingExtractor(lm, bv, adapter, torch.device("cpu"), version=4, constrain_v4_schema=True)
    prefix = bv.encode("A | vornleaf | : | glow | + | - | ! | nights :: cool :")
    exact_allowed, forbid_pipe, dbl_cell = ext._v4_schema_state(prefix)
    assert exact_allowed is None and forbid_pipe is True and "::" in dbl_cell
    colon_id = bv.encode(":")[0]
    assert ext._is_forbidden_free_tok(colon_id, forbid_pipe, dbl_cell) is True
    # Single colon after text when cell already has `::` (e.g. `10:`) should NOT be blocked if not creating `::`
    prefix_no_adj = bv.encode("A | vornleaf | : | glow | + | - | ! | nights :: 10")
    _, _, dbl_cell2 = ext._v4_schema_state(prefix_no_adj)
    assert ext._is_forbidden_free_tok(colon_id, forbid_pipe, dbl_cell2) is False


def test_prev_coref_parse_span_and_two_turn_resolution() -> None:
    """Verify Step 4.6B-1B: @prev parsing, is_a @prev obj rejection, span gating, and unified agent resolution."""
    from types import SimpleNamespace
    from models.atomic_matcher import LoRAAdapter
    from models.char_lm import DOC_SEP, TURN_A, TURN_B
    from models.protomind_core import ProtoMindCore, REL_IS_A
    from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats, WorkspaceExtractor

    # 1. parse_lines accepts @prev in subject, rejects @prev as is_a object
    ok_lines = "A | Specimen A | = | quelmist | + | - | - | -\nQ | @prev | : | emit steady warmth | 0 | - | - | -"
    parsed = parse_lines(ok_lines)
    assert len(parsed) == 2 and parsed[1]["subject"] == "@prev" and parsed[1]["act"] == "Q"
    bad_isa_obj = "A | Specimen A | = | @prev | + | - | - | -"
    assert parse_lines(bad_isa_obj) == []
    assert parse_lines("Specimen A | = | @prev | +") == []

    # 2. _is_legal_col1_token gates @prev on has_prev_ctx (or multi-line same-sentence @prev)
    class _SpanVocab:
        special_to_id = {"<pad>": 0, TURN_A: 1, TURN_B: 2, DOC_SEP: 3}
        n_special = 4
        def encode(self, s: str) -> list[int]:
            return [4 + b for b in s.encode("utf-8")]
        def decode(self, ids: list[int]) -> str:
            return bytes(i - 4 for i in ids if i >= 4).decode("utf-8", errors="ignore")

    sv = _SpanVocab()
    lm = _tiny_lm()
    ext = ReadingExtractor(lm, sv, LoRAAdapter(lm, layers=[0], r=2, alpha=4.0, dropout=0.0), torch.device("cpu"), version=4)
    pref_q = sv.encode("Q | ")
    at_tok = sv.encode("@")[0]
    srcs = ("does it glow?",)
    srcs_b = (b"does it glow?",)
    assert ext._is_legal_col1_token(pref_q, at_tok, "Q", 1, srcs, srcs_b, has_prev_ctx=False) is False
    assert ext._is_legal_col1_token(pref_q, at_tok, "Q", 1, srcs, srcs_b, has_prev_ctx=True) is True
    # Multi-line output in same sentence (line 2) also permits @prev even if has_prev_ctx=False
    pref_line2 = sv.encode("A | Specimen 1 | = | quelmist | + | - | - | -\nQ | ")
    assert ext._is_legal_col1_token(pref_line2, at_tok, "Q", 1, srcs, srcs_b, has_prev_ctx=False) is True

    # 3. UnifiedProtoMindChat 2-turn resolution when Turn 0 has Specimen A is_a quelmist and Turn 1 starts with @prev
    class _DummyReader:
        version = 4
        use_roster = False
        def __init__(self, script):
            self.script = script
        def extract(self, sentence, prev="", **kwargs):
            return list(self.script.get(sentence, []))

    core = ProtoMindCore()
    agent = UnifiedProtoMindChat.__new__(UnifiedProtoMindChat)
    agent.core = core
    agent.extractor = WorkspaceExtractor(UnsupervisedLanguageStats(), None, core.registry)
    agent.history_turns = []
    agent._v4_total_sents = 0
    agent._v4_fallback_sents = 0
    agent.reading_extractor = _DummyReader({
        "Specimen A is a quelmist.": [
            {"act": "A", "subject": "Specimen A", "relation": "is_a", "object": "quelmist", "polarity": 1}
        ],
        "Does it glow?": [
            {"act": "Q", "subject": "@prev", "relation": "property", "object": "glow", "polarity": 0}
        ],
    })
    p0 = agent._extract_turn_props_with_mode("Specimen A is a quelmist.", speaker_id=0, turn_id=1, doc_id="chat")
    assert len(p0) == 1 and core.registry.concept_name(p0[0].entity_id) == "specimen a"
    core.step(p0[0])
    assert core.desk.active_entity_id == p0[0].entity_id
    agent.history_turns.append((0, "Specimen A is a quelmist."))
    agent.history_turns.append((0, "Does it glow?"))
    p1 = agent._extract_turn_props_with_mode("Does it glow?", speaker_id=0, turn_id=2, doc_id="chat")
    assert len(p1) == 1 and p1[0].entity_id == p0[0].entity_id

    # 4. _reading_props preserves last_ent_id across act=="C" and resolves @prev in doc prose
    agent.reading_extractor = _DummyReader({
        "Vornleaf grows in caves.": [
            {"act": "A", "subject": "vornleaf", "relation": "property", "object": "grow in caves", "polarity": 1}
        ],
        "Dampness rises.": [
            {"act": "C", "subject": "", "relation": "none", "object": "damp", "polarity": 1, "is_condition_obs": True}
        ],
        "It glows.": [
            {"act": "A", "subject": "@prev", "relation": "property", "object": "glow", "polarity": 1}
        ],
    })
    doc_props = agent._reading_props("Vornleaf grows in caves. Dampness rises. It glows.", doc_id="d1", speaker_id=2)
    assert len(doc_props) == 3
    assert core.registry.concept_name(doc_props[2].entity_id) == "vornleaf"


def test_canonicalize_prev_and_resolved_f1_parity() -> None:
    """Verify P0-2 / P0-4 / P1-3: emission-order --canonicalize-prev + resolved F1 parity against orig_facts."""
    from scripts.train_reading_extractor import _rows_to_examples, evaluate

    rows = [
        {
            "passage_id": "test_p0",
            "lang": "en",
            "_src": "unit",
            "mode": "reading",
            "sentences": [
                {
                    "text": "Vornleaf is a bryophyte. Vornleaf grows in caves.",
                    "facts": [
                        {"act": "A", "subject": "vornleaf", "relation": "is_a", "object": "bryophyte", "polarity": 1},
                        {"act": "A", "subject": "vornleaf", "relation": "property", "object": "grow in caves", "polarity": 1},
                    ],
                },
                {
                    "text": "When damp,",
                    "facts": [
                        {"act": "C", "subject": "", "relation": "none", "object": "damp", "polarity": 1, "is_condition_obs": True},
                    ],
                },
                {
                    "text": "It glows faintly.",
                    "facts": [
                        {"act": "A", "subject": "it", "relation": "property", "object": "glow faintly", "polarity": 1},
                    ],
                },
                {
                    "text": "It also stores silver sap.",
                    "facts": [
                        {"act": "A", "subject": "vornleaf", "relation": "property", "object": "store silver sap", "polarity": 1},
                    ],
                },
            ],
        },
        {
            "passage_id": "test_p1_reset",
            "lang": "ja",
            "_src": "unit",
            "mode": "dialogue",
            "sentences": [
                {
                    "text": "標本Aはネルヴィカです。",
                    "facts": [
                        {"act": "A", "subject": "標本A", "relation": "is_a", "object": "ネルヴィカ", "polarity": 1},
                    ],
                },
                {
                    "text": "光りますか？",
                    "facts": [
                        {"act": "Q", "subject": "この個体", "relation": "property", "object": "光る", "polarity": 0},
                    ],
                },
                {
                    "text": "ネルヴィカは光ります。",
                    "reset_prev": True,
                    "facts": [
                        {"act": "A", "subject": "ネルヴィカ", "relation": "property", "object": "光る", "polarity": 1},
                    ],
                },
            ],
        },
    ]

    tr_c, dv_c = _rows_to_examples(rows, canonicalize_prev=True)
    all_c = tr_c + dv_c
    # Verify sent 0 kept explicit subject, sent 2 (bare pronoun) & sent 3 (non-grounded same subj across act=="C") became @prev,
    # while reset_prev clears @prev antecedent cleanly
    assert all_c[0]["facts"][0]["subject"] == "Vornleaf"
    assert all_c[2]["facts"][0]["subject"] == "@prev"
    assert all_c[3]["facts"][0]["subject"] == "@prev"
    assert all_c[2]["orig_facts"][0]["subject"] == "Vornleaf"
    assert all_c[3]["orig_facts"][0]["subject"] == "vornleaf"
    assert all_c[3]["prev_resolved_subject"] == "Vornleaf"

    ja_exs = [e for e in all_c if e["lang"] == "ja"]
    assert ja_exs[1]["facts"][0]["subject"] == "@prev"
    assert ja_exs[1]["orig_facts"][0]["subject"] == "標本A"
    assert ja_exs[2]["facts"][0]["subject"] == "ネルヴィカ"

    class _PredPrevExtractor:
        version = 4
        use_roster = False
        def extract(self, text, prev="", **kwargs):
            if text == "It glows faintly.":
                return [{"act": "A", "subject": "@prev", "relation": "property", "object": "glow faintly", "polarity": 1}]
            if text == "It also stores silver sap.":
                return [{"act": "A", "subject": "@prev", "relation": "property", "object": "store silver sap", "polarity": 1}]
            if text == "光りますか？":
                return [{"act": "Q", "subject": "@prev", "relation": "property", "object": "光る", "polarity": 0}]
            return []

    ev_res = evaluate(_PredPrevExtractor(), [all_c[2], all_c[3], ja_exs[1]], limit=10)
    assert ev_res["f1"] == 1.0 and ev_res["f1_v4"] == 1.0
    assert ev_res["prev_rate_sent0"] == 0.0 and ev_res["prev_rate_sent1plus"] == 1.0
    assert ev_res["prev_rate_ja"] == 1.0 and ev_res["prev_rate_en"] == 1.0


def test_shared_resolve_prev_and_turn_boundary_w_emission_order() -> None:
    """Verify Debugger P1-2/P1-3: shared resolve_prev_subjects, act=='W' emission update, and Turn-1 reset despite desk.active_entity_id."""
    from models.protomind_core import ProtoMindCore
    from models.reading_extractor import resolve_prev_subjects
    from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats, WorkspaceExtractor

    # 1. Shared resolver handles act=='W' and skips act=='C' & '-' identically
    facts_seq = [
        {"act": "W", "subject": "Tama", "relation": "none", "object": "", "polarity": 0},
        {"act": "C", "subject": "-", "relation": "none", "object": "it rains", "polarity": 1},
        {"act": "A", "subject": "@prev", "relation": "is_a", "object": "cat", "polarity": 1},
    ]
    resolved, last_s = resolve_prev_subjects(facts_seq, None)
    assert resolved[2]["subject"] == "Tama" and last_s == "Tama"

    # 2. Agent _extract_turn_props_with_mode starts at None when prev_user=='' even if desk.active_entity_id is set,
    # updates emission-order last entity on act=='W', and carries _last_turn_emitted_entity_id into Turn 2+
    class _DummyReader:
        version = 4
        use_roster = False
        def __init__(self, script):
            self.script = script
        def extract(self, sentence, prev="", **kwargs):
            return list(self.script.get(sentence, []))

    core = ProtoMindCore()
    agent = UnifiedProtoMindChat.__new__(UnifiedProtoMindChat)
    agent.core = core
    agent.lm = None
    agent.projector = None
    agent.vocab = None
    agent.device = torch.device("cpu")
    agent.extractor = WorkspaceExtractor(UnsupervisedLanguageStats(), None, core.registry)
    agent.history_turns = []
    agent._last_turn_emitted_entity_id = None
    agent._v4_total_sents = 0
    agent._v4_fallback_sents = 0
    agent.reading_extractor = _DummyReader({
        "It cools down.": [{"act": "A", "subject": "@prev", "relation": "property", "object": "cool down", "polarity": 1}],
        "Nova shines.": [{"act": "A", "subject": "Nova", "relation": "property", "object": "shine", "polarity": 1}],
        "What does Tama eat?": [{"act": "W", "subject": "Tama", "relation": "none", "object": "", "polarity": 0}],
        "It is a cat.": [{"act": "A", "subject": "@prev", "relation": "is_a", "object": "cat", "polarity": 1}],
        "Does it purr?": [{"act": "Q", "subject": "@prev", "relation": "property", "object": "purr", "polarity": 0}],
    })
    # Pre-seed desk.active_entity_id from an earlier session focus, but prev_user == '' (new Turn 1)
    old_eid = core.registry.get_or_create_concept("old_focus")
    core.desk.active_entity_id = old_eid
    agent.history_turns = [(0, "It cools down. Nova shines.")]
    p_t1_unrel = agent._extract_turn_props_with_mode("It cools down. Nova shines.", speaker_id=0, turn_id=1, doc_id="chat")
    assert len(p_t1_unrel) == 1 and core.registry.concept_name(p_t1_unrel[0].entity_id) == "nova"
    assert not any(pr.entity_id == old_eid for pr in p_t1_unrel)

    # Multi-sentence turn: W -> @prev A inside same turn resolves to Tama (even though W returns None in pass 1)
    agent.history_turns = [(0, "What does Tama eat? It is a cat.")]
    p_w_cat = agent._extract_turn_props_with_mode("What does Tama eat? It is a cat.", speaker_id=0, turn_id=2, doc_id="chat")
    tama_eid = core.registry.get_or_create_concept("tama")
    assert any(core.registry.concept_name(pr.entity_id) == "tama" for pr in p_w_cat if pr.entity_id is not None)
    assert agent._last_turn_emitted_entity_id == tama_eid

    # Subsequent turn where desk.active_entity_id drifted elsewhere still resolves @prev via _last_turn_emitted_entity_id
    core.desk.active_entity_id = old_eid
    agent.history_turns.append((0, "Does it purr?"))
    p_next = agent._extract_turn_props_with_mode("Does it purr?", speaker_id=0, turn_id=3, doc_id="chat")
    assert len(p_next) == 1 and p_next[0].entity_id == tama_eid


def test_stage46c2b_structural_assistant_inquiry_prev() -> None:
    """Verify Fix A2 (P0-2): structural UNKNOWN inquiry tracking (punctuation-free), clearing, and prev context."""
    from models.protomind_core import ACT_ASK_YN, STATE_KNOWN, STATE_UNKNOWN, ThoughtBox
    from tests.test_speech_realizer import _make_tiny_agent

    agent = _make_tiny_agent()
    # 1. UNKNOWN + inquiry_entity_id populates _last_assistant_inquiry_text even WITHOUT '?'/'？'
    tb_inq = ThoughtBox(
        speech_act=ACT_ASK_YN,
        epistemic_state=STATE_UNKNOWN,
        meta_class=2,
        inquiry_entity_id=1,
        inquiry_text="grey quelmist",
    )
    agent._record_assistant_inquiry_state(tb_inq, "Need to clarify subtype: grey quelmist")
    assert agent._last_assistant_inquiry_text == "Need to clarify subtype: grey quelmist"

    # 2. _extract_turn_props_with_mode passes combined prev_user + _last_assistant_inquiry_text to extractor
    seen_prevs: list[str] = []

    class _SpyReader:
        version = 4
        use_roster = False

        def extract(self, sentence, prev="", **kwargs):
            seen_prevs.append(prev)
            return [{"act": "A", "subject": "Specimen 2", "relation": "is_a", "object": "quelmist", "polarity": 1}]

    agent.reading_extractor = _SpyReader()
    agent.history_turns = [
        (0, "Specimen 2 is a quelmist. Does it give off steady warmth?"),
        (1, "Need to clarify subtype: grey quelmist"),
        (0, "Specimen 2 is not a grey one."),
    ]
    agent._extract_turn_props_with_mode("Specimen 2 is not a grey one.", speaker_id=0, turn_id=2, doc_id="chat")
    assert len(seen_prevs) == 1
    assert "Specimen 2 is a quelmist." in seen_prevs[0]
    assert "Does it give off steady warmth?" not in seen_prevs[0]
    assert "Need to clarify subtype: grey quelmist" in seen_prevs[0]

    # 3. STATE_KNOWN clears _last_assistant_inquiry_text EVEN IF reply ends in '?'
    tb_known = ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_KNOWN, meta_class=0, inquiry_text="anything")
    agent._record_assistant_inquiry_state(tb_known, "Yes, is that clear?")
    assert agent._last_assistant_inquiry_text == ""

    # 4. reset_conversation clears _last_assistant_inquiry_text (with clear_memory=False and True)
    agent._record_assistant_inquiry_state(tb_inq, "Still humid")
    assert agent._last_assistant_inquiry_text == "Still humid"
    agent.reset_conversation(clear_memory=False)
    assert agent._last_assistant_inquiry_text == ""


def test_stage46c3_context_only_assistant_inquiry_prev():
    from scripts.train_reading_extractor import _rows_to_examples, is_dev

    pid = next(f"v4t_unit_ctx_{k}" for k in range(32) if not is_dev(f"v4t_unit_ctx_{k}"))
    s0_text = "Specimen 2 is a quelmist."
    asst_inq = "Need to clarify subtype: grey quelmist"
    s2_text = "No, it is not grey."
    rows = [
        {
            "passage_id": pid,
            "lang": "en",
            "mode": "dialogue_turn",
            "_src": "reading_extract_v4t_supp.jsonl",
            "sentences": [
                {
                    "text": s0_text,
                    "speaker": "user",
                    "reset_prev": True,
                    "facts": [
                        {
                            "act": "A",
                            "subject": "Specimen 2",
                            "relation": "is_a",
                            "object": "quelmist",
                            "polarity": 1,
                            "frame": "direct",
                        }
                    ],
                },
                {
                    "text": asst_inq,
                    "speaker": "assistant",
                    "reset_prev": False,
                    "context_only": True,
                    "facts": [],
                },
                {
                    "text": s2_text,
                    "speaker": "user",
                    "reset_prev": False,
                    "facts": [
                        {
                            "act": "A",
                            "subject": "@prev",
                            "relation": "is_a",
                            "object": "grey quelmist",
                            "polarity": -1,
                            "frame": "direct",
                        }
                    ],
                },
            ],
        }
    ]
    tr, dv = _rows_to_examples(rows, skip_dropped_sents=False, drop_empty=False, canonicalize_prev=True)
    assert dv == []
    assert [ex["idx"] for ex in tr] == [0, 2]
    assert tr[0]["prev"] == ""
    assert tr[1]["prev"] == f"{s0_text} {asst_inq}"
    assert tr[1]["prev_resolved_subject"] == "Specimen 2"
    assert tr[1]["facts"][0]["subject"] == "@prev"
    assert tr[1]["orig_facts"][0]["subject"] == "Specimen 2"


def test_stage46c4b_part_query_no_direct_lookup_leak() -> None:
    """Verify part queries do not alias parent LTM via direct_lookup."""
    from models.protomind_core import LAYER_KNOWLEDGE, STATE_UNKNOWN, ClaimRecord
    from tests.test_speech_realizer import _make_tiny_agent

    agent = _make_tiny_agent()
    eid_thurn = agent.core.registry.get_or_create_concept("thurnwell")
    el_emit = agent.core.registry.get_or_create_element("emit glow")
    agent.core.ltm.add_verified_claim(
        ClaimRecord(entity_id=eid_thurn, element_id=el_emit, polarity=1, doc_id="doc0", memory_layer=LAYER_KNOWLEDGE)
    )
    eid_mir = agent.core.registry.get_or_create_concept("ミラレンティス")
    el_ja_glow = agent.core.registry.get_or_create_element("発光する")
    agent.core.ltm.add_verified_claim(
        ClaimRecord(entity_id=eid_mir, element_id=el_ja_glow, polarity=1, doc_id="doc0", memory_layer=LAYER_KNOWLEDGE)
    )

    class _UnrelatedMatcher:
        min_confidence = 0.72
        def relate_many_probs(self, pairs, clause):
            return [[0.02, 0.02, 0.02, 0.90, 0.04] for _ in pairs]

    agent.core.knowledge.atomic_matcher = _UnrelatedMatcher()
    for subj_q, obj_q, raw_q, exp_parent_eid in (
        ("ミラレンティスの根", "発光する", "ミラレンティスの根は発光しますか。", eid_mir),
        ("thurnwell roots", "emit glow", "Do thurnwell roots emit glow?", eid_thurn),
    ):
        pr_part = agent._reading_fact_to_prop(
            {"act": "Q", "subject": subj_q, "relation": "property", "object": obj_q, "polarity": 0},
            raw_q,
            s_idx=0, doc_id="chat", speaker_id=0, turn_id=3, utterance_id=3, is_v4=True,
        )
        assert pr_part is not None and pr_part.entity_id != exp_parent_eid
        assert pr_part.context_text == f"{subj_q} {obj_q}"
        tb_part = agent.core.step(pr_part)
        assert tb_part.epistemic_state == STATE_UNKNOWN








