"""Phase 8 (Task 8-4) tests: Pure-neural Japanese Q&A, zero `<unk>`, OOD generalization, & VS update."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from config import ModelConfigV2
from env_graph.inquiry_language import (
    ANS_AFFIRM,
    ANS_DENY,
    ANS_UNCERTAIN,
    all_qa_texts,
    build_qa_char_vocab,
    encode_qa_text,
    render_clarifying_question,
    sample_qa_answer,
)
from env_graph.inquiry_world import extract_ep_meta, oracle_eval_board
from models.active_inquiry import ActiveExperimentSynthesizer
from models.graph_common import graph_exact_accuracy
from models.inquiry_language import (
    AnswerUpdateNet,
    select_balanced_reference_outcome,
    select_binary_qa_probe,
    update_vs_from_japanese_answer,
)
from models.protomind_v2 import ProtoMindV2
from models.version_space import VersionSpaceEngine


def test_qa_vocab_zero_unk_and_zero_truncation() -> None:
    vocab = build_qa_char_vocab()
    unk_id = vocab["<unk>"]

    # Every heldout OOD phrasing must have 0 <unk> chars & 0 overlap with train exact strings
    train_set = {t for t, _ in all_qa_texts("train")}
    for txt, lbl in all_qa_texts("heldout"):
        assert txt not in train_set, f"Overlap between train and heldout: {txt}"
        ids, trunc = encode_qa_text(txt, vocab, max_len=128)
        assert not trunc, f"Truncated heldout text: {txt}"
        assert unk_id not in ids, f"Found <unk> in heldout text: {txt}"
        assert lbl in (ANS_AFFIRM, ANS_DENY, ANS_UNCERTAIN)

    # Question renderer produces zero <unk> & zero truncation
    ac = torch.load("data_graph/phase8/ambig_ac_test.pt", weights_only=True)
    q_txt = render_clarifying_question(ac["support_x"][0, 0].numpy(), ac["support_edges"][0, 0].numpy(), ac["support_mask"][0, 0].numpy())
    q_ids, q_trunc = encode_qa_text(q_txt, vocab, max_len=128)
    assert not q_trunc and unk_id not in q_ids


def test_qa_classifier_and_vs_update_s42() -> None:
    ck_p = Path("runs/p8_qa_s42/best.pt")
    if not ck_p.exists():
        pytest.skip("runs/p8_qa_s42/best.pt not trained yet")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck_q = torch.load(ck_p, map_location="cpu", weights_only=False)
    vocab = ck_q["vocab"]
    max_len = int(ck_q["max_len"])
    qa_net = AnswerUpdateNet(vocab_size=len(vocab), max_len=max_len).to(dev).eval()
    qa_net.load_state_dict(ck_q["model_state"])

    # Heldout compositional OOD classification accuracy
    te_items = all_qa_texts("heldout")
    hits = 0
    with torch.no_grad():
        for txt, lbl in te_items:
            ids, _ = encode_qa_text(txt, vocab, max_len=max_len)
            pred = int(qa_net(torch.tensor([ids], dtype=torch.long, device=dev)).argmax(dim=-1).item())
            hits += int(pred == lbl)
    ood_acc = hits / float(len(te_items))
    assert ood_acc >= 0.90, f"Expected heldout OOD >= 0.90, got {ood_acc:.3f}"

    # End-to-end VS update using Japanese AFFIRM/DENY/UNCERTAIN on ambig_ac_test
    ck2 = torch.load("runs/p2_full_protomind_sess_g15_s42/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(dev).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load("runs/p5_cond_v2_s42/best.pt", map_location="cpu", weights_only=False)
    vs = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])
    synth = ActiveExperimentSynthesizer(vs, value_net=None, seed=42)

    ac = torch.load("data_graph/phase8/ambig_ac_test.pt", weights_only=True)
    rng = np.random.default_rng(8402)
    post_hits, total_q = 0, 0
    for i in range(15):
        meta = extract_ep_meta(ac, i)
        hyps, st, _ = vs.build_atomic_compound_vs(
            ac["support_x"][i], ac["support_y"][i], ac["support_edges"][i], ac["support_mask"][i], tau_contra=0.18
        )
        # First verify UNCERTAIN keeps V intact without dropping hypotheses
        if len(hyps) >= 2:
            px, pe, pm_b, _, _ = synth.synthesize(hyps, ac["support_x"][i], ac["support_y"][i], ac["support_edges"][i], ac["support_mask"][i])
            outs = vs.rollout_hypotheses(hyps, px.unsqueeze(0), pe.unsqueeze(0), pm_b.unsqueeze(0))
            y_ref = select_balanced_reference_outcome(outs, pm_b)
            h_unc, st_u, cls_u, tr_u = update_vs_from_japanese_answer(
                vs, hyps, px, pe, pm_b, y_ref, sample_qa_answer(rng, ANS_UNCERTAIN, "heldout"), qa_net, vocab, dev, max_len
            )
            assert not tr_u and cls_u == ANS_UNCERTAIN and len(h_unc) == len(hyps) and st_u == "AMBIGUOUS"

        for _step in range(3):
            if st != "AMBIGUOUS" or len(hyps) <= 1:
                break
            px, pe, pm_b, y_ref = select_binary_qa_probe(vs, synth, hyps)
            y_true = oracle_eval_board(meta, px.numpy(), pe.numpy(), pm_b.numpy())
            is_match = bool(np.array_equal(y_true, y_ref.numpy()))
            ans_txt = sample_qa_answer(rng, ANS_AFFIRM if is_match else ANS_DENY, "heldout")
            hyps, st, _, _ = update_vs_from_japanese_answer(
                vs, hyps, px, pe, pm_b, y_ref, ans_txt, qa_net, vocab, dev, max_len
            )
        if hyps:
            pred = vs.rollout_hypotheses(hyps[:1], ac["query_x"][i], ac["query_edges"][i], ac["query_mask"][i])[0]
            post_hits += int((graph_exact_accuracy(pred, ac["query_y"][i].to(dev), ac["query_mask"][i].to(dev)) > 0.999).sum().item())
        total_q += 4
    assert (post_hits / float(total_q)) >= 0.85
