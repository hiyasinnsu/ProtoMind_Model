"""Step 3A (B)-1: the dialogue-experience objective and the heard-answer reading (JA / EN, no eval data)."""
from __future__ import annotations

import json

import torch

from models.protomind_core import MATCH_ENTAILED, MATCH_EXCLUSIVE, MATCH_NEGATED, MATCH_SAME, MATCH_UNRELATED
from scripts.collect_dialogue_error_experience import heard_polarity
from scripts.train_cross_matcher import bag_loss, bag_report, load_bags, verdict_matrix


def _row(rel: int, p: float = 0.9) -> list[float]:
    v = [(1.0 - p) / 4.0] * 5
    v[rel] = p
    return v


def test_verdict_matrix_follows_core_reading() -> None:
    vm = verdict_matrix(5, torch.device("cpu"))
    assert vm[1][MATCH_SAME] == 1 and vm[1][MATCH_NEGATED] == -1 and vm[1][MATCH_EXCLUSIVE] == -1
    assert vm[1][MATCH_UNRELATED] == 0 and vm[1][MATCH_ENTAILED] == 1
    assert vm[-1][MATCH_SAME] == -1 and vm[-1][MATCH_NEGATED] == 1 and vm[-1][MATCH_EXCLUSIVE] == 0 and vm[-1][MATCH_ENTAILED] == 0


def test_bag_loss_rewards_one_supporting_instance_bilingual() -> None:
    vm = verdict_matrix(5, torch.device("cpu"))
    for clause in ("ネブラ晶は青緑の光を放ちますか。", "Does the nebra crystal glow blue-green?"):
        inst = [[clause, "a", "x", 1], [clause, "b", "y", 1]]
        bag = {"truth": 1, "instances": inst}
        good = torch.tensor([_row(MATCH_UNRELATED), _row(MATCH_SAME)])
        none = torch.tensor([_row(MATCH_UNRELATED), _row(MATCH_UNRELATED)])
        wrong = torch.tensor([_row(MATCH_UNRELATED), _row(MATCH_NEGATED)])
        lg, ln, lw = (float(bag_loss(p, bag, vm)) for p in (good, none, wrong))
        assert lg < ln and lg < lw
        bag0 = {"truth": 0, "instances": inst}
        assert float(bag_loss(none, bag0, vm)) < float(bag_loss(good, bag0, vm))
        # an atom of polarity -1 that is SAME makes the answer -1
        bag_n = {"truth": -1, "instances": [[clause, "a", "x", -1]]}
        assert float(bag_loss(torch.tensor([_row(MATCH_SAME)]), bag_n, vm)) < float(bag_loss(torch.tensor([_row(MATCH_UNRELATED)]), bag_n, vm))


def test_bag_loss_has_gradient() -> None:
    vm = verdict_matrix(5, torch.device("cpu"))
    logits = torch.zeros(2, 5, requires_grad=True)
    loss = bag_loss(torch.softmax(logits, -1), {"truth": 1, "instances": [["c", "a", "x", 1], ["c", "b", "y", -1]]}, vm)
    loss.backward()
    assert logits.grad is not None and float(logits.grad.abs().sum()) > 0


def test_bag_report_and_dev_split(tmp_path) -> None:
    vm = verdict_matrix(5, torch.device("cpu"))
    bags = [{"truth": 1, "instances": [["c", "a", "x", 1]]}, {"truth": 0, "instances": [["c", "a", "x", 1]]},
            {"truth": -1, "instances": [["c", "a", "x", 1]]}]
    prs = [torch.tensor([_row(MATCH_SAME)]), torch.tensor([_row(MATCH_SAME)]), torch.tensor([_row(MATCH_UNRELATED)])]
    rep = bag_report(bags, prs, vm, 0.7)
    assert rep["n"] == 3 and abs(rep["acc"] - 1 / 3) < 1e-3 and rep["false_settle_rate"] == 1.0 and rep["miss_rate"] == 0.5
    p = tmp_path / "bags.jsonl"
    rows = [{"ep": f"sw_ja_10{i}_c1_t0", "k": 0, "truth": 1, "error": i % 2 == 0, "instances": [["c", "a", "x", 1]]} for i in range(6)]
    rows.append({"ep": "sw_en_201_c2_t1", "k": 0, "truth": 0, "error": True, "instances": [["c", "a", "x", 1]]})
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    tr, dv = load_bags(str(p), 0, 1, False, {"sw_en_201"})
    assert len(tr) == 6 and len(dv) == 1
    tr_e, _ = load_bags(str(p), 0, 1, True, {"sw_en_201"})
    assert len(tr_e) == 3
    tr2, _ = load_bags(str(p), 2, 1, False, {"sw_en_201"})
    tr4, _ = load_bags(str(p), 4, 1, False, {"sw_en_201"})
    assert [r["ep"] for r in tr2] == [r["ep"] for r in tr4[:2]]  # nested sizes for the learning curve


def test_heard_polarity_bilingual() -> None:
    f = lambda pol, act="A", unc=False: {"act": act, "polarity": pol, "explicit_uncertain": unc}  # noqa: E731
    assert heard_polarity([f(1)]) == 1 and heard_polarity([f(-1)]) == -1
    assert heard_polarity([]) == 0 and heard_polarity([f(1, unc=True)]) == 0 and heard_polarity([f(0, act="Q")]) == 0
    assert heard_polarity([f(1), f(-1)]) is None


def test_gate_packets_dev_split_and_accuracy(tmp_path) -> None:
    from models.conceptual_loop import EPISTEMIC_ACT_ABSTAIN_UNKNOWN, EPISTEMIC_ACT_ANSWER, MetacognitiveController
    from scripts.train_gate_dialogue_error import accuracy, load_packets

    rows = [
        {"ep": "sw_ja_106_c1_t0", "k": 0, "packet": {"pos_same": 0.9, "p_unr": 0.05, "has_winning_claim": 1.0}, "label4": EPISTEMIC_ACT_ANSWER},
        {"ep": "sw_en_206_c2_t0", "k": 3, "packet": {"p_unr": 0.95}, "label4": EPISTEMIC_ACT_ABSTAIN_UNKNOWN},
        {"ep": "sw_en_301_abs_unknown_t0", "k": 0, "packet": {"p_unr": 0.95, "cross_entity_hit": 0.0}, "label4": EPISTEMIC_ACT_ABSTAIN_UNKNOWN},
        {"ep": "sw_en_301_c3_t0", "k": 2, "packet": {"p_unr": 0.95}, "label4": EPISTEMIC_ACT_ABSTAIN_UNKNOWN},
    ]
    p = tmp_path / "pk.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    tr, dv = load_packets(p, {"sw_en_301"})
    assert len(tr) == 2 and len(dv) == 1  # dev worlds: unperturbed trajectory only
    rep = accuracy(MetacognitiveController(d_model=32, calibrated_init=False), tr)
    assert rep["n"] == 2 and 0.0 <= rep["acc"] <= 1.0
