"""保存済みデータで、評価用の「新しい組み合わせ」が本当に学習用に出てこないかを、ラベルの集合で調べる（データ監査）。
Run: python -X utf8 analysis/split_rule_disjoint.py"""
import sys, torch
sys.path.insert(0, ".")
from env_graph.rules import COMP_OOD_RULE_IDS, ID_RULE_IDS
from env_graph.compound_logic import CompoundRuleSpec, AtomLit, is_comp_ood_spec
L = lambda p: torch.load(p, weights_only=False)
co = set(COMP_OOD_RULE_IDS)
# Phase 2: rule_id
tr = L("data_graph/full/train.pt"); trr = set(tr["rule_id"][tr["rule_id"] >= 0].tolist())
print("full: 学習用のルールのうち Comp-OOD のもの", len(trr & co))
for f in ("test_comp_ood", "val", "test_id"):
    d = L(f"data_graph/full/{f}.pt"); r = set(d["rule_id"][d["rule_id"] >= 0].tolist())
    print(f"  {f}: ルール {len(r)} 種, 学習用にないもの {len(r - trr)}, Comp-OOD のもの {len(r & co)}")
# Phase 4: ordered pairs of rules in 2-step programs
def pairs(d):
    out = set()
    for ns, rs in zip(d["n_steps"].tolist(), d["rule_seq"].tolist()):
        rs = [x for x in rs[:ns] if x >= 0]
        out |= {(rs[i], rs[i + 1]) for i in range(len(rs) - 1)}
    return out
def rules(d): return {x for rs in d["rule_seq"].tolist() for x in rs if x >= 0}
p4 = L("data_graph/phase4/train.pt"); tp, trs = pairs(p4), rules(p4)
print("phase4: 学習用のルールのうち Comp-OOD のもの", len(trs & co))
for f in ("test_pair_ood", "test_comp_ood", "test_len3_ood", "test_id"):
    d = L(f"data_graph/phase4/{f}.pt"); pp = pairs(d)
    print(f"  {f}: 手の組 {len(pp)} 種, 学習用に同じ組があるもの {len(pp & tp)}, Comp-OOD のルールを含む問題の割合 "
          f"{sum(any(x in co for x in rs if x >= 0) for rs in d['rule_seq'].tolist()) / len(d['rule_seq']):.3f}")
# Phase 5: compound specs
def specs(d):
    out = []
    for i in range(len(d["n_lits"])):
        nl = int(d["n_lits"][i]); lits = tuple(AtomLit(int(d["lit_c"][i, j]), int(d["lit_neg"][i, j]), int(d["lit_rel"][i, j])) for j in range(nl))
        out.append(CompoundRuleSpec(lits, tuple(int(d["ops"][i, j]) for j in range(max(0, nl - 1))), int(d["a_idx"][i])))
    return out
p5 = specs(L("data_graph/phase5/train.pt")); print("phase5: 学習用で Comp-OOD に当たる規則", sum(is_comp_ood_spec(s) for s in p5), "/", len(p5))
tr5 = {repr(s) for s in p5}
for f in ("test_comp_ood", "test_depth3_ood", "test_id"):
    s = specs(L(f"data_graph/phase5/{f}.pt"))
    print(f"  {f}: Comp-OOD に当たる割合 {sum(is_comp_ood_spec(x) for x in s) / len(s):.3f}, 学習用と同じ規則 {sum(repr(x) in tr5 for x in s)}/{len(s)}")
# Phase 7: branch (guard condition x quantifier x then/else)
def bkeys(d): return {(int(a), int(b), int(c), int(e)) for a, b, c, e in zip(d["guard_c_idx"], d["guard_quant"], d["then_rule"], d["else_rule"])}
def gq(d): return {(int(a), int(b)) for a, b in zip(d["guard_c_idx"], d["guard_quant"])}
b7 = L("data_graph/phase7/branch_train.pt")
for f in ("branch_comp_ood", "branch_test_id"):
    d = L(f"data_graph/phase7/{f}.pt")
    print(f"phase7 {f}: (条件,量,then,else) が学習用と同じ {len(bkeys(d) & bkeys(b7))}/{len(bkeys(d))}, (条件,量) が学習用と同じ {len(gq(d) & gq(b7))}/{len(gq(d))}")
