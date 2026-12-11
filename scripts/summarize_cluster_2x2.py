"""Summarise the 2x2 cluster evaluation ({v4s_c3, v4u} x {m4i4, m4i5}) from persisted JSONs (no GPU, no remote access)."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
M = ROOT / "runs" / "meta_v1"
CONFIGS = [
    ("v4s+m4i4 (最良モデル基準)", "step1_cluster_baseline"),
    ("v4s+m4i5", "step2a_v4s_m4i5_cluster"),
    ("v4u+m4i4", "step2b_v4u_m4i4_cluster"),
    ("v4u+m4i5", "step2b_v4u_m4i5_cluster"),
]


def load(prefix: str) -> dict:
    out = {}
    for k, fn in (("sw", f"sw_val2_{prefix}.json"), ("dev", f"dev_{prefix}.json"), ("g", f"eval_38c_{prefix}.json")):
        p = M / fn
        out[k] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return out


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5 ** n)


def rows_by_id(doc: dict) -> dict:
    return {r["id"]: r for r in doc["rows"]}


def axis_counts(doc: dict) -> dict:
    c = defaultdict(lambda: [0, 0])
    for r in doc["rows"]:
        c[r["axis"]][1] += 1
        c[r["axis"]][0] += int(r["ok"])
    return {k: f"{v[0]}/{v[1]}" for k, v in sorted(c.items())}


def item_counts(doc: dict) -> dict:
    c = defaultdict(lambda: [0, 0])
    for r in doc["rows"]:
        c[r["item"]][1] += 1
        c[r["item"]][0] += int(r["ok"])
    return {k: f"{v[0]}/{v[1]}" for k, v in sorted(c.items())}


def gap(doc: dict) -> tuple[int, int]:
    """(internal_ok but surface wrong) / (internal ok) counted over all non-setup turns of cases"""
    a = b = 0
    for r in doc["rows"]:
        if all(t.get("internal_ok") for t in r["turn_results"]):
            b += 1
            if not r["ok"]:
                a += 1
    return a, b


def main() -> None:
    data = {name: load(pfx) for name, pfx in CONFIGS}
    base = data[CONFIGS[0][0]]
    print("| config | sw_val2 | JA/EN | int_ok | comp5 | dev | sw_train | sw_val | CMA | wrong_pol |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, _ in CONFIGS:
        d = data[name]
        if d["sw"] is None:
            print(f"| {name} | (未実施) |")
            continue
        s = d["sw"]["summary"]
        dv = d["dev"]["metrics"]["overall_case_ok"]
        g = d["g"]
        print(f"| {name} | {s['overall']} | {s['ja']} / {s['en']} | {s['internal_ok']} | {s['composite_5axis']} | {dv['k']}/{dv['n']} | "
              f"{g['small_world_train']['primary']} | {g['small_world_val']['primary']} | {g['cma']['overall']} | {g['cma']['wrong_polarity']} |")
    print()
    for name, _ in CONFIGS[1:]:
        d = data[name]
        if d["sw"] is None:
            continue
        print(f"### {name} vs 基準 (同一クラスタ)")
        for key, label in (("sw", "sw_val2"), ("dev", "dev")):
            vb = d[key].get("vs_baseline", {})
            ov = vb.get("overall", {})
            print(f"- {label}: Δ={ov.get('new')}-{ov.get('base')} only_new={ov.get('only_new')} only_base={ov.get('only_base')} p={ov.get('mcnemar_p')}")
            for ax in ("abstention", "correction", "active_question"):
                a = vb.get(ax, {})
                print(f"    {ax}: {a.get('new')}/{a.get('n')} vs {a.get('base')} (+{a.get('only_new')}/-{a.get('only_base')})")
        pv = d["g"].get("paired_vs_ref", {})
        for k in ("sw_train", "sw_val", "dev", "cma"):
            v = pv.get(k, {})
            print(f"- 38c {k}: {v.get('new_ok')} vs {v.get('old_ok')} (+{v.get('only_new')}/-{v.get('only_old')}) p={v.get('mcnemar_p')}")
        print(f"- sw_val2 axes {axis_counts(d['sw'])}; items {item_counts(d['sw'])}")
        print(f"- dev axes {axis_counts(d['dev'])}")
        print(f"- 知行ギャップ(sw_val2: internal全OKなのに表層NG) {gap(d['sw'])}, (dev) {gap(d['dev'])}")
        print()
    # discordant-case dump for v4u vs v4s (m4i4)
    a, b = data[CONFIGS[0][0]], data["v4u+m4i4"]
    if b["sw"] is not None:
        out = {}
        for key in ("sw", "dev"):
            ra, rb = rows_by_id(a[key]), rows_by_id(b[key])
            out[key] = {"only_old": sorted(i for i in ra if ra[i]["ok"] and not rb[i]["ok"]),
                        "only_new": sorted(i for i in ra if rb[i]["ok"] and not ra[i]["ok"])}
        print("discordant (v4s基準 vs v4u, m4i4):", json.dumps(out, ensure_ascii=False))
        (M / "step2b_v4u_vs_v4s_discordant_ids.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
