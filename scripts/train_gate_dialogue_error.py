"""Step 3A (B)-1, gate side: update the epistemic gate from what the partner's later turn implied.

Starts from the current gate (it is never trained from scratch here) and mixes three sources:
  - dialogue packets (scripts/collect_dialogue_error_experience.py --packets-out): the sensor packet of a yes/no turn
    and the action the HEARD answer implies (answer when the partner's answer was settled, abstain when it was not known);
  - replay: the earlier training material of the gate (synthetic packets + small_world_train runtime packets),
    so that asking and the other learned stances are not forgotten.
Held-out: packets of the dev worlds (small_world_cal, unperturbed) and the replay validation split.
No evaluation data and no scorer are read.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.conceptual_loop import EPISTEMIC_ACT_NAMES, EpistemicSensorPacket, MetacognitiveController  # noqa: E402
from scripts.train_epistemic_gate import collect_sw_train_packets, generate_synthetic_packets  # noqa: E402


def load_packets(path: Path, dev_domains: set[str]) -> tuple[list[tuple[EpistemicSensorPacket, int]], list[tuple[EpistemicSensorPacket, int]]]:
    valid = {f.name for f in dataclasses.fields(EpistemicSensorPacket)}
    tr, dv = [], []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        pkt = EpistemicSensorPacket(**{k: v for k, v in r["packet"].items() if k in valid})
        dom = str(r.get("dom") or next((d for d in dev_domains if str(r["ep"]).startswith(d + "_")), ""))
        if dom in dev_domains:
            if int(r.get("k", 0)) == 0:
                dv.append((pkt, int(r["label4"])))
        else:
            tr.append((pkt, int(r["label4"])))
    return tr, dv


def accuracy(ctrl: MetacognitiveController, data: list[tuple[EpistemicSensorPacket, int]]) -> dict:
    if not data:
        return {"n": 0}
    ok = 0
    per: dict[str, list[int]] = {}
    for p, y in data:
        a, _ = ctrl.decide_epistemic_action(p)
        ok += int(a == y)
        c = per.setdefault(EPISTEMIC_ACT_NAMES[y], [0, 0])
        c[0] += int(a == y)
        c[1] += 1
    return {"n": len(data), "acc": round(ok / len(data), 4), "per_class": {k: f"{v[0]}/{v[1]}" for k, v in per.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-gate", default="runs/stage8_pm_v7_2_s2c/epistemic_gate_step3a.pt")
    ap.add_argument("--packets", required=True)
    ap.add_argument("--sw-cache", default="runs/stage8_pm_v7_2_s2c/sw_train_packets_cache.json")
    ap.add_argument("--dev-domains", default="data_jpn_v2/small_world_cal.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="number of dialogue packets used (0: all)")
    ap.add_argument("--dialogue-weight", type=int, default=8, help="repetitions of each dialogue packet in the mix")
    ap.add_argument("--sw-weight", type=int, default=8)
    ap.add_argument("--balance", action="store_true",
                    help="weight dialogue packets so each implied action contributes equally (the heard answers are mostly settled)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev_doms = {json.loads(ln)["id"] for ln in (ROOT / args.dev_domains).read_text(encoding="utf-8").splitlines() if ln.strip()}
    dia_tr, dia_dev = load_packets(ROOT / args.packets, dev_doms)
    random.Random(args.seed).shuffle(dia_tr)
    if args.limit > 0:
        dia_tr = dia_tr[: args.limit]
    sw = [(p, y) for p, y, _ in collect_sw_train_packets(ROOT / args.sw_cache)]
    synth = generate_synthetic_packets(n_per_class=2000, seed=20261212)
    split = int(0.85 * len(synth))
    synth_tr, synth_va = synth[:split], synth[split:]

    ctrl = MetacognitiveController(d_model=2048, calibrated_init=False)
    ctrl.load_epistemic_gate_state(ROOT / args.init_gate)
    ctrl.eval()
    use_mlp = bool(ctrl.epistemic_gate_use_mlp.item())
    use_raw = bool(ctrl.epistemic_gate_use_raw_text.item())
    before = {"dialogue_dev": accuracy(ctrl, dia_dev), "dialogue_train": accuracy(ctrl, dia_tr),
              "replay_synth_val": accuracy(ctrl, synth_va), "replay_sw_train": accuracy(ctrl, sw)}

    head = ctrl.epistemic_gate_mlp if use_mlp else ctrl.epistemic_gate_linear
    base = synth_tr + sw * max(1, args.sw_weight)
    dia_w = float(max(0, args.dialogue_weight))
    cls_n: dict[int, int] = {}
    for _, lbl in dia_tr:
        cls_n[lbl] = cls_n.get(lbl, 0) + 1
    wts = [1.0] * len(base)
    for _, lbl in dia_tr:
        wts.append(dia_w * (len(dia_tr) / (len(cls_n) * cls_n[lbl]) if args.balance else 1.0))
    mix = base + dia_tr
    x = torch.tensor([p.to_feature_vector(use_raw_text=use_raw) for p, _ in mix], dtype=torch.float32)
    y = torch.tensor([lbl for _, lbl in mix], dtype=torch.long)
    w = torch.tensor(wts, dtype=torch.float32)
    torch.manual_seed(args.seed)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-3)
    ctrl.train()
    for _ in range(args.epochs):
        opt.zero_grad()
        loss = (F.cross_entropy(head(x), y, reduction="none") * w).sum() / w.sum()
        loss.backward()
        opt.step()
    ctrl.eval()
    after = {"dialogue_dev": accuracy(ctrl, dia_dev), "dialogue_train": accuracy(ctrl, dia_tr),
             "replay_synth_val": accuracy(ctrl, synth_va), "replay_sw_train": accuracy(ctrl, sw)}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ctrl.epistemic_gate_state_dict(), out)
    rep = {"args": vars(args), "use_mlp": use_mlp, "use_raw_text": use_raw, "n_dialogue_train": len(dia_tr),
           "n_dialogue_dev": len(dia_dev), "before": before, "after": after}
    out.with_suffix(".json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
