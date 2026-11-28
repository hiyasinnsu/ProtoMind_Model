"""Phase 3 手順 3: 思考 → 言葉のデコーダ（`HypothesisToSentence`）を学習・評価する。

凍結した ProtoMindV2 が例から作った仮説（`z_win`）を入力に、そのエピソードのルールを述べる文を生成する。
学習は ID 212 ルールのエピソードと、その言い回し（`pair_train`）だけ。Comp-OOD 64 ルールは評価だけに使う。
評価: (1) 生成した文が正しいルールの言い回し（全 18 通り）のどれかと完全に一致する割合。
(2) 往復: 生成した文を手順 2 のエンコーダで読み戻し、凍結した世界モデルでクエリを解いた正答率。
手順 4（環境変数 AMBIG=1）: 曖昧な問題の学習用エピソードで、各仮説スロットのクエリ予測が query_y（ルール 1）と
alt_query_y（ルール 2）のどちらに一致するかでスロットのルールを決め、「スロット → そのルールの文」の組も学習に加える。
評価に「曖昧な問題で上位 2 つの仮説を文にした質問」の成否を加える。
Run (project root): [AMBIG=1] python -X utf8 train_phase3_decode.py <protomind_ckpt> <lang_enc_ckpt> <seed> [epochs] [out_dir]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import ModelConfigV2
import os

from env_graph.generator import META_AMBIGUOUS
from env_graph.language import all_rule_sentences, encode, encode_with_codes, rule_sentences
from env_graph.rules import apply_known_rule, find_consistent_single_rules
from models.graph_common import graph_exact_accuracy, predict_graph_from_logits
from models.language_encoder import HypothesisToSentence, SentenceToHypothesis
from models.protomind_v2 import ProtoMindV2
from train import set_seed
from train_phase2 import _to_device_batch


def main() -> None:
    ck, enc_ck, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    out_dir = Path(sys.argv[5]) if len(sys.argv) > 5 else Path("runs") / f"p3_decode_s{seed}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    pl = torch.load(ck, map_location=dev, weights_only=False)
    pm = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev)
    pm.load_state_dict(pl["model_state"])
    pm.eval()
    for p in pm.parameters():
        p.requires_grad_(False)
    ep_enc = torch.load(enc_ck, map_location=dev, weights_only=False)
    vocab = ep_enc["vocab"]
    MAXL = int(ep_enc.get("max_len", 96))
    enc = SentenceToHypothesis(
        len(vocab),
        d_model=pm.d_model,
        d_text=int(ep_enc.get("enc_dim", 128)),
        n_layers=int(ep_enc.get("enc_layers", 3)),
        max_len=MAXL,
        factorized=bool(ep_enc.get("factorized", True)),
        use_char_eq=bool(ep_enc.get("use_char_eq", False)),
    ).to(dev)
    enc.load_state_dict(ep_enc["state"])
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    idx_of = {ch: i for i, ch in enumerate(vocab)}

    def load(name: str) -> dict:
        d = torch.load(f"data_graph/full/{name}.pt", weights_only=True)
        i = (d["meta_label"] == 0).nonzero(as_tuple=True)[0] if "comp" not in name else torch.arange(len(d["meta_label"]))
        return {k: v[i] for k, v in d.items()}

    tr, va, co = load("train"), load("val"), load("test_comp_ood")

    @torch.no_grad()
    def teacher(d: dict) -> tuple[torch.Tensor, float]:
        zs, acc = [], []
        for s in range(0, len(d["rule_id"]), 64):
            b = _to_device_batch(d, torch.arange(s, min(s + 64, len(d["rule_id"]))), dev)
            o = pm(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                   b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            zs.append(o["z_win"].cpu())
            acc.append(graph_exact_accuracy(predict_graph_from_logits(o["query_logits"], b["query_mask"]),
                                            b["query_y"], b["query_mask"]).cpu())
        return torch.cat(zs), float(torch.cat(acc).mean())

    z_tr, _ = teacher(tr)
    tr_rules = tr["rule_id"].clone()
    if os.environ.get("AMBIG") == "1":
        # slot-level pairs from AMBIGUOUS training episodes (rule of each slot = the reading its query prediction matches)
        dfull = torch.load("data_graph/full/train.pt", weights_only=True)
        ai = (dfull["meta_label"] == META_AMBIGUOUS).nonzero(as_tuple=True)[0]
        amb = {k: v[ai] for k, v in dfull.items()}
        alt = []
        for i in range(len(ai)):
            arr = [amb[k][i].numpy() for k in ("support_x", "support_y", "support_edges", "support_mask")]
            qx, qe, qm, aq = (amb[k][i].numpy() for k in ("query_x", "query_edges", "query_mask", "alt_query_y"))
            cands = [r for r in find_consistent_single_rules(*arr) if r != int(amb["rule_id"][i])
                     and (apply_known_rule(r, qx, qe, qm.astype(bool))[qm.astype(bool)] == aq[qm.astype(bool)]).all()]
            alt.append(cands[0] if cands else -1)
        alt = torch.tensor(alt)
        zs, rs = [], []
        with torch.no_grad():
            for s in range(0, len(ai), 64):
                idx = torch.arange(s, min(s + 64, len(ai)))
                b = _to_device_batch(amb, idx, dev)
                o = pm(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                       b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
                M = o["hyp_slots"].shape[1]
                for m in range(M):
                    pred = predict_graph_from_logits(o["hyp_q_logits"][:, m], b["query_mask"])
                    ok1 = graph_exact_accuracy(pred, b["query_y"], b["query_mask"]) > 0.5
                    ok2 = graph_exact_accuracy(pred, b["alt_query_y"], b["query_mask"]) > 0.5
                    for j in range(len(idx)):
                        r = int(amb["rule_id"][idx[j]]) if bool(ok1[j]) else (int(alt[idx[j]]) if bool(ok2[j]) else -1)
                        if r >= 0:
                            zs.append(o["hyp_slots"][j, m].cpu()); rs.append(r)
        print(f"[ambig] slot pairs {len(rs)} from {len(ai)} episodes (alt rule found {int((alt >= 0).sum())})", flush=True)
        z_tr = torch.cat([z_tr, torch.stack(zs)])
        tr_rules = torch.cat([tr_rules, torch.tensor(rs)])
    z_va, ref_va = teacher(va)
    z_co, ref_co = teacher(co)
    rng = np.random.default_rng(seed)
    cache: dict[tuple[int, str], list[str]] = {}

    def sents(r: int, split: str) -> list[str]:
        if (r, split) not in cache:
            cache[(r, split)] = rule_sentences(r, split)
        return cache[(r, split)]

    dec = HypothesisToSentence(len(vocab), d_model=pm.d_model).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=5e-4, weight_decay=0.01)

    def to_text(ids: list[int]) -> str:
        out = []
        for i in ids:
            if i == 3:
                break
            if i >= 4:
                out.append(vocab[i])
        return "".join(out)

    @torch.no_grad()
    def evaluate(d: dict, z: torch.Tensor) -> dict:
        dec.eval()
        exact, acc, examples = [], [], []
        for s in range(0, len(d["rule_id"]), 64):
            idx = torch.arange(s, min(s + 64, len(d["rule_id"])))
            gen = dec.generate(z[idx].to(dev))
            texts = [to_text(g.tolist()) for g in gen]
            for j, t in zip(idx.tolist(), texts):
                exact.append(t in set(sents(int(d["rule_id"][j]), "all")))
            if bool(ep_enc.get("use_char_eq", False)):
                enc_rows = [encode_with_codes(t, idx_of, MAXL, pad_to=MAXL) for t in texts]
                ids = torch.tensor([r[0] for r in enc_rows], device=dev)
                codes = torch.tensor([r[1] for r in enc_rows], device=dev)
                h_enc = enc(ids, codes)
            else:
                ids = torch.tensor([encode(t, vocab, MAXL) for t in texts], device=dev)
                h_enc = enc(ids)
            b = _to_device_batch(d, idx, dev)
            lg = pm.world_predictor(b["query_x"], b["query_edges"], b["query_mask"], h_enc)
            acc.append(graph_exact_accuracy(predict_graph_from_logits(lg, b["query_mask"]), b["query_y"], b["query_mask"]).cpu())
            if s == 0:
                examples = texts[:3]
        dec.train()
        return {"exact": float(np.mean(exact)), "roundtrip_acc": float(torch.cat(acc).mean()), "examples": examples}

    owner = {s: r for r, ss in all_rule_sentences("all").items() for s in ss}
    va_full = torch.load("data_graph/full/val.pt", weights_only=True)
    va_amb_idx = (va_full["meta_label"] == META_AMBIGUOUS).nonzero(as_tuple=True)[0]

    @torch.no_grad()
    def eval_ambig() -> dict:
        dec.eval()
        n_ok = n_valid = n_meta_ok = n_disagree = 0
        example = ""
        for s in range(0, len(va_amb_idx), 32):
            idx = va_amb_idx[s:s + 32]
            b = _to_device_batch(va_full, idx, dev)
            o = pm(b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                   b["query_x"], b["query_edges"], b["query_mask"], use_memory=False)
            # best hypothesis + the best one whose query prediction differs from it (a genuinely different reading)
            qp = o["hyp_q_logits"].argmax(-1)
            qm = b["query_mask"].bool()[:, None, :, None]
            errs = o["hyp_errs"]
            best = errs.argmin(1)
            same = ((qp == qp[torch.arange(len(idx)), best][:, None]) | ~qm).flatten(2).all(-1)
            errs2 = errs.masked_fill(same, float("inf"))
            second = torch.where(torch.isinf(errs2.min(1).values), errs.argsort(1)[:, 1], errs2.argmin(1))
            order = torch.stack([best, second], dim=1)
            hs = o["hyp_slots"].gather(1, order[..., None].expand(-1, -1, o["hyp_slots"].shape[-1]))
            texts = [to_text(g.tolist()) for g in dec.generate(hs.reshape(-1, hs.shape[-1]))]
            meta_pred = o["meta_probs"].argmax(-1).tolist()
            for j, i in enumerate(idx.tolist()):
                t1, t2 = texts[2 * j], texts[2 * j + 1]
                r1, r2 = owner.get(t1), owner.get(t2)
                cons = set(find_consistent_single_rules(*(va_full[k][i].numpy() for k in
                                                         ("support_x", "support_y", "support_edges", "support_mask"))))
                n_valid += r1 is not None and r2 is not None
                ok = r1 is not None and r2 is not None and r1 != r2 and r1 in cons and r2 in cons
                n_ok += ok
                if ok and meta_pred[j] == META_AMBIGUOUS:
                    n_meta_ok += 1
                if ok:
                    qx_i = va_full["query_x"][i].numpy()
                    qe_i = va_full["query_edges"][i].numpy()
                    qm_i = va_full["query_mask"][i].numpy().astype(bool)
                    p1 = apply_known_rule(r1, qx_i, qe_i, qm_i)[qm_i]
                    p2 = apply_known_rule(r2, qx_i, qe_i, qm_i)[qm_i]
                    if not np.array_equal(p1, p2):
                        n_disagree += 1
                if ok and not example:
                    example = f"「{t1}」それとも「{t2}」どちらのルールですか？"
        dec.train()
        n = len(va_amb_idx)
        return {
            "both_valid": n_valid / n,
            "two_consistent_candidates": n_ok / n,
            "meta_ambig_and_two_consistent": n_meta_ok / n,
            "query_disagree": n_disagree / n,
            "example": example,
        }

    t0 = time.time()
    N = len(tr_rules)
    hist = []
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N)
        tot = 0.0
        for s in range(0, N, 64):
            idx = perm[s:s + 64]
            texts = [sents(int(r), "pair_train")[rng.integers(0, len(sents(int(r), "pair_train")))]
                     for r in tr_rules[idx].tolist()]
            ids = torch.tensor([encode(t, vocab, MAXL) for t in texts], device=dev)
            logits = dec(z_tr[idx].to(dev), ids[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), ignore_index=0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
            opt.step()
            tot += float(loss)
        if ep % 5 == 0 or ep == epochs:
            r = {"ep": ep, "loss": round(tot / (N / 64), 4), "val": evaluate(va, z_va)}
            hist.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    res = {
        "seed": seed,
        "teacher": ck,
        "enc_ckpt": enc_ck,
        "max_len": MAXL,
        "d_model": pm.d_model,
        "ref_val_from_examples": ref_va,
        "ref_comp_from_examples": ref_co,
        "hist": hist,
        "val": evaluate(va, z_va),
        "comp_ood": evaluate(co, z_co),
        "val_ambig_question": eval_ambig(),
        "ambig_training": os.environ.get("AMBIG") == "1",
        "sec": round(time.time() - t0, 1),
        "params": sum(p.numel() for p in dec.parameters()),
    }
    print(json.dumps(res, ensure_ascii=False), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "vocab": vocab,
        "state": dec.state_dict(),
        "teacher": ck,
        "enc_ckpt": enc_ck,
        "max_len": 96,
        "d_model": pm.d_model,
        "ambig_training": os.environ.get("AMBIG") == "1",
        "seed": seed,
    }, out_dir / "lang_dec.pt")
    (out_dir / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
