"""Phase 3 手順 2・5: 文 → 仮説のエンコーダ（`models/language_encoder.py`）を、凍結した ProtoMindV2 を先生にして学習・評価する。

損失: 文から作った仮説を凍結した世界モデルに入れたときのクエリの誤差 + 例から作った仮説（先生）とのコサイン距離。
学習には ID の 212 ルールの文だけを使う。Comp-OOD の 64 ルールの文は学習に一度も使わない。
モード:
- 既定 (`TRAIN_SPLIT=pair_train` / `train`, `DEFS=0`, `BIND=0`): 手順 2 の標準エンコーダ学習。
- `BIND=1`: 手順 5（案 A: 純ニューラル `CharEq` 関係自己注意 ＋ `split="train"` 語彙分離 ＋
  妨害定義・再定義入り学習 ＋ 決定論的アンチ・ショートカット評価）。`EVAL_TEST=1` 時のみ test を評価する。
Run (project root):
  TRAIN_SPLIT=pair_train python -X utf8 train_phase3_lang.py <protomind_ckpt> <seed> [epochs] [out_dir]
  BIND=1 python -X utf8 train_phase3_lang.py <protomind_ckpt> <seed> [epochs] [out_dir]
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from config import ModelConfigV2, TrainConfigV2
from env_graph.language import (
    DEF_TEMPLATE,
    FAKE_CHARS,
    HELDOUT_ACT_INDEX,
    HELDOUT_COND_INDEX,
    JOINERS,
    build_char_vocab,
    encode,
    encode_context_and_body,
    heldout_with_definitions,
    rule_parts,
    rule_sentences,
)
from env_graph.rules import ID_RULE_IDS, apply_known_rule
from models.graph_common import graph_ce_loss, graph_exact_accuracy, predict_graph_from_logits
from models.language_encoder import SentenceToHypothesis
from models.protomind_v2 import ProtoMindV2
from train import atomic_save_checkpoint, set_seed
from train_phase2 import _to_device_batch

PUA_CHARS = [chr(0xE000 + i) for i in range(64)]
GREEK_CHARS = [chr(0x03B1 + i) for i in range(24)]
KANA_SET = set(FAKE_CHARS) | set("がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽっゃゅょをん")


def _encode_pair_batch(
    pairs: list[tuple[str, str]],
    vocab_idx: dict[str, int],
    max_len: int,
    device: torch.device,
    dynamic_pad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    encoded = [encode_context_and_body(ctx, body, vocab_idx, max_len=max_len, pad_to=None if dynamic_pad else max_len)
               for ctx, body in pairs]
    n_trunc = sum(1 for _, _, _, tr in encoded if tr)
    if dynamic_pad:
        pad_len = min(max_len, max(len(ids) for ids, _, _, _ in encoded))
        ids_list = [ids + [0] * (pad_len - len(ids)) for ids, _, _, _ in encoded]
        codes_list = [cds + [0] * (pad_len - len(cds)) for _, cds, _, _ in encoded]
        segs_list = [sg + [0] * (pad_len - len(sg)) for _, _, sg, _ in encoded]
    else:
        ids_list = [ids for ids, _, _, _ in encoded]
        codes_list = [cds for _, cds, _, _ in encoded]
        segs_list = [sg for _, _, sg, _ in encoded]
    return (
        torch.tensor(ids_list, dtype=torch.long, device=device),
        torch.tensor(codes_list, dtype=torch.long, device=device),
        torch.tensor(segs_list, dtype=torch.long, device=device),
        n_trunc,
    )


def _rand_word(rng: np.random.Generator, pool: list[str], lo: int = 3, hi: int = 12) -> str:
    ln = int(rng.integers(lo, hi + 1))
    return "".join(pool[int(i)] for i in rng.integers(0, len(pool), ln))


def _perturb_with_oov(known: str, rng: np.random.Generator, mix_kana: bool = True) -> str:
    out = []
    for ch in known:
        if ch in KANA_SET and rng.random() < 0.40:
            src = PUA_CHARS if (not mix_kana or rng.random() < 0.35) else list(FAKE_CHARS)
            out.append(src[int(rng.integers(0, len(src)))])
        elif rng.random() < 0.18:
            out.append(PUA_CHARS[int(rng.integers(0, len(PUA_CHARS)))])
        else:
            out.append(ch)
        if rng.random() < 0.08:
            ins_len = int(rng.integers(1, 4))
            src = PUA_CHARS if rng.random() < 0.4 else list(FAKE_CHARS)
            out.extend(src[int(rng.integers(0, len(src)))] for _ in range(ins_len))
    s = "".join(out)
    return s if s != known else s + PUA_CHARS[int(rng.integers(0, len(PUA_CHARS)))]


def _new_phrase_for_bind(
    orig: str,
    slot: int,
    r: int,
    id_rules: list[int],
    used: set[str],
    rng: np.random.Generator,
    mode: str = "hard",
) -> str:
    mixed_pool = list(FAKE_CHARS) + PUA_CHARS
    for _ in range(50):
        u = rng.random()
        if mode == "clean":
            if u < 0.60:
                cand = _rand_word(rng, PUA_CHARS, lo=3, hi=10)
            elif u < 0.85:
                cand = _rand_word(rng, mixed_pool, lo=3, hi=14)
            else:
                cand = _perturb_with_oov(orig, rng)
        elif mode == "clean_dist":
            if u < 0.65:
                cand = _rand_word(rng, PUA_CHARS, lo=3, hi=10)
            else:
                cand = _rand_word(rng, mixed_pool, lo=3, hi=12)
        elif mode == "hard_dist":
            if u < 0.50:
                cand = _perturb_with_oov(orig, rng)
            elif u < 0.70:
                r3 = id_rules[int(rng.integers(0, len(id_rules)))]
                if r3 == r:
                    continue
                cand = rule_parts(r3, int(rng.integers(0, 2)), int(rng.integers(0, 2)))[slot]
            else:
                pool = PUA_CHARS if rng.random() < 0.5 else mixed_pool
                cand = _rand_word(rng, pool, lo=3, hi=12)
        else:  # "hard"
            if u < 0.18:
                r2 = id_rules[int(rng.integers(0, len(id_rules)))]
                if r2 == r:
                    continue
                cand = rule_parts(r2, int(rng.integers(0, 2)), int(rng.integers(0, 2)))[slot]
            elif u < 0.34:
                r2 = id_rules[int(rng.integers(0, len(id_rules)))]
                if r2 == r:
                    continue
                cand = _perturb_with_oov(rule_parts(r2, int(rng.integers(0, 2)), int(rng.integers(0, 2)))[slot], rng)
            elif u < 0.58:
                cand = _perturb_with_oov(orig, rng)
            elif u < 0.82:
                cand = _rand_word(rng, PUA_CHARS, lo=3, hi=10)
            else:
                cand = _rand_word(rng, mixed_pool, lo=3, hi=14)
        if cand not in used and cand != orig:
            return cand
    while True:
        cand = _rand_word(rng, PUA_CHARS, lo=6, hi=12) + PUA_CHARS[int(rng.integers(0, len(PUA_CHARS)))]
        if cand not in used and cand != orig:
            return cand


def _bind_train_pair(
    r: int,
    id_rules: list[int],
    rng: np.random.Generator,
    stage: str = "hard",
) -> tuple[str, str]:
    c, a = rule_parts(r, int(rng.integers(0, 2)), int(rng.integers(0, 2)))
    joiner = JOINERS[int(rng.integers(0, 2))]
    if stage == "plain":
        return "", joiner.format(c=c, a=a)

    is_clean = stage == "clean"
    plain_p = 0.20 if is_clean else 0.15
    known_p = 0.35 if is_clean else 0.30
    rep_p = 0.75 if is_clean else 0.80
    body_mode = "clean" if is_clean else "hard"
    dist_mode = "clean_dist" if is_clean else "hard_dist"
    two_dist_p = 0.70 if is_clean else 0.75

    u = rng.random()
    if u < plain_p:
        return "", joiner.format(c=c, a=a)

    defs: list[str] = []
    used = {c, a}
    if u < known_p:
        body_c, body_a = c, a
    else:
        rep_c = rng.random() < rep_p
        rep_a = rng.random() < rep_p
        if not rep_c and not rep_a:
            if rng.random() < 0.5:
                rep_c = True
            else:
                rep_a = True
        if rep_c:
            fc = _new_phrase_for_bind(c, 0, r, id_rules, used, rng, mode=body_mode)
            used.add(fc)
            defs.append(DEF_TEMPLATE.format(new=fc, known=c))
            body_c = fc
        else:
            body_c = c
        if rep_a:
            fa = _new_phrase_for_bind(a, 1, r, id_rules, used, rng, mode=body_mode)
            used.add(fa)
            defs.append(DEF_TEMPLATE.format(new=fa, known=a))
            body_a = fa
        else:
            body_a = a

    dist_slots = [0, 1] if rng.random() < two_dist_p else [int(rng.integers(0, 2))]
    for slot in dist_slots:
        target_orig = c if slot == 0 else a
        rd = id_rules[int(rng.integers(0, len(id_rules)))]
        orig_d = rule_parts(rd, int(rng.integers(0, 2)), int(rng.integers(0, 2)))[slot]
        for _ in range(30):
            if rd != r and orig_d != target_orig:
                break
            rd = id_rules[int(rng.integers(0, len(id_rules)))]
            orig_d = rule_parts(rd, int(rng.integers(0, 2)), int(rng.integers(0, 2)))[slot]
        fd = _new_phrase_for_bind(orig_d, slot, r, id_rules, used | {body_c, body_a}, rng, mode=dist_mode)
        used.add(fd)
        defs.append(DEF_TEMPLATE.format(new=fd, known=orig_d))

    rng.shuffle(defs)
    return "".join(defs), joiner.format(c=body_c, a=body_a)


def main() -> None:
    BIND = os.environ.get("BIND") == "1"
    DEFS = os.environ.get("DEFS") == "1"
    TRS = os.environ.get("TRAIN_SPLIT", "train")
    EVAL_TEST = os.environ.get("EVAL_TEST") == "1"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = sys.argv[1]
    seed = int(sys.argv[2])
    EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else (55 if BIND else 20)
    WARM_EP = int(os.environ.get("BIND_WARM_EP", "6")) if BIND else 0
    CLEAN_EP = int(os.environ.get("BIND_CLEAN_EP", "20")) if BIND else 0
    FLAT_EP = int(os.environ.get("BIND_FLAT_EP", "35")) if BIND else 0
    out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path("runs") / (f"p3_lang_bind_v6_s{seed}" if BIND else f"p3_lang_{TRS}_s{seed}")

    set_seed(seed)
    tc = TrainConfigV2()
    pl = torch.load(ck, map_location=dev, weights_only=False)
    pm = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev)
    pm.load_state_dict(pl["model_state"])
    pm.eval()
    for p in pm.parameters():
        p.requires_grad_(False)
    wp = pm.world_predictor

    if BIND:
        vocab = build_char_vocab(extra=(DEF_TEMPLATE.format(new="", known=""), FAKE_CHARS), split="train")
    elif DEFS:
        vocab = build_char_vocab(extra=(DEF_TEMPLATE.format(new="", known=""), FAKE_CHARS))
    else:
        vocab = build_char_vocab()
    vocab_idx = {ch: i for i, ch in enumerate(vocab)}

    MAXL = int(os.environ.get("MAX_LEN", "512" if BIND else ("256" if DEFS else "96")))
    ENC_LAYERS = int(os.environ.get("ENC_LAYERS", "4" if BIND else "3"))
    ENC_DIM = int(os.environ.get("ENC_DIM", "128"))
    FACT = os.environ.get("FACTORIZED", "1") == "1"
    BS = int(os.environ.get("BATCH_SIZE", "32" if BIND else "64"))
    USE_CHAR_EQ = BIND or (os.environ.get("CHAR_EQ") == "1")

    sent_cache = {split: {} for split in ("train", "heldout", "all", "pair_train", "pair_heldout")}

    def sents(r: int, split: str) -> list[str]:
        if r not in sent_cache[split]:
            sent_cache[split][r] = rule_sentences(r, split)
        return sent_cache[split][r]

    def load(name: str) -> dict[str, torch.Tensor]:
        d = torch.load(f"data_graph/full/{name}.pt", weights_only=True)
        i = (d["meta_label"] == 0).nonzero(as_tuple=True)[0] if "comp" not in name else torch.arange(len(d["meta_label"]))
        return {k: v[i] for k, v in d.items()}

    tr, va, co = load("train"), load("val"), load("test_comp_ood")

    @torch.no_grad()
    def teacher(d: dict[str, torch.Tensor]) -> tuple[torch.Tensor, float]:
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
    _, ref_va = teacher(va)
    _, ref_co = teacher(co)

    enc = SentenceToHypothesis(
        len(vocab),
        d_model=pm.d_model,
        d_text=ENC_DIM,
        n_layers=ENC_LAYERS,
        max_len=MAXL,
        factorized=FACT,
        use_char_eq=USE_CHAR_EQ,
    ).to(dev)
    base_lr = float(os.environ.get("LR", "8e-4" if BIND else "5e-4"))
    eta_min = 3e-5
    opt = torch.optim.AdamW(enc.parameters(), lr=base_lr, weight_decay=0.01)

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx + 1 < FLAT_EP or EPOCHS <= FLAT_EP:
            return 1.0
        progress = min(1.0, max(0.0, (ep_idx + 1 - FLAT_EP) / max(1, EPOCHS - FLAT_EP)))
        min_ratio = eta_min / base_lr
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda) if BIND else None

    rng = np.random.default_rng(seed)
    id_rules = [int(x) for x in ID_RULE_IDS]

    # Legacy Step 2 / DEFS helpers preserved for compatibility
    FAKE_POOL = [ch for ch in vocab[4:] if ch not in "『』。、（）"]
    FAKE_MODE = os.environ.get("FAKE", "mixed")
    PERTURB_ANY = float(os.environ.get("PERTURB_ANY", "0"))

    def perturb_phrase(known: str) -> str:
        out = []
        for ch in known:
            if ch in KANA_SET and rng.random() < 0.4:
                out.append(FAKE_CHARS[int(rng.integers(0, len(FAKE_CHARS)))])
            elif PERTURB_ANY > 0 and rng.random() < PERTURB_ANY:
                out.append(FAKE_POOL[int(rng.integers(0, len(FAKE_POOL)))])
            else:
                out.append(ch)
            if rng.random() < 0.08:
                out.append("".join(FAKE_CHARS[i] for i in rng.integers(0, len(FAKE_CHARS), rng.integers(1, 4))))
        s = "".join(out)
        return s if s != known else s + FAKE_CHARS[int(rng.integers(0, len(FAKE_CHARS)))]

    def fake_word() -> str:
        if FAKE_MODE == "kana":
            return "".join(FAKE_CHARS[i] for i in rng.integers(0, len(FAKE_CHARS), rng.integers(2, 6)))
        return "".join(FAKE_POOL[i] for i in rng.integers(0, len(FAKE_POOL), rng.integers(3, 15)))

    def def_train_text(r: int) -> str:
        c, a = rule_parts(r, int(rng.integers(0, 2)), int(rng.integers(0, 2)))
        defs = ""
        if rng.random() < 0.5:
            f = perturb_phrase(c) if FAKE_MODE == "perturb" else fake_word()
            defs += DEF_TEMPLATE.format(new=f, known=c)
            c = f
        if rng.random() < 0.5:
            f = perturb_phrase(a) if FAKE_MODE == "perturb" else fake_word()
            defs += DEF_TEMPLATE.format(new=f, known=a)
            a = f
        return defs + JOINERS[int(rng.integers(0, 2))].format(c=c, a=a)

    def batch_ids_legacy(rids: list[int], split: str, eval_rng: np.random.Generator) -> torch.Tensor:
        if split == "def_train":
            return torch.tensor([encode(def_train_text(int(r)), vocab, MAXL) for r in rids], device=dev)
        if split == "heldout_defs":
            return torch.tensor(
                [encode("".join(heldout_with_definitions(int(r), int(eval_rng.integers(0, 2)))), vocab, MAXL)
                 for r in rids],
                device=dev,
            )
        if split == "heldout_wrongdefs":
            out = []
            for r in rids:
                r_o = int(tr["rule_id"][int(eval_rng.integers(0, len(tr["rule_id"])))])
                while r_o == int(r):
                    r_o = int(tr["rule_id"][int(eval_rng.integers(0, len(tr["rule_id"])))])
                d_other, _ = heldout_with_definitions(r_o)
                _, s_txt = heldout_with_definitions(int(r))
                out.append(encode(d_other + s_txt, vocab, MAXL))
            return torch.tensor(out, device=dev)
        return torch.tensor(
            [encode(sents(int(r), split)[int(eval_rng.integers(0, len(sents(int(r), split))))], vocab, MAXL)
             for r in rids],
            device=dev,
        )

    @torch.no_grad()
    def eval_lang_legacy(d: dict[str, torch.Tensor], split: str) -> float:
        enc.eval()
        eval_rng = np.random.default_rng(12345)
        acc = []
        for s in range(0, len(d["rule_id"]), 64):
            idx = torch.arange(s, min(s + 64, len(d["rule_id"])))
            b = _to_device_batch(d, idx, dev)
            h = enc(batch_ids_legacy(d["rule_id"][idx].tolist(), split, eval_rng))
            lg = wp(b["query_x"], b["query_edges"], b["query_mask"], h)
            acc.append(graph_exact_accuracy(predict_graph_from_logits(lg, b["query_mask"]),
                                            b["query_y"], b["query_mask"]).cpu())
        enc.train()
        return float(torch.cat(acc).mean())

    @torch.no_grad()
    def eval_bind_suite(d: dict[str, torch.Tensor]) -> tuple[dict[str, float], int]:
        """Deterministic anti-shortcut evaluation suite using a fresh fixed RNG independent of training."""
        enc.eval()
        erng = np.random.default_rng(12345)
        n_trunc = 0
        modes = (
            "plain",
            "heldout_nodef",
            "heldout_defs",
            "heldout_defs_distractor",
            "known_plus_distractor",
            "defs_distractor_no_body",
            "redef_override",
            "foreign_defs_distractor",
        )
        accs: dict[str, list[torch.Tensor]] = {m: [] for m in modes}
        swap_accs: list[torch.Tensor] = []

        def pick_other_rule(r_curr: int) -> int:
            rd = id_rules[int(erng.integers(0, len(id_rules)))]
            while rd == r_curr:
                rd = id_rules[int(erng.integers(0, len(id_rules)))]
            return rd

        for s in range(0, len(d["rule_id"]), 64):
            idx = torch.arange(s, min(s + 64, len(d["rule_id"])))
            b = _to_device_batch(d, idx, dev)
            rids = [int(x) for x in d["rule_id"][idx].tolist()]

            batch_pairs: dict[str, list[tuple[str, str]]] = {m: [] for m in modes}
            swap_p1: list[tuple[str, str]] = []
            swap_p2: list[tuple[str, str]] = []
            swap_y2 = []

            for j, r in enumerate(rids):
                kc, ka = rule_parts(r, int(erng.integers(0, 2)), int(erng.integers(0, 2)))
                hc, ha = rule_parts(r, HELDOUT_COND_INDEX, HELDOUT_ACT_INDEX)
                jnr = JOINERS[int(erng.integers(0, 2))]

                # 2 non-colliding distractor definitions built from real heldout -> known phrasings of unrelated ID rules
                kc0, ka0 = rule_parts(r, 0, 0)
                r_d1 = pick_other_rule(r)
                while (
                    rule_parts(r_d1, HELDOUT_COND_INDEX, HELDOUT_ACT_INDEX)[0] == hc
                    or rule_parts(r_d1, 0, 0)[0] == kc0
                ):
                    r_d1 = pick_other_rule(r)
                r_d2 = pick_other_rule(r)
                while (
                    r_d2 == r_d1
                    or rule_parts(r_d2, HELDOUT_COND_INDEX, HELDOUT_ACT_INDEX)[1] == ha
                    or rule_parts(r_d2, 0, 0)[1] == ka0
                ):
                    r_d2 = pick_other_rule(r)
                dist_defs = [
                    DEF_TEMPLATE.format(
                        new=rule_parts(r_d1, HELDOUT_COND_INDEX, HELDOUT_ACT_INDEX)[0],
                        known=rule_parts(r_d1, 0, 0)[0],
                    ),
                    DEF_TEMPLATE.format(
                        new=rule_parts(r_d2, HELDOUT_COND_INDEX, HELDOUT_ACT_INDEX)[1],
                        known=rule_parts(r_d2, 0, 0)[1],
                    ),
                ]
                corr_defs = [
                    DEF_TEMPLATE.format(new=hc, known=kc0),
                    DEF_TEMPLATE.format(new=ha, known=ka0),
                ]
                all_defs = corr_defs + dist_defs
                erng.shuffle(all_defs)

                batch_pairs["plain"].append(("", jnr.format(c=kc, a=ka)))
                batch_pairs["heldout_nodef"].append(("", JOINERS[0].format(c=hc, a=ha)))
                batch_pairs["heldout_defs"].append(("".join(corr_defs), jnr.format(c=hc, a=ha)))
                batch_pairs["heldout_defs_distractor"].append(("".join(all_defs), jnr.format(c=hc, a=ha)))
                dist_only = list(dist_defs)
                erng.shuffle(dist_only)
                batch_pairs["known_plus_distractor"].append(("".join(dist_only), jnr.format(c=kc, a=ka)))
                batch_pairs["defs_distractor_no_body"].append(("".join(all_defs), ""))

                # Redefinition override: take another rule's real heldout phrasing and redefine both slots to mean r
                r_src = pick_other_rule(r)
                hc_src, ha_src = rule_parts(r_src, HELDOUT_COND_INDEX, HELDOUT_ACT_INDEX)
                while hc_src == hc or ha_src == ha:
                    r_src = pick_other_rule(r)
                    hc_src, ha_src = rule_parts(r_src, HELDOUT_COND_INDEX, HELDOUT_ACT_INDEX)
                r_dr = pick_other_rule(r)
                while (
                    rule_parts(r_dr, HELDOUT_COND_INDEX, HELDOUT_ACT_INDEX)[0] in (hc, hc_src)
                    or rule_parts(r_dr, 0, 0)[0] == kc0
                ):
                    r_dr = pick_other_rule(r)
                redef_list = [
                    DEF_TEMPLATE.format(new=hc_src, known=kc0),
                    DEF_TEMPLATE.format(new=ha_src, known=ka0),
                    DEF_TEMPLATE.format(
                        new=rule_parts(r_dr, HELDOUT_COND_INDEX, HELDOUT_ACT_INDEX)[0],
                        known=rule_parts(r_dr, 0, 0)[0],
                    ),
                ]
                erng.shuffle(redef_list)
                batch_pairs["redef_override"].append(("".join(redef_list), jnr.format(c=hc_src, a=ha_src)))

                # Foreign-script zero-shot transfer (Greek letters + distractors)
                fc_g = _rand_word(erng, GREEK_CHARS, 4, 8)
                fa_g = _rand_word(erng, GREEK_CHARS, 4, 8)
                fd1_g = _rand_word(erng, GREEK_CHARS, 4, 8)
                fd2_g = _rand_word(erng, GREEK_CHARS, 4, 8)
                g_defs = [
                    DEF_TEMPLATE.format(new=fc_g, known=rule_parts(r, 0, 0)[0]),
                    DEF_TEMPLATE.format(new=fa_g, known=rule_parts(r, 0, 0)[1]),
                    DEF_TEMPLATE.format(new=fd1_g, known=rule_parts(r_d1, 0, 0)[0]),
                    DEF_TEMPLATE.format(new=fd2_g, known=rule_parts(r_d2, 0, 0)[1]),
                ]
                erng.shuffle(g_defs)
                batch_pairs["foreign_defs_distractor"].append(("".join(g_defs), jnr.format(c=fc_g, a=fa_g)))

                # Swap-both: fixed 4-definition block D for r and r2, test body(r) and body(r2) on the same query graph
                r2 = pick_other_rule(r)
                while rule_parts(r2, 0, 0)[0] == rule_parts(r, 0, 0)[0]:
                    r2 = pick_other_rule(r)
                x1, u1 = _rand_word(erng, PUA_CHARS, 4, 7), _rand_word(erng, PUA_CHARS, 4, 7)
                y1, v1 = _rand_word(erng, PUA_CHARS, 4, 7), _rand_word(erng, PUA_CHARS, 4, 7)
                sw_defs = [
                    DEF_TEMPLATE.format(new=x1, known=rule_parts(r, 0, 0)[0]),
                    DEF_TEMPLATE.format(new=u1, known=rule_parts(r, 0, 0)[1]),
                    DEF_TEMPLATE.format(new=y1, known=rule_parts(r2, 0, 0)[0]),
                    DEF_TEMPLATE.format(new=v1, known=rule_parts(r2, 0, 0)[1]),
                ]
                erng.shuffle(sw_defs)
                prefix = "".join(sw_defs)
                swap_p1.append((prefix, JOINERS[0].format(c=x1, a=u1)))
                swap_p2.append((prefix, JOINERS[0].format(c=y1, a=v1)))
                qx_j = b["query_x"][j].cpu().numpy()
                qe_j = b["query_edges"][j].cpu().numpy()
                qm_j = b["query_mask"][j].cpu().numpy().astype(bool)
                swap_y2.append(torch.from_numpy(apply_known_rule(r2, qx_j, qe_j, qm_j)))

            for m in modes:
                ids, codes, segs, nt = _encode_pair_batch(batch_pairs[m], vocab_idx, MAXL, dev, dynamic_pad=True)
                n_trunc += nt
                lg = wp(b["query_x"], b["query_edges"], b["query_mask"], enc(ids, codes, segs))
                accs[m].append(graph_exact_accuracy(
                    predict_graph_from_logits(lg, b["query_mask"]), b["query_y"], b["query_mask"]
                ).cpu())

            ids1, cds1, seg1, nt1 = _encode_pair_batch(swap_p1, vocab_idx, MAXL, dev, dynamic_pad=True)
            ids2, cds2, seg2, nt2 = _encode_pair_batch(swap_p2, vocab_idx, MAXL, dev, dynamic_pad=True)
            n_trunc += nt1 + nt2
            lg1 = wp(b["query_x"], b["query_edges"], b["query_mask"], enc(ids1, cds1, seg1))
            lg2 = wp(b["query_x"], b["query_edges"], b["query_mask"], enc(ids2, cds2, seg2))
            ok1 = graph_exact_accuracy(predict_graph_from_logits(lg1, b["query_mask"]), b["query_y"], b["query_mask"])
            y2_t = torch.stack(swap_y2).to(dev)
            ok2 = graph_exact_accuracy(predict_graph_from_logits(lg2, b["query_mask"]), y2_t, b["query_mask"])
            swap_accs.append(((ok1 > 0.5) & (ok2 > 0.5)).float().cpu())

        enc.train()
        out = {m: float(torch.cat(accs[m]).mean()) for m in modes}
        out["swap_both"] = float(torch.cat(swap_accs).mean())
        return out, n_trunc

    t0 = time.time()
    N = len(tr["rule_id"])
    hist = []
    best_score = -1.0
    total_trunc = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_ckpt = os.environ.get("EVAL_CKPT")
    resume_ckpt = os.environ.get("RESUME_CKPT")
    if resume_ckpt and not eval_ckpt:
        r_pl = torch.load(resume_ckpt, map_location=dev, weights_only=False)
        enc.load_state_dict(r_pl["state"])
    if eval_ckpt:
        EPOCHS = 0

    for ep in range(1, EPOCHS + 1):
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        stage = "plain" if ep <= WARM_EP else ("clean" if ep <= CLEAN_EP else "hard")
        lr_cur = opt.param_groups[0]["lr"]
        perm = torch.randperm(N)
        tot = 0.0
        n_steps = 0
        for s in range(0, N, BS):
            idx = perm[s:s + BS]
            b = _to_device_batch(tr, idx, dev)
            if BIND:
                pairs = [
                    _bind_train_pair(int(r), id_rules, rng, stage=stage)
                    for r in tr["rule_id"][idx].tolist()
                ]
                ids, codes, segs, nt = _encode_pair_batch(pairs, vocab_idx, MAXL, dev, dynamic_pad=True)
                total_trunc += nt
                h = enc(ids, codes, segs)
            else:
                ids = batch_ids_legacy(tr["rule_id"][idx].tolist(), "def_train" if DEFS else TRS, rng)
                h = enc(ids)
            lg = wp(b["query_x"], b["query_edges"], b["query_mask"], h)
            lq = graph_ce_loss(lg, b["query_y"], b["query_x"], b["query_mask"],
                               change_weight=tc.change_weight, unchg_weight=tc.unchg_weight)
            z_b = z_tr[idx].to(dev)
            if BIND and FACT:
                d_half = h.shape[-1] // 2
                la = (
                    0.5 * (1 - F.cosine_similarity(h[:, :d_half], z_b[:, :d_half], dim=-1)).mean()
                    + 0.5 * (1 - F.cosine_similarity(h[:, d_half:], z_b[:, d_half:], dim=-1)).mean()
                    + 0.5 * (1 - F.cosine_similarity(h, z_b, dim=-1)).mean()
                )
            else:
                la = (1 - F.cosine_similarity(h, z_b, dim=-1)).mean()
            loss = lq + la
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            n_steps += 1
        if sched is not None:
            sched.step()

        if (BIND and ep in (WARM_EP, CLEAN_EP)) or ep % 5 == 0 or ep == EPOCHS:
            if BIND:
                vm, eval_nt = eval_bind_suite(va)
                total_trunc += eval_nt
                score = 0.25 * (vm["plain"] + vm["heldout_defs_distractor"] + vm["swap_both"] + vm["redef_override"])
                peak_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 3) if dev.type == "cuda" else 0.0
                r = {
                    "ep": ep,
                    "stage": stage,
                    "lr": round(lr_cur, 6),
                    "loss": round(tot / max(1, n_steps), 4),
                    "score": round(score, 4),
                    "peak_vram_gb": peak_gb,
                    **{f"val_{k}": round(v, 4) for k, v in vm.items()},
                }
                hist.append(r)
                print(json.dumps(r, ensure_ascii=False), flush=True)
                if (ep > WARM_EP or WARM_EP == 0) and score > best_score:
                    best_score = score
                    atomic_save_checkpoint({
                        "vocab": vocab,
                        "state": enc.state_dict(),
                        "teacher": ck,
                        "train_split": "train",
                        "vocab_split": "train",
                        "max_len": MAXL,
                        "defs": True,
                        "bind": True,
                        "bind_v2": True,
                        "bind_v3": True,
                        "bind_v4": True,
                        "bind_v5": True,
                        "bind_v6": True,
                        "bind_clean_ep": CLEAN_EP,
                        "bind_flat_ep": FLAT_EP,
                        "lr": base_lr,
                        "use_seg": True,
                        "use_char_eq": USE_CHAR_EQ,
                        "factorized": FACT,
                        "enc_layers": ENC_LAYERS,
                        "enc_dim": ENC_DIM,
                        "seed": seed,
                        "epoch": ep,
                        "val_metrics": vm,
                    }, out_dir / "best.pt")
            else:
                r = {
                    "ep": ep,
                    "loss": round(tot / max(1, n_steps), 4),
                    "val_train_phr": eval_lang_legacy(va, TRS),
                    "val_heldout_words": eval_lang_legacy(va, "heldout"),
                    "val_heldout_pairs": eval_lang_legacy(va, "pair_heldout"),
                }
                if DEFS:
                    r.update({
                        "val_heldout_words_with_defs": eval_lang_legacy(va, "heldout_defs"),
                        "val_heldout_words_wrong_defs": eval_lang_legacy(va, "heldout_wrongdefs"),
                    })
                hist.append(r)
                print(r, flush=True)

    meta = {
        "seed": seed,
        "teacher": ck,
        "factorized": FACT,
        "use_char_eq": USE_CHAR_EQ,
        "defs": DEFS or BIND,
        "bind": BIND,
        "bind_v2": BIND,
        "bind_v3": BIND,
        "bind_v4": BIND,
        "bind_v5": BIND,
        "bind_v6": BIND,
        "use_seg": BIND,
        "bind_warm_ep": WARM_EP,
        "bind_clean_ep": CLEAN_EP,
        "bind_flat_ep": FLAT_EP,
        "lr": base_lr,
        "vocab_split": "train" if BIND else "all",
        "train_split": "train" if (DEFS or BIND) else TRS,
        "max_len": MAXL,
        "enc_layers": ENC_LAYERS,
        "enc_dim": ENC_DIM,
        "epochs": EPOCHS,
        "batch_size": BS,
        "truncation_count": total_trunc,
        "ref_val_from_examples": ref_va,
        "ref_comp_from_examples": ref_co,
        "params": sum(p.numel() for p in enc.parameters()),
        "sec": round(time.time() - t0, 1),
    }
    if BIND:
        if not eval_ckpt:
            ckpt_last = {
                "vocab": vocab,
                "state": enc.state_dict(),
                "teacher": ck,
                "train_split": "train",
                "vocab_split": "train",
                "max_len": MAXL,
                "defs": True,
                "bind": True,
                "bind_v2": True,
                "bind_v3": True,
                "bind_v4": True,
                "bind_v5": True,
                "bind_v6": True,
                "bind_clean_ep": CLEAN_EP,
                "bind_flat_ep": FLAT_EP,
                "lr": base_lr,
                "use_seg": True,
                "use_char_eq": USE_CHAR_EQ,
                "factorized": FACT,
                "enc_layers": ENC_LAYERS,
                "enc_dim": ENC_DIM,
                "seed": seed,
                "epoch": EPOCHS,
            }
            atomic_save_checkpoint(ckpt_last, out_dir / "last.pt")
            atomic_save_checkpoint(ckpt_last, out_dir / "lang_enc.pt")
        # Reload best.pt for final reporting (val, and test only if EVAL_TEST=1)
        best_pl = torch.load(eval_ckpt if eval_ckpt else (out_dir / "best.pt"), map_location=dev, weights_only=False)
        enc.load_state_dict(best_pl["state"])
        val_best, val_nt = eval_bind_suite(va)
        total_trunc += val_nt
        res = {**meta, "hist": hist, "best_epoch": best_pl.get("epoch"), "val_best": val_best, "truncation_count": total_trunc}
        if EVAL_TEST:
            ti = load("test_id")
            test_id_res, nt_ti = eval_bind_suite(ti)
            comp_res, nt_co = eval_bind_suite(co)
            res["test_id"] = test_id_res
            res["test_comp_ood"] = comp_res
            res["truncation_count"] = total_trunc + nt_ti + nt_co
    else:
        res = {
            **meta,
            "hist": hist,
            **({"comp_ood_heldout_words_with_defs": eval_lang_legacy(co, "heldout_defs")} if DEFS else {}),
            "comp_ood_train_phr": eval_lang_legacy(co, TRS),
            "comp_ood_heldout_words": eval_lang_legacy(co, "heldout"),
            "comp_ood_heldout_pairs": eval_lang_legacy(co, "pair_heldout"),
        }
        atomic_save_checkpoint({
            "vocab": vocab,
            "state": enc.state_dict(),
            "teacher": ck,
            "train_split": TRS,
            "max_len": MAXL,
            "defs": DEFS,
            "factorized": FACT,
            "use_char_eq": USE_CHAR_EQ,
            "enc_layers": ENC_LAYERS,
            "enc_dim": ENC_DIM,
            "seed": seed,
        }, out_dir / "lang_enc.pt")

    print(json.dumps(res, ensure_ascii=False), flush=True)
    out_json = out_dir / ("eval_test.json" if eval_ckpt else "result.json")
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out_dir)


if __name__ == "__main__":
    main()
