"""Stage 3: Surprise-Gated 3-Layer LTM, Multilingual ConceptJEPA Alias Unification & Confidence Calibration."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.eval_human_thought_stage0 import compute_calibration_metrics  # noqa: E402
from models.protomind_core import LAYER_EPISODIC, LAYER_KNOWLEDGE, LAYER_PERSONALITY, STATE_DERIVED, STATE_KNOWN, STATE_UNKNOWN, ClaimRecord  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402
from scripts.train_neural_extractor import HOLDOUT_FORBIDDEN  # noqa: E402

BILINGUAL_CONCEPT_PAIRS_TRAIN: list[tuple[str, str]] = [
    ("水", "water"), ("山", "mountain"), ("鳥", "bird"), ("魚", "fish"),
    ("鉄", "iron"), ("銅", "copper"), ("竹", "bamboo"), ("クジラ", "whale"), ("ワシ", "eagle"),
    ("イルカ", "dolphin"), ("サケ", "salmon"), ("コウモリ", "bat"), ("カエル", "frog"), ("キツネ", "fox"),
    ("フクロウ", "owl"), ("モグラ", "mole"), ("カメ", "turtle"), ("太陽", "sun"), ("月", "moon"),
    ("海", "ocean"), ("火", "fire"), ("風", "wind"), ("雨", "rain"),
    ("whales", "whale"), ("birds", "bird"), ("rivers", "river"), ("trees", "tree"),
]

# Validation split used ONLY for choosing an operating threshold (disjoint from UNSEEN_ALIAS_*)
BILINGUAL_CONCEPT_PAIRS_DEV: list[tuple[str, str]] = [
    ("谷", "valley"), ("島", "island"), ("雲", "cloud"), ("影", "shadow"),
]
BILINGUAL_CONCEPT_NEG_DEV: list[tuple[str, str]] = [
    ("谷", "island"), ("雲", "shadow"), ("山", "fire"), ("雨", "iron"),
]

# Strictly UNSEEN alias test pairs (includes `"りんご"` <-> `"apple"`!)
UNSEEN_ALIAS_POS_PAIRS: list[tuple[str, str]] = [
    ("りんご", "apple"), ("森", "forest"), ("雪", "snow"), ("川", "river"),
    ("星", "star"), ("石", "stone"), ("花", "flower"), ("本", "book"),
]
UNSEEN_ALIAS_NEG_PAIRS: list[tuple[str, str]] = [
    ("model name", "official model name"), ("正体", "目標"), ("太陽", "moon"), ("火", "water"),
    ("りんご", "stone"), ("山", "fish"), ("鳥", "river"), ("風", "star"),
]


def _check_pairs_holdout_clean(pairs: list[tuple[str, str]]) -> None:
    for a, b in pairs:
        la, lb = a.lower(), b.lower()
        for fw in HOLDOUT_FORBIDDEN:
            assert fw not in la and fw not in lb, f"Holdout leak ({fw!r}) in bilingual pair: {(a, b)}"


@torch.no_grad()
def _encode_pair_hidden(texts: list[str], vocab: Any, lm: torch.nn.Module, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pad_id = int(getattr(vocab, "stoi", {}).get("<pad>", 0))
    id_lists = [vocab.encode(t)[:32] or [pad_id] for t in texts]
    L = max(len(c) for c in id_lists)
    x = torch.full((len(texts), L), pad_id, dtype=torch.long, device=dev)
    m = torch.zeros((len(texts), L), dtype=torch.bool, device=dev)
    for i, c in enumerate(id_lists):
        x[i, : len(c)] = torch.tensor(c, dtype=torch.long, device=dev)
        m[i, : len(c)] = True
    return lm.encode_hidden(x).float(), m


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: Multilingual Alias Unification, Surprise Gate & Calibration.")
    ap.add_argument("--init-from", default="runs/stage6_pm_v7_0_s2")
    ap.add_argument("--out", default="runs/stage6_pm_v7_0_s3")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _check_pairs_holdout_clean(
        BILINGUAL_CONCEPT_PAIRS_TRAIN
        + BILINGUAL_CONCEPT_PAIRS_DEV
        + UNSEEN_ALIAS_POS_PAIRS
        + UNSEEN_ALIAS_NEG_PAIRS
    )

    init_dir = ROOT / args.init_from
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in init_dir.iterdir():
        dst = out_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    agent = UnifiedProtoMindChat.load(init_dir, device=dev)
    assert agent.concept_jepa is not None, "Stage 3 requires Stage 1 ConceptJEPA checkpoint."
    if agent.neural_extractor is not None:
        agent.extractor_mode = "hybrid"

    jepa = agent.concept_jepa
    h_tr_ja, m_tr_ja = _encode_pair_hidden([a for a, _ in BILINGUAL_CONCEPT_PAIRS_TRAIN], agent.vocab, agent.lm, dev)
    h_tr_en, m_tr_en = _encode_pair_hidden([b for _, b in BILINGUAL_CONCEPT_PAIRS_TRAIN], agent.vocab, agent.lm, dev)
    h_dv_ja, m_dv_ja = _encode_pair_hidden([a for a, _ in BILINGUAL_CONCEPT_PAIRS_DEV], agent.vocab, agent.lm, dev)
    h_dv_en, m_dv_en = _encode_pair_hidden([b for _, b in BILINGUAL_CONCEPT_PAIRS_DEV], agent.vocab, agent.lm, dev)

    with torch.no_grad():
        pre_dev_sims = F.cosine_similarity(
            jepa.encode_online(h_dv_ja, m_dv_ja),
            jepa.encode_online(h_dv_en, m_dv_en),
            dim=-1,
        ).mean().item()

    for p in jepa.online_encoder.parameters():
        p.requires_grad_(True)
    for p in jepa.predictor.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW([p for p in jepa.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-3)

    for ep in range(1, args.epochs + 1):
        jepa.train()
        z_a = jepa.encode_online(h_tr_ja, m_tr_ja)
        z_b = jepa.encode_online(h_tr_en, m_tr_en)
        scale = jepa.logit_scale.exp().clamp(1.0, 50.0)
        logits = (z_a @ z_b.T) * scale
        labels = torch.arange(logits.size(0), device=dev)
        sym_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        cos_align = (1.0 - (z_a * z_b).sum(dim=-1)).mean()
        loss_j, _ = jepa.jepa_loss(h_tr_ja, m_tr_ja, h_tr_en, m_tr_en)
        loss = sym_nce + 0.5 * cos_align + 0.3 * loss_j
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
        opt.step()
        jepa.update_ema(0.95)

    jepa.eval()
    with torch.no_grad():
        post_dev_sims = F.cosine_similarity(
            jepa.encode_online(h_dv_ja, m_dv_ja),
            jepa.encode_online(h_dv_en, m_dv_en),
            dim=-1,
        )
        post_dev_mean = float(post_dev_sims.mean().item())
        z_tr_a = jepa.encode_online(h_tr_ja, m_tr_ja)
        z_tr_b = jepa.encode_online(h_tr_en, m_tr_en)
        train_alias_top1 = float(((z_tr_a @ z_tr_b.T).argmax(-1) == torch.arange(len(BILINGUAL_CONCEPT_PAIRS_TRAIN), device=dev)).float().mean().item())

        # Unseen positive/negative pair evaluation & threshold sweep (never tuning on `"apple"`)
        dev_pos_sims = [
            float(jepa.cosine_similarity_texts(a, b, agent.vocab, agent.lm, dev))
            for a, b in BILINGUAL_CONCEPT_PAIRS_DEV
        ]
        dev_neg_sims = [
            float(jepa.cosine_similarity_texts(a, b, agent.vocab, agent.lm, dev))
            for a, b in BILINGUAL_CONCEPT_NEG_DEV
        ]
        unseen_pos_detail = [
            {"a": a, "b": b, "cos": round(float(jepa.cosine_similarity_texts(a, b, agent.vocab, agent.lm, dev)), 4)}
            for a, b in UNSEEN_ALIAS_POS_PAIRS
        ]
        unseen_neg_detail = [
            {"a": a, "b": b, "cos": round(float(jepa.cosine_similarity_texts(a, b, agent.vocab, agent.lm, dev)), 4)}
            for a, b in UNSEEN_ALIAS_NEG_PAIRS
        ]
        cand_thresholds = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
        threshold_sweep: list[dict[str, Any]] = []
        best_val_thresh = 0.80
        best_val_j = -1.0
        for th in cand_thresholds:
            dv_tpr = sum(1 for s in dev_pos_sims if s >= th) / float(len(dev_pos_sims))
            dv_fpr = sum(1 for s in dev_neg_sims if s >= th) / float(len(dev_neg_sims))
            if (dv_tpr - dv_fpr) > best_val_j:
                best_val_j = dv_tpr - dv_fpr
                best_val_thresh = th
            u_tpr = sum(1 for r in unseen_pos_detail if r["cos"] >= th) / float(len(unseen_pos_detail))
            u_fpr = sum(1 for r in unseen_neg_detail if r["cos"] >= th) / float(len(unseen_neg_detail))
            threshold_sweep.append({
                "threshold": th,
                "unseen_tpr": round(u_tpr, 4),
                "unseen_fpr": round(u_fpr, 4),
                "dev_youden_j": round(dv_tpr - dv_fpr, 4),
            })

    # Live multilingual alias unification smoke verification on UNSEEN `"apple"` <-> `"りんご"` (at fixed threshold=0.80)
    agent.reset_conversation(clear_memory=True)
    agent.read_document("Apples are sweet.", doc_id="en_fruit", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
    agent.read_document("An apple is sweet.", doc_id="en_fruit_sg", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
    agent.read_document("りんごは赤いです。", doc_id="ja_fruit", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
    agent.core.registry.get_or_create_concept("apple")
    agent.core.registry.get_or_create_concept("りんご")
    merged_aliases = agent.unify_multilingual_aliases(threshold=0.80)
    s2c = agent.core.registry.surface_to_concept
    ringo_cid = s2c.get("りんご")
    unified_apple_ringo = ringo_cid is not None and (
        s2c.get("apple") == ringo_cid or s2c.get("apples") == ringo_cid
    )

    # Fit regularized scalar Platt calibration strictly on independent epistemic validity (decoupled from Stage 0 surface grader)
    from scripts.train_intrinsic_development import INTRINSIC_DEV_SCENARIOS, INTRINSIC_TRAIN_SCENARIOS

    def _collect_epistemic_cal_pts(scenarios: list[dict[str, Any]]) -> list[tuple[float, bool]]:
        pts: list[tuple[float, bool]] = []
        absent_probes = {
            "ja": "この動物の正確な体重は何キログラムですか？",
            "en": "What is this animal's exact average lifespan in years?",
        }
        for sc in scenarios:
            agent.reset_conversation(clear_memory=True)
            for idx_p, para in enumerate(sc["premises"]):
                agent.read_document(para, doc_id=f"cal_{sc['id']}_{idx_p}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
            fact_q = sc["premises"][0].split(".")[0].split("。")[0] + ("ですか？" if sc["lang"] == "ja" else "?")
            _, tb_f = agent.respond(fact_q, n_candidates=1, temperature=0.0, max_new_tokens=24)
            st_f = int(tb_f.epistemic_state)
            raw_f = max(0.05, min(0.99, float(tb_f.provenance_trace[0]))) if st_f in (STATE_KNOWN, STATE_DERIVED) else 0.15
            pts.append((raw_f, st_f in (STATE_KNOWN, STATE_DERIVED)))

            _, tb_q = agent.respond(sc["why_prompt"], n_candidates=1, temperature=0.0, max_new_tokens=24)
            st_q = int(tb_q.epistemic_state)
            raw_q = max(0.05, min(0.99, float(tb_q.provenance_trace[0]))) if st_q in (STATE_KNOWN, STATE_DERIVED) else 0.15
            pts.append((raw_q, st_q == STATE_DERIVED))

            _, tb_abs = agent.respond(absent_probes[sc["lang"]], n_candidates=1, temperature=0.0, max_new_tokens=24)
            st_a = int(tb_abs.epistemic_state)
            raw_a = max(0.05, min(0.99, float(tb_abs.provenance_trace[0]))) if st_a in (STATE_KNOWN, STATE_DERIVED) else 0.15
            pts.append((raw_a, st_a == STATE_UNKNOWN))
        return pts

    calib_pts = _collect_epistemic_cal_pts(INTRINSIC_TRAIN_SCENARIOS)
    dev_calib_pts = _collect_epistemic_cal_pts(INTRINSIC_DEV_SCENARIOS)

    pre_cal = compute_calibration_metrics(dev_calib_pts)
    mc = agent.metacog
    temp_p = mc.conf_temperature
    bias_p = mc.conf_bias
    temp_p.requires_grad_(True)
    bias_p.requires_grad_(True)
    cal_opt = torch.optim.Adam([temp_p, bias_p], lr=0.05)
    for _ in range(120):
        logits_c = torch.tensor(
            [math.log(max(1e-4, min(1 - 1e-4, p)) / (1.0 - max(1e-4, min(1 - 1e-4, p)))) for p, _ in calib_pts],
            dtype=torch.float32,
            device=dev,
        )
        ys_c = torch.tensor([1.0 if y else 0.0 for _, y in calib_pts], dtype=torch.float32, device=dev)
        scaled = logits_c / temp_p.clamp_min(0.25) + bias_p
        loss_c = F.binary_cross_entropy_with_logits(scaled, ys_c) + 0.05 * ((temp_p - 1.0) ** 2 + bias_p ** 2)
        cal_opt.zero_grad()
        loss_c.backward()
        cal_opt.step()
        with torch.no_grad():
            temp_p.data.clamp_(0.5, 4.0)
            bias_p.data.clamp_(-2.0, 2.0)
    post_cal = compute_calibration_metrics([(mc.calibrate_confidence(p), y) for p, y in dev_calib_pts])
    # Retain neutral calibration (T=1.0, b=0.0) if fitting on train epistemic probes degraded disjoint dev Brier
    if float(post_cal["brier"]) > float(pre_cal["brier"]):
        with torch.no_grad():
            temp_p.data.fill_(1.0)
            bias_p.data.zero_()
        post_cal = compute_calibration_metrics([(mc.calibrate_confidence(p), y) for p, y in dev_calib_pts])

    # Surprise-gated 3-layer LTM promotion demonstration (does NOT save transient demo facts)
    agent.reset_conversation(clear_memory=True)
    for tid in (1, 2):
        cid_demo = agent.core.registry.get_or_create_concept("quasar")
        eid_demo = agent.core.registry.get_or_create_element("bright")
        agent.core.ltm.add_verified_claim(ClaimRecord(
            entity_id=cid_demo, element_id=eid_demo, polarity=1, speaker_id=0, turn_id=tid,
            doc_id="chat", raw_text="Quasars are bright.", memory_layer=LAYER_EPISODIC, surprise_score=3.2,
        ))
    promo_res = agent.core.consolidate_memory(min_confirmations=2, min_surprise=1.5)
    agent.reset_conversation(clear_memory=True)

    torch.save(jepa.state_dict(), out_dir / "concept_jepa.pt")
    torch.save(mc.state_dict(), out_dir / "metacog.pt")
    agent.core.save(out_dir / "core")

    report = {
        "stage": "strategy_x_stage3_unseen_audit",
        "init_from": str(args.init_from),
        "out_dir": str(args.out),
        "holdout_leakage_checked": True,
        "apple_ringo_strictly_unseen": ("りんご", "apple") not in BILINGUAL_CONCEPT_PAIRS_TRAIN and ("りんご", "apples") not in BILINGUAL_CONCEPT_PAIRS_TRAIN,
        "pre_zero_shot_bilingual_cos": round(pre_dev_sims, 4),
        "post_zero_shot_bilingual_cos": round(post_dev_mean, 4),
        "train_alias_top1": round(train_alias_top1, 4),
        "best_dev_threshold": best_val_thresh,
        "unseen_threshold_sweep": threshold_sweep,
        "unseen_pos_detail": unseen_pos_detail,
        "unseen_neg_detail": unseen_neg_detail,
        "live_merged_aliases": merged_aliases,
        "apple_ringo_unified": bool(unified_apple_ringo),
        "pre_calibration": pre_cal,
        "post_calibration": post_cal,
        "conf_temperature": round(float(mc.conf_temperature.item()), 4),
        "conf_bias": round(float(mc.conf_bias.item()), 4),
        "surprise_gated_promotion_check": promo_res,
        "ltm_layers_saved": agent.core.ltm.layer_counts(),
        "sec": round(time.time() - t0, 1),
    }
    (out_dir / "stage3_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE Stage 3:", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
