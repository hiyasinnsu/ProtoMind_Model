"""Stage 2 Trainer: Intrinsic Self-Directed Thought Development (Strategy X v7.0).

Trains ONLY `MetacognitiveController` (`policy_net`, `calibration_net`, `calibration_scale`)
with frozen 563M LM using masked-reason self-checking rewards:
- Zero external judges (DeepSeek) and zero raw self-confidence rewards (no PRISM overconfidence collapse).
- Uses bilingual JA & EN masked-reason encyclopedia passages across strictly disjoint domains
  (asserting zero holdout leakage for penguin/seal/platypus/cactus/kiwi/dodo/ostrich).
- Runs pre/post ablation across `max_steps in (1, 2, 4, 6)` and `policy_ready=(False, True)`
  to measure innate 5-op schema vs learned policy & step-count contributions.
"""

from __future__ import annotations

import argparse
import json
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

from models.conceptual_loop import (  # noqa: E402
    IterativeConceptualEngine,
    ProvenanceTrace,
    TensionVector,
)
from models.intrinsic_learner import (  # noqa: E402
    masked_reason_likelihood_reward,
    run_step_and_innate_ablation,
)
from models.protomind_core import LAYER_KNOWLEDGE, STATE_DERIVED, STATE_KNOWN, ThoughtBox  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402
from scripts.train_neural_extractor import HOLDOUT_FORBIDDEN  # noqa: E402

INTRINSIC_TRAIN_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "whale_ja",
        "lang": "ja",
        "premises": [
            "クジラは哺乳類です。シロナガスクジラはクジラです。シャチはクジラです。",
            "哺乳類は陸を歩けます。クジラは陸を歩けません。クジラは冷たい海で泳ぎます。",
            "冷たい海で泳ぐため、厚い脂肪が増えます。厚い脂肪が増えるため、体が重くなります。体が重いため、陸を歩けません。",
        ],
        "goal_entity": "クジラ",
        "goal_element": "陸を歩け",
        "goal_pol": -1,
        "why_prompt": "クジラは哺乳類なのに、なぜ陸を歩けないと思いますか？",
        "masked_reason": "推測ですが、冷たい海で泳ぐために厚い脂肪が増えて体が重くなったため、陸を歩けないのだと思います。",
    },
    {
        "id": "whale_en",
        "lang": "en",
        "premises": [
            "Whales are mammals. Blue whales are whales.",
            "Mammals walk on land. Whales cannot walk on land. Whales swim in cold oceans.",
            "Because swimming in cold oceans builds thick blubber, thick blubber makes heavy bodies. Because bodies are heavy, whales cannot walk on land.",
        ],
        "goal_entity": "whales",
        "goal_element": "walk on land",
        "goal_pol": -1,
        "why_prompt": "Whales are mammals, yet they cannot walk on land. Why do you think that is?",
        "masked_reason": "I would guess that adapting to cold oceans built thick blubber and a heavy body, which prevents walking on land.",
    },
    {
        "id": "mole_ja",
        "lang": "ja",
        "premises": [
            "モグラは哺乳類です。アズマモグラはモグラです。",
            "哺乳類は遠くがよく見えます。モグラは目がよく見えません。モグラは暗い土の中で暮らします。",
            "暗い土の中で暮らすため、前足と触覚に力を集中します。前足と触覚に集中するため、視覚が退化します。視覚が退化するため、目がよく見えません。",
        ],
        "goal_entity": "モグラ",
        "goal_element": "目がよく見え",
        "goal_pol": -1,
        "why_prompt": "モグラは哺乳類ですが、目がよく見えません。なぜだと思いますか？",
        "masked_reason": "暗い土の中で暮らすため触覚や前足にエネルギーを集中し、視覚が退化して目がよく見えなくなったと考えられます。",
    },
    {
        "id": "mole_en",
        "lang": "en",
        "premises": [
            "Moles are mammals. Eastern moles are moles.",
            "Mammals see well. Moles cannot see sharply. Moles live underground in darkness.",
            "Because living underground in darkness focuses on touch and large forepaws, eyesight becomes weak. Weak eyesight prevents sharp vision.",
        ],
        "goal_entity": "moles",
        "goal_element": "see sharply",
        "goal_pol": -1,
        "why_prompt": "Moles are mammals, yet they cannot see sharply. Why do you think that is?",
        "masked_reason": "Probably living underground in darkness favored large forepaws and touch while letting eyesight weaken.",
    },
    {
        "id": "turtle_ja",
        "lang": "ja",
        "premises": [
            "カメは爬虫類です。ウミガメはカメです。",
            "多くの爬虫類は素早く動けます。カメは動くのがゆっくりです。カメは硬い甲羅を背負います。",
            "外敵から守るため、硬い甲羅を背負います。硬い甲羅を背負うため、体が重くなります。体が重いため、動くのがゆっくりです。",
        ],
        "goal_entity": "カメ",
        "goal_element": "動くのがゆっくり",
        "goal_pol": 1,
        "why_prompt": "カメはなぜ動くのがゆっくりなのだと思いますか？",
        "masked_reason": "外敵から身を守るために硬い甲羅を背負っていて体が重くなるため、動くのがゆっくりになると推測します。",
    },
    {
        "id": "owl_en",
        "lang": "en",
        "premises": [
            "Owls are birds. Barn owls are owls.",
            "Many birds make loud wing noise. Owls fly silently. Owls hunt at night.",
            "Because hunting at night requires stealth, fringed soft feathers develop. Fringed soft feathers make silent flight.",
        ],
        "goal_entity": "owls",
        "goal_element": "fly silently",
        "goal_pol": 1,
        "why_prompt": "How might owls manage to fly silently compared with other birds?",
        "masked_reason": "I guess hunting at night favored fringed soft feathers that muffle air turbulence for silent flight.",
    },
]

INTRINSIC_DEV_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "bat_ja",
        "lang": "ja",
        "premises": [
            "コウモリは哺乳類です。オオコウモリはコウモリです。",
            "哺乳類は空を飛べません。コウモリは夜に飛べます。コウモリは薄い翼膜を持ちます。",
            "夜に餌を探すため、薄い翼膜が発達します。薄い翼膜が発達するため、夜に飛べます。",
        ],
        "goal_entity": "コウモリ",
        "goal_element": "夜に飛べ",
        "goal_pol": 1,
        "why_prompt": "コウモリは哺乳類なのに、なぜ夜に飛べると思いますか？",
        "masked_reason": "夜に餌を探すために薄い翼膜が発達したため、空を飛べるようになったのだと思います。",
    },
    {
        "id": "cheetah_en",
        "lang": "en",
        "premises": [
            "Cheetahs are mammals. King cheetahs are cheetahs.",
            "Most mammals run moderately. Cheetahs sprint extremely fast. Cheetahs have flexible curved spines.",
            "Because chasing swift prey requires wide strides, flexible curved spines develop. Flexible curved spines allow sprinting extremely fast.",
        ],
        "goal_entity": "cheetahs",
        "goal_element": "sprint extremely fast",
        "goal_pol": 1,
        "why_prompt": "Why do you think cheetahs can sprint extremely fast?",
        "masked_reason": "Probably chasing fast prey favored flexible curved spines that lengthen each stride for extreme speed.",
    },
]


def _verify_no_holdout(scenarios: list[dict[str, Any]]) -> None:
    for sc in scenarios:
        blob = " ".join(sc["premises"] + [sc["why_prompt"], sc["masked_reason"], sc["goal_entity"], sc["goal_element"]]).lower()
        for fw in HOLDOUT_FORBIDDEN:
            assert fw not in blob, f"Holdout leak ({fw!r}) in intrinsic scenario {sc['id']}"


def _diff_prefix_loss(
    agent: UnifiedProtoMindChat,
    mc: Any,
    tb: ThoughtBox,
    prompt_text: str,
    reply_text: str,
    dev: torch.device,
) -> torch.Tensor:
    """Compute conditional NLL of `reply_text` given a calibrated prefix with gradient through `mc`."""
    tok = agent.vocab
    turn_ids = ([tok.stoi["\ue000"]] if "\ue000" in tok.stoi else []) + tok.encode(prompt_text + "\n")
    if "\ue001" in tok.stoi:
        turn_ids.append(tok.stoi["\ue001"])
    r_ids = tok.encode(reply_text + "\n")
    full_ids = (turn_ids[-200:] + r_ids)[: int(agent.lm.ctx)]
    p_len = min(len(turn_ids[-200:]), len(full_ids))
    if len(full_ids) - p_len < 2:
        return torch.zeros((), device=dev)
    x = torch.tensor(full_ids, dtype=torch.long, device=dev).unsqueeze(0)
    mask_nll = torch.zeros_like(x, dtype=torch.float32)
    mask_nll[:, p_len:] = 1.0
    saved_s = float(mc.calibration_scale.item())
    with torch.no_grad():
        mc.calibration_scale.data.zero_()
        pref_no_cal = agent._thought_prefix_from_tbs([tb], surface_hint=prompt_text).detach()
    mc.calibration_scale.data.fill_(saved_s)
    t_vec = TensionVector(*tb.tension_trace)
    p_vec = ProvenanceTrace(
        directness=tb.provenance_trace[0],
        exception_ratio=tb.provenance_trace[1],
        is_self_constructed=tb.provenance_trace[2],
        hop_count=int(round(tb.provenance_trace[3] * 4.0)),
    )
    cal_v = mc.calibration_vector(t_vec, p_vec, dev).to(pref_no_cal.dtype)
    pref_diff = pref_no_cal.clone()
    ks = min(2, pref_diff.size(1))
    pref_diff[:, :ks, :] = pref_diff[:, :ks, :] + cal_v
    return agent.lm.loss(x, mask_nll, thought_prefix=pref_diff)


def _resolve_entity(agent: UnifiedProtoMindChat, ent_name: str) -> int | None:
    low = ent_name.strip().lower()
    reg = agent.core.registry
    if low in reg.surface_to_concept:
        return reg.surface_to_concept[low]
    for surf, cid in reg.surface_to_concept.items():
        if low in surf or surf in low:
            return cid
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: Intrinsic Self-Directed Development on Masked Reasons.")
    ap.add_argument("--init-from", default="runs/stage6_pm_v7_0_s1")
    ap.add_argument("--out", default="runs/stage6_pm_v7_0_s2")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _verify_no_holdout(INTRINSIC_TRAIN_SCENARIOS + INTRINSIC_DEV_SCENARIOS)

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
    if agent.neural_extractor is not None:
        agent.extractor_mode = "hybrid"

    # Freeze everything EXCEPT MetacognitiveController!
    for mod in (agent.lm, agent.embedder, agent.projector):
        for p in mod.parameters():
            p.requires_grad_(False)
    if agent.neural_extractor is not None:
        for p in agent.neural_extractor.parameters():
            p.requires_grad_(False)
    if agent.concept_jepa is not None:
        for p in agent.concept_jepa.parameters():
            p.requires_grad_(False)

    mc = agent.metacog
    for p in mc.parameters():
        p.requires_grad_(True)
    mc.policy_ready.fill_(True)
    if abs(float(mc.calibration_scale.item())) < 1e-4:
        with torch.no_grad():
            mc.calibration_scale.fill_(0.25)

    init_mc = {n: p.detach().clone() for n, p in mc.named_parameters()}
    ablation_pre = run_step_and_innate_ablation(agent, INTRINSIC_TRAIN_SCENARIOS + INTRINSIC_DEV_SCENARIOS)

    policy_params = [p for n, p in mc.named_parameters() if n.startswith("policy_net.") and p.requires_grad]
    calib_params = [p for n, p in mc.named_parameters() if not n.startswith("policy_net.") and p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": policy_params, "lr": args.lr},
            {"params": calib_params, "lr": args.lr * 0.12},
        ],
        weight_decay=1e-4,
    )
    reward_baseline = 0.0
    train_logs: list[dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        mc.train()
        ep_losses: list[float] = []
        ep_rewards: list[float] = []
        ep_nll_gains: list[float] = []

        order = list(INTRINSIC_TRAIN_SCENARIOS)
        random.shuffle(order)
        for sc in order:
            agent.reset_conversation(clear_memory=True)
            for idx_p, para in enumerate(sc["premises"]):
                agent.read_document(para, doc_id=f"s2_{sc['id']}_{idx_p}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
            ent_id = _resolve_entity(agent, sc["goal_entity"])
            el_id = agent._resolve_causal_element_id(sc["goal_element"]) if ent_id is not None else None
            if ent_id is None or el_id is None:
                continue

            engine = IterativeConceptualEngine(agent.core.ltm.causal_graph, max_steps=6)
            loop_res = engine.run(agent.core.ltm, ent_id, el_id, int(sc["goal_pol"]), controller=mc, greedy=False)
            tb = ThoughtBox(
                speech_act=2,
                epistemic_state=STATE_DERIVED,
                meta_class=0,
                entity_id=ent_id,
                element_id=el_id,
                polarity=int(sc["goal_pol"]),
                surface_element=sc["goal_element"],
                rule_id="iterative_conceptual_loop",
                provenance_trace=tuple(loop_res.final_provenance.to_list()),  # type: ignore[arg-type]
                tension_trace=tuple(loop_res.final_tension.to_list()),        # type: ignore[arg-type]
                loop_chain_elements=list(loop_res.active_chain_elements),
                loop_dual_elements=list(loop_res.dual_tradeoff_elements),
            )
            rew_info = masked_reason_likelihood_reward(
                agent, " ".join(sc["premises"]), sc["why_prompt"], sc["masked_reason"], tb
            )
            r_val = float(rew_info["total_reward"])
            ep_rewards.append(r_val)
            ep_nll_gains.append(float(rew_info["nll_gain"]))

            adv = r_val - reward_baseline
            reward_baseline = 0.85 * reward_baseline + 0.15 * r_val
            pg_loss = (
                -adv * torch.stack(loop_res.controller_log_probs).sum()
                if loop_res.controller_log_probs
                else torch.zeros((), device=dev)
            )

            # Direct differentiable calibration loss + direct-fact retention + L2 anchor on calibration_net
            cal_loss = _diff_prefix_loss(agent, mc, tb, sc["why_prompt"], sc["masked_reason"], dev)
            fact_sent = sc["premises"][0].split(".")[0].split("。")[0].strip()
            dir_q = fact_sent + ("ですか？" if sc["lang"] == "ja" else "?")
            dir_a = f"うん、{fact_sent}だよ。" if sc["lang"] == "ja" else f"Yes, {fact_sent}."
            tb_dir = ThoughtBox(
                speech_act=0,
                epistemic_state=STATE_KNOWN,
                meta_class=0,
                entity_id=ent_id,
                element_id=el_id,
                polarity=1,
                provenance_trace=(1.0, 0.0, 0.0, 0.0),
                tension_trace=(0.0, 0.0, 0.0, 0.0),
            )
            direct_loss = _diff_prefix_loss(agent, mc, tb_dir, dir_q, dir_a, dev)
            l2_cal = sum(
                (p - init_mc[n]).pow(2).sum()
                for n, p in mc.named_parameters()
                if not n.startswith("policy_net.") and p.requires_grad
            )

            loss = 0.5 * cal_loss + 0.5 * direct_loss + 0.5 * pg_loss + 2.0 * l2_cal
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mc.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(loss.item()))

        row = {
            "epoch": ep,
            "mean_loss": round(sum(ep_losses) / max(1, len(ep_losses)), 4),
            "mean_reward": round(sum(ep_rewards) / max(1, len(ep_rewards)), 4),
            "mean_nll_gain": round(sum(ep_nll_gains) / max(1, len(ep_nll_gains)), 4),
            "calibration_scale": round(float(mc.calibration_scale.item()), 4),
        }
        train_logs.append(row)
        print(f"[Stage2] {row}", flush=True)

    mc.eval()
    ablation_post = run_step_and_innate_ablation(agent, INTRINSIC_TRAIN_SCENARIOS + INTRINSIC_DEV_SCENARIOS)

    # Disjoint dev masked-reason reward check
    dev_rewards: list[dict[str, Any]] = []
    for sc in INTRINSIC_DEV_SCENARIOS:
        agent.reset_conversation(clear_memory=True)
        for idx_p, para in enumerate(sc["premises"]):
            agent.read_document(para, doc_id=f"s2dev_{sc['id']}_{idx_p}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
        ent_id = _resolve_entity(agent, sc["goal_entity"])
        el_id = agent._resolve_causal_element_id(sc["goal_element"]) if ent_id is not None else None
        if ent_id is None or el_id is None:
            dev_rewards.append({"id": sc["id"], "resolved": False})
            continue
        engine = IterativeConceptualEngine(agent.core.ltm.causal_graph, max_steps=6)
        loop_res = engine.run(agent.core.ltm, ent_id, el_id, int(sc["goal_pol"]), controller=mc, greedy=True)
        tb = ThoughtBox(
            speech_act=2,
            epistemic_state=STATE_DERIVED,
            meta_class=0,
            entity_id=ent_id,
            element_id=el_id,
            polarity=int(sc["goal_pol"]),
            surface_element=sc["goal_element"],
            provenance_trace=tuple(loop_res.final_provenance.to_list()),  # type: ignore[arg-type]
            tension_trace=tuple(loop_res.final_tension.to_list()),        # type: ignore[arg-type]
            loop_chain_elements=list(loop_res.active_chain_elements),
        )
        rm = masked_reason_likelihood_reward(agent, " ".join(sc["premises"]), sc["why_prompt"], sc["masked_reason"], tb)
        dev_rewards.append({"id": sc["id"], "resolved": True, "closed": loop_res.closed_explanation, **rm})

    agent.reset_conversation(clear_memory=True)
    torch.save(mc.state_dict(), out_dir / "metacog.pt")
    cal_weight_drift = float(
        sum(
            (p - init_mc[n]).pow(2).sum()
            for n, p in mc.named_parameters()
            if not n.startswith("policy_net.") and p.requires_grad
        ).sqrt().item()
    )
    report = {
        "stage": "strategy_x_stage2_intrinsic",
        "init_from": str(args.init_from),
        "out_dir": str(args.out),
        "holdout_leakage_checked": True,
        "self_confidence_reward_used": False,
        "cal_weight_drift": round(cal_weight_drift, 4),
        "ablation_pre": ablation_pre,
        "ablation_post": ablation_post,
        "dev_masked_reason": dev_rewards,
        "train_logs": train_logs,
        "sec": round(time.time() - t0, 1),
    }
    (out_dir / "stage2_intrinsic_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE Stage 2:", json.dumps({k: v for k, v in report.items() if k != "train_logs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
