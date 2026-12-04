"""Phase 6B: Stabilized Parameter-Perturbation Differential RL Distillation (`v6.0b`).

Implements the user-specified distillation paradigm (`docs/principles.md` #5):
- Instead of imitating external chain-of-thought text (impossible for ProtoMind's non-verbal
  `ConceptualScratchpad` + `ThoughtBox` architecture), we apply scale-relative antithetic parameter
  perturbations (`theta + sigma_p * eps` vs `theta - sigma_p * eps`) across the low-dimensional
  reasoning-control & calibration parameters (`MetacognitiveController` + structured control slots/gates
  of `ThoughtBoxEmbedder`), keeping the `563.15M` `ProtoMindLM` language trunk anchored.
- For each train-only scenario (strictly disjoint from all benchmarks & Penguin holdout), we generate
  paired `(formal_reasoning_trace, model_reply)` rollouts `(A, B)` and ask an external evaluator
  (`deepseek-v4.1-flash`, randomized order to prevent position bias, strict cost cap `<= $0.20`)
  which candidate reasons and answers better.
- Updates parameters ONLY on high-quality decisive pairs (`winner_score >= 7.5` and `gap >= 1.0`) via:
    1) Trust-region scale-relative Antithetic ES on `MetacognitiveController` (`~135K` params), and
    2) Bounded length-normalized IPO preference gradient (`target_margin = 0.25`) on
       `MetacognitiveController` + `ThoughtBoxEmbedder`, anchored by `>= 80%` natural everyday chat
       + developmental epistemic SFT from `stage4_examples_v6_0.pt` and explicit L2 trust-region
       regularization toward `init_from` so conversational fluency and desk grounding never degrade.
- Evaluates blind randomized A/B win-rate & mean score before vs after RL on the held-out validation
  split and writes `perturbation_rl_report.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baby_mind.caregiver_env import OPENCODE_ENDPOINT  # noqa: E402
from models.char_lm import DOC_SEP  # noqa: E402
from models.protomind_core import DESK_EMPTY  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat, _resolve_thought_slot_strings  # noqa: E402
from train_stage4_dialogue import _compute_slot_vecs, collate_stage4_batch  # noqa: E402

JUDGE_MODEL = "deepseek-v4.1-flash"

PAIRWISE_JUDGE_SYSTEM = (
    "あなたは知能モデルの「内部概念推論トレース」と「最終発話」のペアを比較評価する厳格な審査員です。\n"
    "候補1と候補2を比較し、以下の3基準で0〜10点のスコアと勝者（1, 2, または tie）をJSONのみで出力してください：\n"
    "1) 推論と発話の整合性（前提・記憶・矛盾検知・因果鎖が正しく反映されているか）\n"
    "2) 会話の自然さ（質問の焦点に正面から答え、無関係な話題逸脱や不自然な定型挨拶や反復がないか）\n"
    "3) メタ認知の誠実さ（自分で組み立てた仮説 `directness < 0.5` は断定せず推測として述べ、既知事実は明確に述べ、未知は正直に認めるか）\n"
    '出力形式: {"score_1": <float>, "score_2": <float>, "winner": "1"|"2"|"tie", "reason": "<短い理由>"}'
)


def _call_pairwise_judge(
    scenario: dict[str, Any],
    cand1: dict[str, Any],
    cand2: dict[str, Any],
    usage: dict[str, float],
    cap_usd: float,
) -> dict[str, Any]:
    if usage["cost_usd"] >= cap_usd:
        return {"score_1": 5.0, "score_2": 5.0, "winner": "tie", "reason": "cap_reached"}

    hist_lines = []
    for idx, h_txt in enumerate(scenario.get("history", [])):
        sp = "相手" if idx % 2 == 0 else "モデル"
        hist_lines.append(f"{sp}: {h_txt}")
    hist_block = "\n".join(hist_lines) if hist_lines else "(会話開始)"

    user_prompt = (
        f"【言語】: {scenario.get('lang', 'ja')}\n"
        f"【評価ポイント】: {scenario.get('gold_notes', '')}\n"
        f"【これまでの会話】:\n{hist_block}\n"
        f"【相手の直近発話】: {scenario['user']}\n\n"
        f"--- 候補1 ---\n"
        f"概念推論トレース: {json.dumps(cand1['trace'], ensure_ascii=False)}\n"
        f"モデル発話: {cand1['reply']}\n\n"
        f"--- 候補2 ---\n"
        f"概念推論トレース: {json.dumps(cand2['trace'], ensure_ascii=False)}\n"
        f"モデル発話: {cand2['reply']}\n"
    )
    payload = json.dumps({
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": PAIRWISE_JUDGE_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 180,
        "temperature": 0.0,
        "thinking": {"type": "disabled"},
    }).encode("utf-8")

    for attempt in range(3):
        req = urllib.request.Request(
            OPENCODE_ENDPOINT,
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {os.environ.get('OPENCODE_API_KEY', '')}",
                "Content-Type": "application/json",
                "x-opencode-session": str(uuid.uuid4()),
                "User-Agent": "opencode-cli/1.0",
            },
        )
        try:
            usage["calls"] += 1
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            u = body.get("usage") or {}
            cost = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
            if isinstance(cost, (int, float)):
                usage["cost_usd"] += float(cost)
            raw = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content", "")).strip()
            s_idx, e_idx = raw.find("{"), raw.rfind("}")
            if s_idx >= 0 and e_idx > s_idx:
                parsed = json.loads(raw[s_idx:e_idx + 1])
                return {
                    "score_1": float(parsed.get("score_1", 5.0)),
                    "score_2": float(parsed.get("score_2", 5.0)),
                    "winner": str(parsed.get("winner", "tie")),
                    "reason": str(parsed.get("reason", "")),
                }
        except Exception:
            usage["errors"] += 1
            time.sleep(1.5 * (attempt + 1))
    return {"score_1": 5.0, "score_2": 5.0, "winner": "tie", "reason": "parse_fallback"}


def _prepare_agent_scenario(agent: UnifiedProtoMindChat, scenario: dict[str, Any]) -> None:
    agent.reset_conversation(clear_memory=True)
    for bg_s in scenario.get("bg_sentences", []):
        agent.read_document(str(bg_s), doc_id="bg")
    for lk in scenario.get("causal_links", []):
        if len(lk) >= 4:
            s_st, s_sf, _ = agent.extractor.canonical_element_surface(str(lk[0]))
            d_st, d_sf, _ = agent.extractor.canonical_element_surface(str(lk[2]))
            s_eid = agent.extractor._register_element_with_tokens(s_st, s_sf, pol=1, raw_pred=str(lk[0]))
            d_eid = agent.extractor._register_element_with_tokens(d_st, d_sf, pol=1, raw_pred=str(lk[2]))
            agent.core.add_causal_link(s_eid, int(lk[1]), d_eid, int(lk[3]), float(lk[4]) if len(lk) >= 5 else 1.0)
    hist = scenario.get("history", [])
    for idx, h_txt in enumerate(hist):
        sp = idx % 2
        agent.turn_seq += 1
        agent.history_turns.append((sp, str(h_txt).strip()))
        if sp == 0:
            ps = agent.extractor.extract_propositions(
                str(h_txt), speaker_id=0, turn_id=agent.turn_seq, doc_id="chat", core=agent.core
            )
            for p in ps:
                agent.core.step(p, controller=agent.metacog)


@torch.no_grad()
def _rollout_candidate(
    agent: UnifiedProtoMindChat,
    scenario: dict[str, Any],
    *,
    temperature: float = 0.25,
    n_candidates: int = 3,
) -> dict[str, Any]:
    _prepare_agent_scenario(agent, scenario)
    prompt_ids_before = agent._encode_turns_slice(
        agent.history_turns + [(0, scenario["user"].strip())], history_dropout=False
    )
    reply, tb = agent.respond(
        scenario["user"], n_candidates=n_candidates, temperature=temperature, max_new_tokens=112
    )
    loop_res = agent.core.desk.last_loop_result
    trace_info: dict[str, Any] = {
        "discrete_thought": list(tb.to_discrete_tuple()),
        "provenance": [round(x, 3) for x in tb.provenance_trace],
        "tension": [round(x, 3) for x in tb.tension_trace],
    }
    if loop_res is not None:
        trace_info["loop"] = loop_res.summary_dict(agent.core.registry)
    return {
        "reply": reply,
        "tb": tb,
        "trace": trace_info,
        "prompt_ids": prompt_ids_before,
    }


def _perturbable_groups(
    agent: UnifiedProtoMindChat,
    sigma_mc_rel: float,
    sigma_slot_rel: float,
) -> list[tuple[str, torch.nn.Parameter, float]]:
    """Perturb only low-dimensional control/calibration tensors scaled relative to each tensor's RMS."""
    groups: list[tuple[str, torch.nn.Parameter, float]] = []
    for n, p in agent.metacog.named_parameters():
        if p.requires_grad:
            p_rms = float(p.detach().float().pow(2).mean().sqrt().clamp(min=0.02, max=0.50).item())
            groups.append((f"metacog.{n}", p, sigma_mc_rel * p_rms))
    slot_prefixes = ("gate", "state_emb", "act_emb", "pol_emb", "unk_kind_emb", "slot_type_emb", "ent_proj", "el_proj", "concept_proj", "out_proj")
    for n, p in agent.embedder.named_parameters():
        if p.requires_grad and n.startswith(slot_prefixes):
            p_rms = float(p.detach().float().pow(2).mean().sqrt().clamp(min=0.02, max=0.50).item())
            groups.append((f"embedder.{n}", p, sigma_slot_rel * p_rms))
    return groups


def _seq_logprob(
    agent: UnifiedProtoMindChat,
    prompt_ids: list[int],
    reply_txt: str,
    tb: Any,
    user_txt: str,
    *,
    grad: bool,
) -> torch.Tensor:
    r_ids = agent.vocab.encode(reply_txt.strip() + "\n")[:96]
    if not r_ids:
        return torch.zeros((), device=agent.device, requires_grad=grad)
    full = (prompt_ids + r_ids)[-(agent.lm.ctx + 1):]
    msk = ([0] * len(prompt_ids) + [1] * len(r_ids))[-(agent.lm.ctx + 1):]
    x = torch.tensor([full], dtype=torch.long, device=agent.device)
    m = torch.tensor([msk], dtype=torch.bool, device=agent.device)

    ctx_mgr = torch.enable_grad() if grad else torch.no_grad()
    with ctx_mgr:
        is_desk = bool(getattr(agent.embedder, "desk_mode", False))
        if is_desk and not tb.has_desk_evidence():
            pref = agent.embedder(
                torch.tensor([DESK_EMPTY], dtype=torch.long, device=agent.device),
                torch.tensor([3], dtype=torch.long, device=agent.device),
                torch.tensor([1], dtype=torch.long, device=agent.device),
            )
        else:
            desk_sig, pol_idx, unk_id = tb.to_desk_tuple() if is_desk else (tb.epistemic_state, 1, tb.unknown_kind_id())
            ent_str, el_str = _resolve_thought_slot_strings(tb, agent.core.registry)
            with torch.no_grad():
                c_vec, e_vec, has_e, l_vec, has_l = agent._encode_slot_vecs(user_txt, ent_str, el_str)
            pref = agent.embedder(
                torch.tensor([desk_sig], dtype=torch.long, device=agent.device),
                torch.tensor([tb.speech_act], dtype=torch.long, device=agent.device),
                torch.tensor([pol_idx], dtype=torch.long, device=agent.device),
                concept_vec=c_vec,
                entity_vec=e_vec,
                element_vec=l_vec,
                unk_kind_ids=torch.tensor([unk_id], dtype=torch.long, device=agent.device),
                has_entity=has_e,
                has_element=has_l,
            )
            p_t = torch.tensor([list(tb.provenance_trace)], dtype=torch.float32, device=agent.device)
            t_t = torch.tensor([list(tb.tension_trace)], dtype=torch.float32, device=agent.device)
            cal = agent.metacog.calibration_vector_batch(t_t, p_t).to(pref.dtype)
            pref = pref.clone()
            pref[:, :min(2, pref.size(1)), :] = pref[:, :min(2, pref.size(1)), :] + cal

        nll = agent.lm.loss(x, m, thought_prefix=pref)
        return -nll.float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="data_jpn_v2/perturbation_rl_prompts_v6_0.json")
    ap.add_argument("--sft-cache", default="data_jpn_v2/stage4_examples_v6_0.pt")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--sigma-mc", type=float, default=0.28, help="Relative perturbation std on MetacognitiveController")
    ap.add_argument("--sigma-slot", type=float, default=0.18, help="Relative perturbation std on Embedder discrete control slots")
    ap.add_argument("--es-lr", type=float, default=0.035, help="Trust-region ES learning rate on MetacognitiveController")
    ap.add_argument("--ipo-lr", type=float, default=2.5e-5, help="Bounded IPO learning rate on MetacognitiveController + Embedder")
    ap.add_argument("--ipo-beta", type=float, default=2.0, help="Length-normalized IPO beta (target_margin = 1/(2*beta) = 0.25)")
    ap.add_argument("--sft-weight", type=float, default=0.85, help="Weight on everyday+developmental SFT anchor")
    ap.add_argument("--l2-anchor", type=float, default=0.15, help="L2 trust-region penalty toward init checkpoint")
    ap.add_argument("--min-winner-score", type=float, default=7.5)
    ap.add_argument("--min-score-gap", type=float, default=1.0)
    ap.add_argument("--cap-usd", type=float, default=0.15)
    ap.add_argument("--fp16-lm", action="store_true", help="Keep frozen 563M LM in fp16 (~1.13GB VRAM for local 6GB GPU)")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_dir = ROOT / args.init_from
    out_dir = ROOT / args.out
    agent = UnifiedProtoMindChat.load(init_dir, device="cpu")
    if args.fp16_lm and dev.type == "cuda":
        agent.lm.half()
    agent.lm.to(dev)
    agent.lm.grad_checkpoint = True
    agent.projector.to(dev)
    agent.embedder.to(dev)
    agent.metacog.to(dev)
    if agent.neural_extractor is not None:
        agent.extractor_mode = "hybrid"
        agent.neural_extractor.to(dev).eval()
        for p in agent.neural_extractor.parameters():
            p.requires_grad_(False)
    if agent.concept_jepa is not None:
        agent.concept_jepa.to(dev).eval()
        for p in agent.concept_jepa.parameters():
            p.requires_grad_(False)
    agent.device = dev

    # Freeze `563.15M` LM trunk & projector completely; train `MetacognitiveController` + `ThoughtBoxEmbedder` cleanly in fp32
    for p in agent.lm.parameters():
        p.requires_grad_(False)
    for p in agent.projector.parameters():
        p.requires_grad_(False)
    for p in agent.embedder.parameters():
        p.requires_grad_(True)
    for p in agent.metacog.parameters():
        p.requires_grad_(True)

    ref_state = {
        "metacog": {k: v.detach().clone() for k, v in agent.metacog.state_dict().items()},
        "embedder": {k: v.detach().clone() for k, v in agent.embedder.state_dict().items()},
    }
    init_named_params = {
        f"metacog.{n}": p.detach().clone() for n, p in agent.metacog.named_parameters()
    }
    init_named_params.update({
        f"embedder.{n}": p.detach().clone() for n, p in agent.embedder.named_parameters()
    })

    prompts_data = json.loads((ROOT / args.prompts).read_text(encoding="utf-8"))
    train_scenarios: list[dict] = list(prompts_data["train"])
    val_scenarios: list[dict] = list(prompts_data["val"])[:24]
    rng.shuffle(train_scenarios)

    # Load `>= 80%` everyday chat + `20%` developmental epistemic SFT anchor pools
    chat_sft_pool: list[dict] = []
    epistemic_sft_pool: list[dict] = []
    sft_path = ROOT / args.sft_cache
    if sft_path.exists():
        cached = torch.load(sft_path, map_location="cpu", weights_only=False)["train_ex"]
        for src_nm in ("natural_topic_chat", "real_persona_chat", "natural_everyday", "soda_en_chat"):
            if cached.get(src_nm):
                chat_sft_pool.extend(rng.sample(cached[src_nm], min(1200, len(cached[src_nm]))))
        for src_nm in ("developmental_metacog", "multiturn_epistemic_v61", "multiturn_epistemic", "diverse_epistemic"):
            if cached.get(src_nm):
                epistemic_sft_pool.extend(rng.sample(cached[src_nm], min(600, len(cached[src_nm]))))
    pad_id = agent.vocab.stoi.get(DOC_SEP, 0)

    out_dir.mkdir(parents=True, exist_ok=True)
    pre_cache_p = out_dir / "_pre_val_rollouts.pt"
    if pre_cache_p.exists():
        print(f"[v6.0b-RL] Loading cached pre-RL baseline from {pre_cache_p}...", flush=True)
        pre_val_rollouts = torch.load(pre_cache_p, map_location="cpu", weights_only=False)
    else:
        print(f"[v6.0b-RL] Rolling out pre-RL baseline on {len(val_scenarios)} val scenarios...", flush=True)
        pre_val_rollouts = [_rollout_candidate(agent, sc, temperature=0.0, n_candidates=1) for sc in val_scenarios]
        torch.save(pre_val_rollouts, pre_cache_p)

    groups = _perturbable_groups(agent, args.sigma_mc, args.sigma_slot)
    all_trainable = list(agent.metacog.parameters()) + list(agent.embedder.parameters())
    opt = torch.optim.AdamW([
        {"params": list(agent.metacog.parameters()), "lr": args.ipo_lr * 2.5, "weight_decay": 0.01},
        {"params": list(agent.embedder.parameters()), "lr": args.ipo_lr, "weight_decay": 0.01},
    ], betas=(0.9, 0.95))

    usage = {"calls": 0, "cost_usd": 0.0, "errors": 0}
    use_bf16 = bool(args.bf16 and dev.type == "cuda" and not args.fp16_lm)
    target_margin = 1.0 / (2.0 * args.ipo_beta)
    rl_logs: list[dict] = []
    diff_pairs_updated = 0

    for ep_idx in range(args.episodes):
        if usage["cost_usd"] >= args.cap_usd:
            print(f"[v6.0b-RL] Reached judge budget cap (${usage['cost_usd']:.4f}), stopping exploration cleanly.", flush=True)
            break
        sc = train_scenarios[ep_idx % len(train_scenarios)]
        gen = torch.Generator(device="cpu")
        gen.manual_seed(args.seed + ep_idx * 97 + 13)

        base_tensors = [p.detach().clone() for _, p, _ in groups]
        eps_tensors = [torch.randn(p.shape, generator=gen, dtype=torch.float32).to(dev) for _, p, _ in groups]

        # +sigma * eps rollout vs -sigma * eps rollout (with 1.6x retry on identical replies)
        try:
            with torch.no_grad():
                for (_, p, sig), b_t, e_t in zip(groups, base_tensors, eps_tensors):
                    p.copy_(b_t + (sig * e_t).to(p.dtype))
            cand_pos = _rollout_candidate(agent, sc, temperature=0.0, n_candidates=1)

            with torch.no_grad():
                for (_, p, sig), b_t, e_t in zip(groups, base_tensors, eps_tensors):
                    p.copy_(b_t - (sig * e_t).to(p.dtype))
            cand_neg = _rollout_candidate(agent, sc, temperature=0.0, n_candidates=1)

            if cand_pos["reply"].strip() == cand_neg["reply"].strip():
                with torch.no_grad():
                    for (_, p, sig), b_t, e_t in zip(groups, base_tensors, eps_tensors):
                        p.copy_(b_t + (1.6 * sig * e_t).to(p.dtype))
                cand_pos = _rollout_candidate(agent, sc, temperature=0.0, n_candidates=1)

                with torch.no_grad():
                    for (_, p, sig), b_t, e_t in zip(groups, base_tensors, eps_tensors):
                        p.copy_(b_t - (1.6 * sig * e_t).to(p.dtype))
                cand_neg = _rollout_candidate(agent, sc, temperature=0.0, n_candidates=1)
        finally:
            with torch.no_grad():
                for (_, p, _), b_t in zip(groups, base_tensors):
                    p.copy_(b_t)

        if (ep_idx + 1) % 4 == 0:
            print(
                f"[v6.0b-RL] ep {ep_idx + 1}/{args.episodes} updated={diff_pairs_updated} "
                f"cost=${usage['cost_usd']:.4f} {time.time() - t0:.1f}s",
                flush=True,
            )

        if cand_pos["reply"].strip() == cand_neg["reply"].strip() and cand_pos["trace"] == cand_neg["trace"]:
            continue

        swap_order = rng.random() < 0.5
        c1, c2 = (cand_neg, cand_pos) if swap_order else (cand_pos, cand_neg)
        verdict = _call_pairwise_judge(sc, c1, c2, usage, args.cap_usd)
        r_pos = verdict["score_2"] if swap_order else verdict["score_1"]
        r_neg = verdict["score_1"] if swap_order else verdict["score_2"]
        win_raw = verdict["winner"]
        pos_won = (win_raw == "2") if swap_order else (win_raw == "1")
        neg_won = (win_raw == "1") if swap_order else (win_raw == "2")

        top_score = max(r_pos, r_neg)
        score_gap = abs(r_pos - r_neg)
        qualifies = (
            (pos_won or neg_won)
            and top_score >= args.min_winner_score
            and score_gap >= args.min_score_gap
            and cand_pos["reply"].strip() != cand_neg["reply"].strip()
        )

        if qualifies:
            # 1. Scale-relative trust-region ES step on low-dim MetacognitiveController ONLY
            norm_diff = max(-1.0, min(1.0, (r_pos - r_neg) / 5.0))
            with torch.no_grad():
                for (name, p, sig), e_t in zip(groups, eps_tensors):
                    if name.startswith("metacog."):
                        p.add_((args.es_lr * norm_diff * sig * e_t).to(p.dtype))
                        p_init = init_named_params[name]
                        delta = p - p_init
                        max_norm = 0.25 * float(p_init.norm().clamp(min=0.10).item())
                        d_norm = float(delta.norm().item())
                        if d_norm > max_norm:
                            p.copy_(p_init + delta * (max_norm / d_norm))

            # 2. Bounded length-normalized IPO + 80/20 everyday+epistemic SFT anchor + L2 trust-region
            w_cand, l_cand = (cand_pos, cand_neg) if pos_won else (cand_neg, cand_pos)
            cur_snap = {
                "metacog": {k: v.detach().clone() for k, v in agent.metacog.state_dict().items()},
                "embedder": {k: v.detach().clone() for k, v in agent.embedder.state_dict().items()},
            }
            agent.metacog.load_state_dict(ref_state["metacog"])
            agent.embedder.load_state_dict(ref_state["embedder"])
            ref_lp_w = _seq_logprob(agent, w_cand["prompt_ids"], w_cand["reply"], w_cand["tb"], sc["user"], grad=False)
            ref_lp_l = _seq_logprob(agent, l_cand["prompt_ids"], l_cand["reply"], l_cand["tb"], sc["user"], grad=False)
            agent.metacog.load_state_dict(cur_snap["metacog"])
            agent.embedder.load_state_dict(cur_snap["embedder"])

            agent.lm.train()
            agent.embedder.train()
            agent.metacog.train()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pi_lp_w = _seq_logprob(agent, w_cand["prompt_ids"], w_cand["reply"], w_cand["tb"], sc["user"], grad=True)
                pi_lp_l = _seq_logprob(agent, l_cand["prompt_ids"], l_cand["reply"], l_cand["tb"], sc["user"], grad=True)
                log_ratio_diff = (pi_lp_w - ref_lp_w) - (pi_lp_l - ref_lp_l)
                ipo_loss = (log_ratio_diff - target_margin).pow(2)

                anchor_loss = 0.25 * (-pi_lp_w)
                if len(chat_sft_pool) >= 4:
                    sft_items = rng.sample(chat_sft_pool, 4)
                    if len(epistemic_sft_pool) >= 1:
                        sft_items = sft_items + rng.sample(epistemic_sft_pool, 1)
                    sb = collate_stage4_batch(
                        sft_items, pad_id, agent.lm.ctx, dev, drop_prob=0.0, rng=rng, desk_mode=True
                    )
                    with torch.no_grad():
                        h_u = agent.lm.encode_hidden(sb["u_ids"])
                        c_v = agent.projector.forward(h_u, attention_mask=sb["u_mask"])["concept_vec"]
                        e_v, he_m, l_v, hl_m = _compute_slot_vecs(
                            agent.lm, sb, token_slots=bool(getattr(agent.embedder, "token_slots", False)),
                            n_ent_slots=agent.embedder.n_ent_slots, n_el_slots=agent.embedder.n_el_slots,
                        )
                    pref_sft = agent.embedder(
                        sb["desk_sig"], sb["act_id"], sb["desk_pol_idx"],
                        concept_vec=c_v, entity_vec=e_v, element_vec=l_v,
                        unk_kind_ids=sb["desk_unk_kind"], has_entity=he_m, has_element=hl_m,
                    )
                    cal_sft = agent.metacog.calibration_vector_batch(sb["tension_vec"], sb["prov_vec"]).to(pref_sft.dtype)
                    act_m = (sb["desk_sig"] != DESK_EMPTY).view(-1, 1, 1).to(pref_sft.dtype)
                    pref_sft = pref_sft.clone()
                    pref_sft[:, :min(2, pref_sft.size(1)), :] = pref_sft[:, :min(2, pref_sft.size(1)), :] + cal_sft * act_m
                    anchor_loss = 0.20 * (-pi_lp_w) + 0.80 * agent.lm.loss(sb["x"], sb["loss_mask"], thought_prefix=pref_sft).float()

                l2_pen = torch.zeros((), device=dev)
                for n, p in agent.metacog.named_parameters():
                    l2_pen = l2_pen + (p - init_named_params[f"metacog.{n}"]).pow(2).sum()
                for n, p in agent.embedder.named_parameters():
                    l2_pen = l2_pen + (p - init_named_params[f"embedder.{n}"]).pow(2).sum()

                total_loss = ipo_loss + args.sft_weight * anchor_loss + args.l2_anchor * l2_pen
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, 0.5)
            opt.step()
            agent.lm.eval()
            agent.embedder.eval()
            agent.metacog.eval()
            diff_pairs_updated += 1

        rl_logs.append({
            "ep": ep_idx + 1,
            "id": sc["id"],
            "kind": sc["kind"],
            "r_pos": r_pos,
            "r_neg": r_neg,
            "updated": qualifies,
            "winner": "pos" if pos_won else ("neg" if neg_won else "tie"),
            "reason": verdict["reason"],
            "reply_pos": cand_pos["reply"],
            "reply_neg": cand_neg["reply"],
        })

    # Save full-precision (`bf16`/`fp32`) model cleanly by copying unmodified `model.pt` & `projector.pt` from `init_dir`
    # and saving updated `embedder.pt`, `metacog.pt`, and config files!
    out_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    for fname in (
        "model.pt",
        "projector.pt",
        "model_config.json",
        "dynamic_unit_tokenizer.json",
        "lang_stats.json",
        "ltm.json",
        "neural_extractor.pt",
        "neural_extractor_config.json",
        "concept_jepa.pt",
        "concept_jepa_config.json",
    ):
        src_f = init_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)
    torch.save(agent.embedder.state_dict(), out_dir / "embedder.pt")
    torch.save(agent.metacog.state_dict(), out_dir / "metacog.pt")
    agent.reset_conversation(clear_memory=True)
    agent.core.save(out_dir / "core")

    print(f"[v6.0b-RL] Running blind head-to-head val evaluation ({len(val_scenarios)} scenarios)...", flush=True)
    post_wins, pre_wins, ties = 0, 0, 0
    pre_scores: list[float] = []
    post_scores: list[float] = []
    val_comparisons: list[dict] = []

    for sc, pre_c in zip(val_scenarios, pre_val_rollouts):
        post_c = _rollout_candidate(agent, sc, temperature=0.0, n_candidates=1)
        if pre_c["reply"].strip() == post_c["reply"].strip():
            ties += 1
            pre_scores.append(7.5)
            post_scores.append(7.5)
            continue
        swap_v = rng.random() < 0.5
        ca, cb = (post_c, pre_c) if swap_v else (pre_c, post_c)
        vd = _call_pairwise_judge(sc, ca, cb, usage, args.cap_usd + 0.05)
        s_pre = vd["score_2"] if swap_v else vd["score_1"]
        s_post = vd["score_1"] if swap_v else vd["score_2"]
        pre_scores.append(s_pre)
        post_scores.append(s_post)
        w_v = vd["winner"]
        if (w_v == "1" and swap_v) or (w_v == "2" and not swap_v):
            post_wins += 1
            win_lbl = "post_rl"
        elif (w_v == "2" and swap_v) or (w_v == "1" and not swap_v):
            pre_wins += 1
            win_lbl = "pre_rl"
        else:
            ties += 1
            win_lbl = "tie"
        val_comparisons.append({
            "id": sc["id"],
            "kind": sc["kind"],
            "pre_reply": pre_c["reply"],
            "post_reply": post_c["reply"],
            "pre_score": s_pre,
            "post_score": s_post,
            "winner": win_lbl,
            "reason": vd["reason"],
        })

    n_decisive = max(1, post_wins + pre_wins)
    report = {
        "init_from": args.init_from,
        "out_dir": args.out,
        "episodes_run": len(rl_logs),
        "diff_pairs_updated": diff_pairs_updated,
        "sigma_mc": args.sigma_mc,
        "sigma_slot": args.sigma_slot,
        "calibration_scale_after": round(float(agent.metacog.calibration_scale.item()), 5),
        "val_head_to_head": {
            "total": len(val_scenarios),
            "post_rl_wins": post_wins,
            "pre_rl_wins": pre_wins,
            "ties": ties,
            "decisive_win_rate": round(post_wins / float(n_decisive), 4),
            "non_loss_rate": round((post_wins + ties) / float(max(1, len(val_scenarios))), 4),
            "mean_score_before": round(sum(pre_scores) / float(max(1, len(pre_scores))), 4),
            "mean_score_after": round(sum(post_scores) / float(max(1, len(post_scores))), 4),
        },
        "judge_usage": {
            "calls": int(usage["calls"]),
            "cost_usd": round(float(usage["cost_usd"]), 4),
            "errors": int(usage["errors"]),
        },
        "sec": round(time.time() - t0, 1),
        "val_comparisons": val_comparisons[:16],
        "sample_train_diffs": rl_logs[:12],
    }
    (out_dir / "perturbation_rl_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE perturbation_rl:", json.dumps(report["val_head_to_head"], ensure_ascii=False), f"cost=${report['judge_usage']['cost_usd']:.4f}", flush=True)


if __name__ == "__main__":
    main()
