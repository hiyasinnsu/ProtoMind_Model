"""Evolution Strategies at Scale (`arXiv:2509.24372`) trainer for ProtoMind.

Implements backpropagation-free zeroth-order optimization across full parameters
(`ProtoMindLM` + `ThoughtBoxEmbedder` + `MetacognitiveController`, or control-only)
following all 7 scalability & stability techniques from Qiu et al. (ICML 2026):
  1. Seed-only noise retrieval (`torch.Generator(device=dev)` per `(seed, param_idx)`).
  2. Parallel batch evaluation (with concurrent API judging + intra/cross-iter cache).
  3. Layer-level in-place perturbation and bit-exact restoration from fp32 CPU masters.
  4. Population z-score reward normalization across valid antithetic pairs.
  5. Deterministic greedy decoding (`temperature=0.0`, `n_candidates=1`).
  6. Decomposed layer-by-layer fp32 ES update accumulator.
  7. Learning-rate digestion (`theta <- theta + (alpha / N) * sum_n z_n * eps_n`).

Never uses answer-key (`gold_notes`) leakage, backprop, or fake neutral `5.0` imputation
for failed/cap-reached API calls; failed members and their antithetic twins are cleanly
excluded from updates and tracked separately in telemetry.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import threading
import time
import urllib.request
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baby_mind.caregiver_env import OPENCODE_ENDPOINT  # noqa: E402
from models.protomind_core import DESK_EMPTY  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402
from scripts.train_v60_perturbation_rl import (  # noqa: E402
    JUDGE_MODEL,
    _call_pairwise_judge,
    _prepare_agent_scenario,
    _rollout_candidate,
)
from train_stage4_dialogue import _compute_slot_vecs, collate_stage4_batch  # noqa: E402


ANCHOR_CHAT_SOURCES = ("natural_everyday", "natural_topic_chat", "real_persona_chat", "nucc", "soda_en_chat")
ANCHOR_EP_SOURCES = ("multiturn_epistemic_v61", "natural_epistemic", "diverse_epistemic", "grounded_epistemic", "developmental_metacog")


def compute_anchor_penalty(
    cur_chat_nll: float | None,
    base_chat_nll: float | None,
    cur_ep_nll: float | None,
    base_ep_nll: float | None,
    lambda_chat: float,
    lambda_epistemic: float,
) -> float:
    """One-sided forward-only hinge penalty preventing catastrophic forgetting in zeroth-order ES."""
    pen = 0.0
    if cur_chat_nll is not None and base_chat_nll is not None:
        pen += max(0.0, float(cur_chat_nll) - float(base_chat_nll)) * float(lambda_chat)
    if cur_ep_nll is not None and base_ep_nll is not None:
        pen += max(0.0, float(cur_ep_nll) - float(base_ep_nll)) * float(lambda_epistemic)
    return float(pen)


def _sample_stratified_sft_items(
    val_ex: dict[str, list[dict[str, Any]]],
    sources: tuple[str, ...],
    total_n: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    avail = [s for s in sources if val_ex.get(s)]
    if not avail or total_n <= 0:
        return []
    pools = {s: list(val_ex[s]) for s in avail}
    for s in avail:
        rng.shuffle(pools[s])
    picked: list[dict[str, Any]] = []
    idx_s = 0
    while len(picked) < total_n and any(pools.values()):
        s = avail[idx_s % len(avail)]
        if pools[s]:
            picked.append(pools[s].pop())
        idx_s += 1
    return picked


def build_anchor_batches(
    cache_path: Path,
    pad_id: int,
    ctx: int,
    dev: torch.device,
    *,
    chat_n: int = 24,
    ep_n: int = 24,
    micro_batch: int = 8,
    seed: int = 20261203,
    desk_mode: bool = True,
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    """Build deterministic stratified bilingual chat & epistemic micro-batches for forward-only NLL anchoring."""
    data = torch.load(cache_path, map_location="cpu", weights_only=False)
    val_ex = data.get("val_ex") or data.get("train_ex") or {}
    rng = random.Random(seed)
    chat_items = _sample_stratified_sft_items(val_ex, ANCHOR_CHAT_SOURCES, chat_n, rng)
    ep_items = _sample_stratified_sft_items(val_ex, ANCHOR_EP_SOURCES, ep_n, rng)
    mb = max(1, int(micro_batch))

    def _chunk_batches(items: list[dict[str, Any]]) -> list[dict[str, torch.Tensor]]:
        out_b: list[dict[str, torch.Tensor]] = []
        for i in range(0, len(items), mb):
            chunk = items[i: i + mb]
            if chunk:
                out_b.append(
                    collate_stage4_batch(
                        chunk, pad_id, ctx, dev, drop_prob=0.0, rng=rng, preserve_states=(), desk_mode=desk_mode
                    )
                )
        return out_b

    return _chunk_batches(chat_items), _chunk_batches(ep_items)


@torch.no_grad()
def eval_anchor_nll(agent: Any, batches: list[dict[str, torch.Tensor]]) -> float | None:
    """Compute forward-only mean cross-entropy NLL across fixed anchor micro-batches (zero backprop)."""
    if not batches:
        return None
    dev = agent.device
    lm_dtype = next(agent.lm.parameters()).dtype
    amp_enabled = bool(dev.type == "cuda" and lm_dtype != torch.float32)
    use_desk_mode = bool(getattr(agent.embedder, "desk_mode", False))
    use_token_slots = bool(getattr(agent.embedder, "token_slots", False))
    n_ent_s = int(getattr(agent.embedder, "n_ent_slots", 4))
    n_el_s = int(getattr(agent.embedder, "n_el_slots", 4))
    enable_mc = abs(float(agent.metacog.calibration_scale.item())) > 1e-8

    sig_k = "desk_sig" if use_desk_mode else "state_id"
    pol_k = "desk_pol_idx" if use_desk_mode else "pol_idx"
    unk_k = "desk_unk_kind" if use_desk_mode else "unk_kind_ids"

    losses: list[float] = []
    weights: list[int] = []
    for bh in batches:
        with torch.amp.autocast("cuda", dtype=lm_dtype, enabled=amp_enabled):
            h_u = agent.lm.encode_hidden(bh["u_ids"])
            sp = agent.projector.soft_thought_inputs(h_u.float(), attention_mask=bh["u_mask"], tau=1.0, hard=True)
            ent_vec, has_ent, el_vec, has_el = _compute_slot_vecs(
                agent.lm, bh, token_slots=use_token_slots, n_ent_slots=n_ent_s, n_el_slots=n_el_s
            )
            emb_dtype = next(agent.embedder.parameters()).dtype
            pref = agent.embedder(
                bh[sig_k],
                bh["act_id"],
                bh[pol_k],
                sp["concept_vec"].to(emb_dtype),
                entity_vec=ent_vec.to(emb_dtype),
                element_vec=el_vec.to(emb_dtype),
                unk_kind_ids=bh[unk_k],
                has_entity=has_ent,
                has_element=has_el,
            )
            if enable_mc:
                active_m = (
                    (bh["desk_sig"] != DESK_EMPTY).view(-1, 1, 1).to(pref.dtype)
                    if use_desk_mode
                    else torch.ones((pref.size(0), 1, 1), device=pref.device, dtype=pref.dtype)
                )
                cal = agent.metacog.calibration_vector_batch(bh["tension_vec"], bh["prov_vec"]).to(pref.dtype) * active_m
                pref = pref.clone()
                k_s = min(2, pref.size(1))
                pref[:, :k_s, :] = pref[:, :k_s, :] + cal
            loss_val = float(agent.lm.loss(bh["x"], bh["loss_mask"], thought_prefix=pref.to(lm_dtype)).item())
            bsz = int(bh["x"].size(0))
            losses.append(loss_val * bsz)
            weights.append(bsz)
    tot_w = sum(weights)
    return (sum(losses) / float(tot_w)) if tot_w > 0 else None


@torch.no_grad()
def _es_rollout_candidate(
    agent: Any,
    scenario: dict[str, Any],
    *,
    max_new_tokens: int = 80,
    fast_greedy: bool = True,
) -> dict[str, Any]:
    _prepare_agent_scenario(agent, scenario)
    reply, tb = agent.respond(
        scenario["user"],
        n_candidates=1,
        temperature=0.0,
        max_new_tokens=max_new_tokens,
        fast_greedy=fast_greedy,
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
    }

CONTROL_EMBEDDER_PREFIXES = (
    "gate",
    "state_emb",
    "act_emb",
    "pol_emb",
    "unk_kind_emb",
    "slot_type_emb",
    "ent_proj",
    "el_proj",
    "concept_proj",
    "out_proj",
)

POINTWISE_JUDGE_SYSTEM = (
    "あなたは知能モデルの「内部概念推論トレース」と「最終発話」の質を採点する厳格な審査員です。\n"
    "正解文の手がかりに頼らず、以下の3基準を総合して 0.0〜10.0（0.1刻み可）の実数スコアをJSONのみで返してください。\n"
    "1) 思考過程の質と整合性: 与えられた会話・前提・記憶・矛盾検知・例外ブレーキ・因果推論が論理的に噛み合っているか\n"
    "2) メタ認知の誠実さ: 自力推測(directness < 0.5)は仮説として述べ、既知事実は明確に述べ、未知は知ったかぶりをせず正直に認めているか\n"
    "3) 対話の自然さ・的確さ: 相手の問いに正面から自然な言語（日本語または英語の相手言語）で答え、反復・破綻・無関係な脱線がないか\n"
    '出力形式: {"score": <float 0.0-10.0>, "reason": "<40字以内の短い理由>"}'
)


@dataclass
class ESParamSpec:
    """Metadata and CPU fp32 master copy for one unique optimizable parameter tensor."""

    idx: int
    name: str
    param: torch.nn.Parameter
    master_cpu: torch.Tensor
    sigma: float
    alpha: float


def collect_target_specs(
    agent: Any,
    *,
    scope: str = "full",
    sigma: float = 0.001,
    alpha: float = 5e-4,
    sigma_mc: float = 0.003,
    alpha_mc: float = 1.5e-3,
    pin_memory: bool = True,
) -> list[ESParamSpec]:
    """Collect deduplicated floating-point parameter tensors across LM, Embedder, and Metacog."""
    if scope not in ("full", "control"):
        raise ValueError(f"Unsupported ES scope: {scope!r}")

    specs: list[ESParamSpec] = []
    seen_ids: set[int] = set()

    def _add(prefix: str, mod: torch.nn.Module | None, sig: float, alp: float, *, filter_prefix: bool = False) -> None:
        if mod is None:
            return
        for n, p in mod.named_parameters():
            if not p.is_floating_point():
                continue
            if filter_prefix and not n.startswith(CONTROL_EMBEDDER_PREFIXES):
                continue
            pid = id(p)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            p.requires_grad_(False)
            master = p.detach().to(device="cpu", dtype=torch.float32).clone()
            if pin_memory and torch.cuda.is_available():
                try:
                    master = master.pin_memory()
                except Exception:
                    pass
            specs.append(
                ESParamSpec(
                    idx=len(specs),
                    name=f"{prefix}.{n}",
                    param=p,
                    master_cpu=master,
                    sigma=float(sig),
                    alpha=float(alp),
                )
            )

    if scope == "full":
        _add("lm", agent.lm, sigma, alpha)
        _add("embedder", agent.embedder, sigma, alpha)
        _add("metacog", agent.metacog, sigma_mc, alpha_mc)
    else:
        _add("metacog", agent.metacog, sigma_mc, alpha_mc)
        _add("embedder", agent.embedder, sigma, alpha, filter_prefix=True)

    return specs


def _param_seed(seed: int, param_idx: int) -> int:
    return int((int(seed) * 1000003 + int(param_idx)) & 0x7FFFFFFF)


def _sample_eps(shape: torch.Size, seed: int, param_idx: int, dev: torch.device) -> torch.Tensor:
    gen = torch.Generator(device=dev)
    gen.manual_seed(_param_seed(seed, param_idx))
    return torch.randn(shape, generator=gen, device=dev, dtype=torch.float32)


@torch.no_grad()
def apply_perturbed_weights(specs: list[ESParamSpec], seed: int, sign: float, dev: torch.device) -> None:
    """Layer-by-layer perturbation computed directly from fp32 CPU masters (zero fp16 drift)."""
    s = float(sign)
    for sp in specs:
        eps = _sample_eps(sp.param.shape, seed, sp.idx, dev)
        w = sp.master_cpu.to(dev, copy=True, non_blocking=True).add_(eps, alpha=s * sp.sigma)
        sp.param.copy_(w.to(sp.param.dtype))
        del eps, w


@torch.no_grad()
def restore_base_weights(specs: list[ESParamSpec], dev: torch.device) -> None:
    """Restore live parameters bit-for-bit from fp32 CPU masters."""
    for sp in specs:
        sp.param.copy_(sp.master_cpu.to(dev, non_blocking=True, dtype=sp.param.dtype))


@torch.no_grad()
def apply_es_update(
    specs: list[ESParamSpec],
    valid_members: list[tuple[int, float, float]],
    dev: torch.device,
) -> dict[str, Any]:
    """Z-score rewards across `valid_members = [(seed, sign, reward), ...]` and apply decomposed fp32 ES update."""
    n_valid = len(valid_members)
    if n_valid < 4:
        return {
            "updated": False,
            "reason": "insufficient_valid_members",
            "n_valid": n_valid,
            "mean_r": 0.0,
            "std_r": 0.0,
            "param_delta_l2": 0.0,
        }

    rewards = [float(r) for _, _, r in valid_members]
    mean_r = sum(rewards) / float(n_valid)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / float(n_valid)
    std_r = math.sqrt(max(0.0, var_r))
    if std_r < 1e-6:
        return {
            "updated": False,
            "reason": "skipped_zero_variance",
            "n_valid": n_valid,
            "mean_r": round(mean_r, 5),
            "std_r": round(std_r, 6),
            "param_delta_l2": 0.0,
        }

    # Group z_n * sign_n by seed so antithetic pairs share a single RNG regeneration per seed.
    seed_weights: dict[int, float] = defaultdict(float)
    for seed, sign, rew in valid_members:
        z_n = (float(rew) - mean_r) / (std_r + 1e-8)
        seed_weights[int(seed)] += z_n * float(sign)

    delta_l2_sq = 0.0
    inv_n = 1.0 / float(n_valid)
    for sp in specs:
        acc = torch.zeros(sp.param.shape, device=dev, dtype=torch.float32)
        for seed, w_seed in seed_weights.items():
            if w_seed == 0.0:
                continue
            eps = _sample_eps(sp.param.shape, seed, sp.idx, dev)
            acc.add_(eps, alpha=w_seed)
            del eps
        step_scale = sp.alpha * inv_n
        delta = acc * step_scale
        delta_l2_sq += float(delta.pow(2).sum().item())
        updated = sp.master_cpu.to(dev, copy=True, non_blocking=True).add_(delta)
        sp.master_cpu.copy_(updated.detach().to("cpu", dtype=torch.float32))
        sp.param.copy_(updated.to(sp.param.dtype))
        del acc, delta, updated

    return {
        "updated": True,
        "reason": "ok",
        "n_valid": n_valid,
        "mean_r": round(mean_r, 5),
        "std_r": round(std_r, 5),
        "param_delta_l2": round(math.sqrt(max(0.0, delta_l2_sq)), 6),
    }


def sample_stratified_batch(scenarios: list[dict[str, Any]], batch_size: int, rng: random.Random) -> list[dict[str, Any]]:
    """Sample a stratified bilingual batch ensuring JA and EN coverage when available."""
    if len(scenarios) <= batch_size:
        out = list(scenarios)
        rng.shuffle(out)
        return out

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sc in scenarios:
        lg = str(sc.get("lang", "ja"))
        kd = str(sc.get("kind", "unknown"))
        by_lang[lg].append(sc)
        by_bucket[(lg, kd)].append(sc)

    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()

    def _pick_from(pool: list[dict[str, Any]]) -> bool:
        cands = [x for x in pool if str(x.get("id", id(x))) not in picked_ids]
        if not cands:
            return False
        ch = rng.choice(cands)
        picked.append(ch)
        picked_ids.add(str(ch.get("id", id(ch))))
        return True

    # Guarantee JA & EN coverage when batch_size >= 2
    langs = list(by_lang.keys())
    rng.shuffle(langs)
    for lg in langs:
        if len(picked) >= batch_size:
            break
        _pick_from(by_lang[lg])

    # Rotate across (lang, kind) buckets for diversity
    buckets = list(by_bucket.keys())
    rng.shuffle(buckets)
    b_idx = 0
    while len(picked) < batch_size and buckets:
        bk = buckets[b_idx % len(buckets)]
        _pick_from(by_bucket[bk])
        b_idx += 1
        if b_idx > len(buckets) * 4 and len(picked) < batch_size:
            _pick_from(scenarios)
            if len(picked) == len(scenarios):
                break
    return picked


def heuristic_proxy_score(scenario: dict[str, Any], rollout: dict[str, Any]) -> dict[str, Any]:
    """Offline deterministic proxy rubric ONLY for `--no-judge` smoke/unit tests."""
    reply = str(rollout.get("reply", "")).strip()
    trace = rollout.get("trace", {})
    dt = trace.get("discrete_thought", [0, 0, 1])
    prov = trace.get("provenance", [1.0, 0.0, 0.0, 0.0])
    score = 5.0
    if len(reply) >= 4:
        score += 1.5
    if str(scenario.get("lang", "ja")) == "en" and any("a" <= c.lower() <= "z" for c in reply):
        score += 0.8
    elif str(scenario.get("lang", "ja")) == "ja" and any(ord(c) > 127 for c in reply):
        score += 0.8
    if dt and dt[1] in (0, 2, 3, 4, 5):
        score += 0.5
    if prov and float(prov[0]) <= 0.5 and any(w in reply.lower() for w in ("かもしれ", "かな", "推測", "might", "guess", "could")):
        score += 1.0
    return {"score": max(0.0, min(10.0, score)), "status": "scored", "reason": "offline_proxy"}


def call_pointwise_judge(
    scenario: dict[str, Any],
    rollout: dict[str, Any],
    usage: dict[str, Any],
    usage_lock: threading.Lock,
    cap_usd: float,
    *,
    no_judge: bool = False,
) -> dict[str, Any]:
    """Score one `(trace, reply)` trajectory via DeepSeek without gold answer-key leakage."""
    if no_judge:
        with usage_lock:
            usage["scored_calls"] += 1
        return heuristic_proxy_score(scenario, rollout)

    with usage_lock:
        if usage["cost_usd"] >= cap_usd:
            usage["cap_reached_calls"] += 1
            return {"score": None, "status": "cap_reached", "reason": "cap_reached"}

    hist_lines = []
    for idx, h_txt in enumerate(scenario.get("history", [])):
        sp = "相手" if idx % 2 == 0 else "モデル"
        hist_lines.append(f"{sp}: {h_txt}")
    hist_block = "\n".join(hist_lines) if hist_lines else "(会話開始)"

    user_prompt = (
        f"【言語】: {scenario.get('lang', 'ja')}\n"
        f"【課題種別】: {scenario.get('kind', 'general')}\n"
        f"【これまでの会話】:\n{hist_block}\n"
        f"【相手の直近発話】: {scenario['user']}\n\n"
        f"概念推論トレース: {json.dumps(rollout.get('trace', {}), ensure_ascii=False)}\n"
        f"モデル発話: {rollout.get('reply', '')}\n"
    )
    payload = json.dumps({
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": POINTWISE_JUDGE_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 140,
        "temperature": 0.0,
        "thinking": {"type": "disabled"},
    }).encode("utf-8")

    for attempt in range(3):
        with usage_lock:
            if usage["cost_usd"] >= cap_usd:
                usage["cap_reached_calls"] += 1
                return {"score": None, "status": "cap_reached", "reason": "cap_reached"}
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
            with usage_lock:
                usage["calls"] += 1
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            u = body.get("usage") or {}
            cost = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
            if isinstance(cost, (int, float)):
                with usage_lock:
                    usage["cost_usd"] += float(cost)
            raw = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content", "")).strip()
            s_idx, e_idx = raw.find("{"), raw.rfind("}")
            if s_idx >= 0 and e_idx > s_idx:
                parsed = json.loads(raw[s_idx:e_idx + 1])
                if "score" in parsed:
                    sc_val = float(parsed["score"])
                    with usage_lock:
                        usage["scored_calls"] += 1
                    return {
                        "score": max(0.0, min(10.0, sc_val)),
                        "status": "scored",
                        "reason": str(parsed.get("reason", "")),
                    }
        except Exception:
            time.sleep(1.5 * (attempt + 1))

    with usage_lock:
        usage["error_calls"] += 1
        usage["errors"] += 1
    return {"score": None, "status": "unjudged_error", "reason": "api_or_parse_error"}


def evaluate_population_parallel(
    members_meta: list[dict[str, Any]],
    batch_scenarios: list[dict[str, Any]],
    score_cache: dict[tuple[str, str, str], dict[str, Any]],
    usage: dict[str, Any],
    usage_lock: threading.Lock,
    cap_usd: float,
    *,
    max_workers: int = 10,
    no_judge: bool = False,
    judge_fn: Any = None,
) -> tuple[list[tuple[int, float, float]], dict[str, int]]:
    """Judge unique rollouts concurrently, enforce strict error separation, and filter antithetic pairs."""
    scorer = judge_fn or call_pointwise_judge
    unique_items: dict[tuple[str, str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    cached_hits = 0

    for mem in members_meta:
        for sc, ro in zip(batch_scenarios, mem["rollouts"]):
            key = (str(sc["id"]), json.dumps(ro["trace"], ensure_ascii=False, sort_keys=True), str(ro["reply"]).strip())
            if key in score_cache:
                cached_hits += 1
                continue
            if key not in unique_items:
                unique_items[key] = (sc, ro)

    with usage_lock:
        usage["cache_hits"] += cached_hits

    new_results: dict[tuple[str, str, str], dict[str, Any]] = {}
    if unique_items:
        keys_list = list(unique_items.keys())
        if max_workers <= 1 or len(keys_list) == 1:
            for k in keys_list:
                sc, ro = unique_items[k]
                new_results[k] = scorer(sc, ro, usage, usage_lock, cap_usd, no_judge=no_judge)
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(keys_list))) as ex:
                futs = {
                    k: ex.submit(scorer, unique_items[k][0], unique_items[k][1], usage, usage_lock, cap_usd, no_judge=no_judge)
                    for k in keys_list
                }
                for k, fut in futs.items():
                    try:
                        new_results[k] = fut.result()
                    except Exception:
                        with usage_lock:
                            usage["error_calls"] += 1
                            usage["errors"] += 1
                        new_results[k] = {"score": None, "status": "unjudged_error", "reason": "worker_exception"}

    for k, res in new_results.items():
        if res.get("status") == "scored" and res.get("score") is not None:
            if len(score_cache) >= 4096:
                score_cache.pop(next(iter(score_cache)))
            score_cache[k] = res

    def _lookup(sc: dict[str, Any], ro: dict[str, Any]) -> dict[str, Any]:
        key = (str(sc["id"]), json.dumps(ro["trace"], ensure_ascii=False, sort_keys=True), str(ro["reply"]).strip())
        if key in score_cache:
            return score_cache[key]
        return new_results.get(key, {"score": None, "status": "unjudged_error", "reason": "missing"})

    # Keep only antithetic pairs where BOTH (+sigma) and (-sigma) were fully scored on all batch scenarios.
    pair_map: dict[int, list[tuple[dict[str, Any], float | None, str]]] = defaultdict(list)
    pair_drop_reasons: dict[str, int] = defaultdict(int)
    for mem in members_meta:
        sc_vals: list[float] = []
        bad_status = "scored"
        for sc, ro in zip(batch_scenarios, mem["rollouts"]):
            res = _lookup(sc, ro)
            if res.get("status") != "scored" or res.get("score") is None:
                bad_status = str(res.get("status", "unjudged_error"))
                break
            sc_vals.append(float(res["score"]))
        mean_sc = (sum(sc_vals) / float(len(sc_vals))) if bad_status == "scored" and sc_vals else None
        pair_map[int(mem["seed"])].append((mem, mean_sc, bad_status))

    valid_members: list[tuple[int, float, float]] = []
    for seed, entries in pair_map.items():
        if len(entries) != 2:
            pair_drop_reasons["unpaired"] += 1
            continue
        (m0, s0, st0), (m1, s1, st1) = entries
        if st0 != "scored" or st1 != "scored" or s0 is None or s1 is None:
            pair_drop_reasons[st0 if st0 != "scored" else st1] += 1
            continue
        valid_members.append((seed, float(m0["sign"]), float(s0) - float(m0.get("anchor_penalty", 0.0))))
        valid_members.append((seed, float(m1["sign"]), float(s1) - float(m1.get("anchor_penalty", 0.0))))

    return valid_members, {
        "unique_rollouts": len(unique_items),
        "cache_hits": cached_hits,
        "valid_members": len(valid_members),
        "dropped_pairs_error": pair_drop_reasons.get("unjudged_error", 0),
        "dropped_pairs_cap": pair_drop_reasons.get("cap_reached", 0),
    }


def _module_fp32_state_dict(mod: torch.nn.Module, master_by_id: dict[int, torch.Tensor]) -> dict[str, torch.Tensor]:
    sd_out: dict[str, torch.Tensor] = {}
    for k, v in mod.state_dict(keep_vars=True).items():
        if id(v) in master_by_id:
            sd_out[k] = master_by_id[id(v)].clone()
        elif isinstance(v, torch.Tensor):
            sd_out[k] = v.detach().to(device="cpu", dtype=torch.float32 if v.is_floating_point() else v.dtype).clone()
        else:
            sd_out[k] = v
    return sd_out


def save_es_checkpoint(
    agent: Any,
    specs: list[ESParamSpec],
    init_dir: Path,
    out_dir: Path,
    *,
    scope: str = "full",
) -> None:
    """Save full-precision (`fp32`) LM, Embedder, Metacog and runtime core/configs to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("projector.pt", "model_config.json", "dynamic_unit_tokenizer.json", "lang_stats.json", "ltm.json"):
        src_f = init_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)
    master_by_id = {id(sp.param): sp.master_cpu for sp in specs}
    if scope == "control" and (init_dir / "model.pt").exists():
        shutil.copy2(init_dir / "model.pt", out_dir / "model.pt")
    else:
        torch.save(_module_fp32_state_dict(agent.lm, master_by_id), out_dir / "model.pt")
    torch.save(_module_fp32_state_dict(agent.embedder, master_by_id), out_dir / "embedder.pt")
    torch.save(_module_fp32_state_dict(agent.metacog, master_by_id), out_dir / "metacog.pt")
    agent.reset_conversation(clear_memory=True)
    agent.core.save(out_dir / "core")


def run_blind_head_to_head(
    agent: Any,
    val_scenarios: list[dict[str, Any]],
    pre_val_rollouts: list[dict[str, Any]],
    usage: dict[str, Any],
    cap_usd: float,
    rng: random.Random,
    *,
    no_judge: bool = False,
) -> dict[str, Any]:
    """Run blind randomized pairwise evaluation comparing current weights against cached pre-ES baseline."""
    post_wins, pre_wins, ties = 0, 0, 0
    unjudged = 0
    pre_scores: list[float] = []
    post_scores: list[float] = []
    comparisons: list[dict[str, Any]] = []
    pair_usage = {"calls": 0, "cost_usd": 0.0, "errors": 0}
    dummy_lock = threading.Lock()

    for sc, pre_c in zip(val_scenarios, pre_val_rollouts):
        post_c = _rollout_candidate(agent, sc, temperature=0.0, n_candidates=1)
        if pre_c["reply"].strip() == post_c["reply"].strip() and pre_c["trace"] == post_c["trace"]:
            ties += 1
            pre_scores.append(7.5)
            post_scores.append(7.5)
            continue
        if no_judge:
            sp_pre = heuristic_proxy_score(sc, pre_c)["score"]
            sp_post = heuristic_proxy_score(sc, post_c)["score"]
            pre_scores.append(float(sp_pre))
            post_scores.append(float(sp_post))
            if sp_post > sp_pre + 0.2:
                post_wins += 1
                win_lbl = "post_rl"
            elif sp_pre > sp_post + 0.2:
                pre_wins += 1
                win_lbl = "pre_rl"
            else:
                ties += 1
                win_lbl = "tie"
            comparisons.append({
                "id": sc["id"], "kind": sc.get("kind", ""), "status": "scored",
                "pre_reply": pre_c["reply"], "post_reply": post_c["reply"],
                "pre_score": sp_pre, "post_score": sp_post, "winner": win_lbl, "reason": "offline_proxy",
            })
            continue

        if usage["cost_usd"] >= cap_usd + 0.15:
            unjudged += 1
            continue
        swap_v = rng.random() < 0.5
        ca, cb = (post_c, pre_c) if swap_v else (pre_c, post_c)
        rem_cap = max(0.01, (cap_usd + 0.15) - float(usage["cost_usd"]))
        pair_usage["cost_usd"] = 0.0
        vd = _call_pairwise_judge(sc, ca, cb, pair_usage, rem_cap)
        with dummy_lock:
            usage["calls"] += int(pair_usage["calls"])
            usage["cost_usd"] += float(pair_usage["cost_usd"])
            usage["errors"] += int(pair_usage["errors"])
            pair_usage["calls"] = 0
            pair_usage["errors"] = 0

        if vd.get("reason") in ("cap_reached", "parse_fallback"):
            unjudged += 1
            comparisons.append({
                "id": sc["id"], "kind": sc.get("kind", ""), "status": f"unjudged:{vd.get('reason')}",
                "pre_reply": pre_c["reply"], "post_reply": post_c["reply"],
                "winner": "unjudged", "reason": vd.get("reason", ""),
            })
            continue

        s_pre = float(vd["score_2"] if swap_v else vd["score_1"])
        s_post = float(vd["score_1"] if swap_v else vd["score_2"])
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
        comparisons.append({
            "id": sc["id"],
            "kind": sc.get("kind", ""),
            "status": "scored",
            "pre_reply": pre_c["reply"],
            "post_reply": post_c["reply"],
            "pre_score": s_pre,
            "post_score": s_post,
            "winner": win_lbl,
            "reason": vd.get("reason", ""),
        })

    n_judged = post_wins + pre_wins + ties
    n_decisive = max(1, post_wins + pre_wins)
    return {
        "total": len(val_scenarios),
        "judged": n_judged,
        "unjudged": unjudged,
        "post_rl_wins": post_wins,
        "pre_rl_wins": pre_wins,
        "ties": ties,
        "decisive_win_rate": round(post_wins / float(n_decisive), 4),
        "non_loss_rate": round((post_wins + ties) / float(max(1, n_judged)), 4),
        "mean_score_before": round(sum(pre_scores) / float(max(1, len(pre_scores))), 4),
        "mean_score_after": round(sum(post_scores) / float(max(1, len(post_scores))), 4),
        "comparisons": comparisons,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="data_jpn_v2/perturbation_rl_prompts_v6_0.json")
    ap.add_argument("--extra-prompts", default="", help="Optional additional JSON prompts file (`train`/`val`)")
    ap.add_argument("--personality-seed-file", default="", help="Optional JSON/text file seeded into LAYER_PERSONALITY")
    ap.add_argument("--anchor-sft-cache", default="", help="Optional Stage 4 cache (.pt) for forward-only anti-forgetting anchor")
    ap.add_argument("--anchor-chat-n", type=int, default=24)
    ap.add_argument("--anchor-ep-n", type=int, default=24)
    ap.add_argument("--anchor-micro-batch", type=int, default=8)
    ap.add_argument("--lambda-chat", type=float, default=8.0)
    ap.add_argument("--lambda-epistemic", type=float, default=10.0)
    ap.add_argument("--scope", choices=("full", "control"), default="full")
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--pop-size", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=0.001)
    ap.add_argument("--alpha", type=float, default=5e-4)
    ap.add_argument("--sigma-mc", type=float, default=0.003)
    ap.add_argument("--alpha-mc", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--val-limit", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--max-workers", type=int, default=10)
    ap.add_argument("--cap-usd", type=float, default=0.35)
    ap.add_argument("--fp16-lm", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    if args.pop_size < 4 or args.pop_size % 2 != 0:
        raise ValueError("--pop-size must be an even integer >= 4 for antithetic ES")

    t0 = time.time()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_dir = ROOT / args.init_from
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    agent = UnifiedProtoMindChat.load(init_dir, device="cpu")
    if args.fp16_lm and dev.type == "cuda":
        agent.lm.half()
        if args.scope == "full":
            agent.embedder.half()
    elif args.bf16 and dev.type == "cuda":
        agent.lm.to(torch.bfloat16)
        if args.scope == "full":
            agent.embedder.to(torch.bfloat16)
    agent.lm.to(dev).eval()
    agent.projector.to(dev).eval()
    agent.embedder.to(dev).eval()
    agent.metacog.to(dev).eval()
    agent.device = dev

    for mod in (agent.lm, agent.projector, agent.embedder, agent.metacog):
        for p in mod.parameters():
            p.requires_grad_(False)

    if args.personality_seed_file:
        pf = ROOT / args.personality_seed_file
        if pf.exists():
            if pf.suffix.lower() == ".json":
                pf_obj = json.loads(pf.read_text(encoding="utf-8"))
                for pf_txt in pf_obj.get("personality_seed", []):
                    agent.load_personality(str(pf_txt), doc_id="personality_seed")
            else:
                agent.load_personality(pf.read_text(encoding="utf-8"), doc_id="personality_seed")
            agent.reset_conversation(clear_memory=True)

    specs = collect_target_specs(
        agent,
        scope=args.scope,
        sigma=args.sigma,
        alpha=args.alpha,
        sigma_mc=args.sigma_mc,
        alpha_mc=args.alpha_mc,
    )
    total_opt_params = sum(sp.param.numel() for sp in specs)
    print(
        f"[ES-at-Scale] scope={args.scope} params={total_opt_params:,} ({len(specs)} tensors) "
        f"N={args.pop_size} T={args.iterations} B={args.batch_size} "
        f"sigma={args.sigma} alpha={args.alpha} dev={dev} dtype={next(agent.lm.parameters()).dtype} "
        f"ltm_layers={agent.core.ltm.layer_counts()}",
        flush=True,
    )

    prompts_data = json.loads((ROOT / args.prompts).read_text(encoding="utf-8"))
    train_scenarios: list[dict[str, Any]] = list(prompts_data["train"])
    val_scenarios: list[dict[str, Any]] = list(prompts_data["val"])
    if args.extra_prompts:
        ep_data = json.loads((ROOT / args.extra_prompts).read_text(encoding="utf-8"))
        train_scenarios.extend(list(ep_data.get("train", [])))
        val_scenarios.extend(list(ep_data.get("val", [])))
    val_scenarios = val_scenarios[: args.val_limit]

    chat_anchor_batches: list[dict[str, torch.Tensor]] = []
    ep_anchor_batches: list[dict[str, torch.Tensor]] = []
    base_chat_nll: float | None = None
    base_ep_nll: float | None = None
    if args.anchor_sft_cache:
        cache_p = ROOT / args.anchor_sft_cache
        if cache_p.exists():
            pad_id = int(agent.vocab.stoi.get("<pad>", 0))
            desk_mode_flag = bool(getattr(agent.embedder, "desk_mode", False))
            chat_anchor_batches, ep_anchor_batches = build_anchor_batches(
                cache_p,
                pad_id,
                int(agent.lm.ctx),
                dev,
                chat_n=args.anchor_chat_n,
                ep_n=args.anchor_ep_n,
                micro_batch=args.anchor_micro_batch,
                seed=args.seed,
                desk_mode=desk_mode_flag,
            )
            base_chat_nll = eval_anchor_nll(agent, chat_anchor_batches)
            base_ep_nll = eval_anchor_nll(agent, ep_anchor_batches)
            print(
                f"[ES-at-Scale] Anti-forgetting anchor initialized: "
                f"base_chat_nll={base_chat_nll} base_ep_nll={base_ep_nll} "
                f"(lambda_chat={args.lambda_chat}, lambda_ep={args.lambda_epistemic})",
                flush=True,
            )

    pre_cache_p = out_dir / "_pre_val_rollouts.pt"
    if pre_cache_p.exists():
        pre_val_rollouts = torch.load(pre_cache_p, map_location="cpu", weights_only=False)
    else:
        pre_val_rollouts = [_rollout_candidate(agent, sc, temperature=0.0, n_candidates=1) for sc in val_scenarios]
        torch.save(pre_val_rollouts, pre_cache_p)

    usage: dict[str, Any] = {
        "calls": 0,
        "scored_calls": 0,
        "error_calls": 0,
        "cap_reached_calls": 0,
        "cache_hits": 0,
        "cost_usd": 0.0,
        "errors": 0,
    }
    usage_lock = threading.Lock()
    score_cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    iter_logs: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    best_val_key: tuple[float, int, float] = (-1e9, -10**9, -1e9)
    best_masters: list[torch.Tensor] | None = None
    best_val_report: dict[str, Any] | None = None
    iterations_updated = 0

    for it in range(1, args.iterations + 1):
        with usage_lock:
            cur_cost = float(usage["cost_usd"])
        if not args.no_judge and cur_cost >= args.cap_usd:
            print(f"[ES-at-Scale] Cost cap ${args.cap_usd:.4f} reached at iter {it}; stopping cleanly.", flush=True)
            break

        it_t0 = time.time()
        batch = sample_stratified_batch(train_scenarios, args.batch_size, rng)
        n_pairs = args.pop_size // 2
        members_meta: list[dict[str, Any]] = []

        roll_t0 = time.time()
        try:
            for p_idx in range(n_pairs):
                seed_m = int(args.seed + it * 1009 + p_idx * 37)
                for sign in (1.0, -1.0):
                    apply_perturbed_weights(specs, seed_m, sign, dev)
                    rollouts = [
                        _es_rollout_candidate(agent, sc, max_new_tokens=args.max_new_tokens, fast_greedy=True)
                        for sc in batch
                    ]
                    mem_chat = eval_anchor_nll(agent, chat_anchor_batches) if chat_anchor_batches else None
                    mem_ep = eval_anchor_nll(agent, ep_anchor_batches) if ep_anchor_batches else None
                    a_pen = compute_anchor_penalty(
                        mem_chat,
                        base_chat_nll,
                        mem_ep,
                        base_ep_nll,
                        args.lambda_chat,
                        args.lambda_epistemic,
                    )
                    members_meta.append({
                        "seed": seed_m,
                        "sign": sign,
                        "rollouts": rollouts,
                        "anchor_penalty": a_pen,
                    })
        finally:
            restore_base_weights(specs, dev)
        roll_sec = time.time() - roll_t0

        valid_members, eval_stats = evaluate_population_parallel(
            members_meta,
            batch,
            score_cache,
            usage,
            usage_lock,
            args.cap_usd,
            max_workers=args.max_workers,
            no_judge=args.no_judge,
        )
        upd = apply_es_update(specs, valid_members, dev)
        if upd["updated"]:
            iterations_updated += 1
        cur_chat_nll = eval_anchor_nll(agent, chat_anchor_batches) if chat_anchor_batches else None
        cur_ep_nll = eval_anchor_nll(agent, ep_anchor_batches) if ep_anchor_batches else None
        d_chat_nll = round(cur_chat_nll - base_chat_nll, 5) if (cur_chat_nll is not None and base_chat_nll is not None) else None
        d_ep_nll = round(cur_ep_nll - base_ep_nll, 5) if (cur_ep_nll is not None and base_ep_nll is not None) else None
        nll_gate_ok = (
            (d_chat_nll is None or d_chat_nll <= 0.08)
            and (d_ep_nll is None or d_ep_nll <= 0.08)
        )

        it_sec = time.time() - it_t0
        log_row = {
            "iter": it,
            "batch_ids": [sc["id"] for sc in batch],
            "batch_langs": [sc.get("lang", "ja") for sc in batch],
            "rollout_sec": round(roll_sec, 2),
            "sec_per_member": round(roll_sec / float(len(members_meta)), 3),
            "total_sec": round(it_sec, 2),
            "cost_usd": round(float(usage["cost_usd"]), 4),
            "cur_chat_nll": round(cur_chat_nll, 5) if cur_chat_nll is not None else None,
            "cur_ep_nll": round(cur_ep_nll, 5) if cur_ep_nll is not None else None,
            "d_chat_nll": d_chat_nll,
            "d_ep_nll": d_ep_nll,
            "mean_anchor_penalty": round(sum(float(m["anchor_penalty"]) for m in members_meta) / float(len(members_meta)), 5),
            **eval_stats,
            **upd,
        }
        iter_logs.append(log_row)
        print(
            f"[ES-at-Scale] iter {it}/{args.iterations} updated={upd['updated']} "
            f"mean_R={upd['mean_r']} std_R={upd['std_r']} uniq={eval_stats['unique_rollouts']} "
            f"hit={eval_stats['cache_hits']} dL2={upd['param_delta_l2']} "
            f"dNLL=({d_chat_nll},{d_ep_nll}) ({log_row['sec_per_member']:.2f}s/mem, {it_sec:.1f}s) cost=${usage['cost_usd']:.4f}",
            flush=True,
        )

        if args.eval_every > 0 and (it % args.eval_every == 0 or it == args.iterations):
            v_rep = run_blind_head_to_head(
                agent, val_scenarios, pre_val_rollouts, usage, args.cap_usd, rng, no_judge=args.no_judge
            )
            v_rep["iter"] = it
            v_rep["nll_gate_ok"] = nll_gate_ok
            val_history.append({k: v for k, v in v_rep.items() if k != "comparisons"})
            print(
                f"[ES-at-Scale] val@iter{it}: wins={v_rep['post_rl_wins']} losses={v_rep['pre_rl_wins']} "
                f"ties={v_rep['ties']} unjudged={v_rep['unjudged']} "
                f"decisive={v_rep['decisive_win_rate']} non_loss={v_rep['non_loss_rate']} "
                f"score={v_rep['mean_score_before']}->{v_rep['mean_score_after']} nll_ok={nll_gate_ok}",
                flush=True,
            )
            val_gain = round(float(v_rep["mean_score_after"]) - float(v_rep["mean_score_before"]), 6)
            net_wins = int(v_rep["post_rl_wins"]) - int(v_rep["pre_rl_wins"])
            val_key = (val_gain, net_wins, float(v_rep["mean_score_after"]))
            if nll_gate_ok and val_key >= best_val_key:
                best_val_key = val_key
                best_masters = [sp.master_cpu.clone() for sp in specs]
                best_val_report = v_rep
                save_es_checkpoint(agent, specs, init_dir, out_dir, scope=args.scope)

    if not val_history:
        v_rep = run_blind_head_to_head(
            agent, val_scenarios, pre_val_rollouts, usage, args.cap_usd, rng, no_judge=args.no_judge
        )
        v_rep["iter"] = len(iter_logs)
        val_history.append({k: v for k, v in v_rep.items() if k != "comparisons"})
        best_val_report = v_rep
        save_es_checkpoint(agent, specs, init_dir, out_dir, scope=args.scope)
    elif best_masters is not None:
        for sp, bm in zip(specs, best_masters):
            sp.master_cpu.copy_(bm)
        restore_base_weights(specs, dev)
        save_es_checkpoint(agent, specs, init_dir, out_dir, scope=args.scope)

    final_val = best_val_report or {}
    val_h2h = {
        "total": final_val.get("total", len(val_scenarios)),
        "judged": final_val.get("judged", 0),
        "unjudged": final_val.get("unjudged", 0),
        "post_rl_wins": final_val.get("post_rl_wins", 0),
        "pre_rl_wins": final_val.get("pre_rl_wins", 0),
        "ties": final_val.get("ties", 0),
        "decisive_win_rate": final_val.get("decisive_win_rate", 0.0),
        "non_loss_rate": final_val.get("non_loss_rate", 1.0),
        "mean_score_before": final_val.get("mean_score_before", 0.0),
        "mean_score_after": final_val.get("mean_score_after", 0.0),
    }
    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 1)
        if dev.type == "cuda"
        else 0.0
    )
    report = {
        "algorithm": "ES-at-Scale (arXiv:2509.24372)",
        "init_from": args.init_from,
        "out_dir": args.out,
        "scope": args.scope,
        "optimizable_params": total_opt_params,
        "optimizable_tensors": len(specs),
        "population_size": args.pop_size,
        "batch_size": args.batch_size,
        "sigma": args.sigma,
        "alpha": args.alpha,
        "sigma_mc": args.sigma_mc,
        "alpha_mc": args.alpha_mc,
        "iterations_run": len(iter_logs),
        "iterations_updated": iterations_updated,
        "diff_pairs_updated": iterations_updated,
        "base_chat_nll": round(base_chat_nll, 5) if base_chat_nll is not None else None,
        "base_ep_nll": round(base_ep_nll, 5) if base_ep_nll is not None else None,
        "ltm_layer_counts": agent.core.ltm.layer_counts(),
        "calibration_scale_after": round(float(agent.metacog.calibration_scale.item()), 5),
        "peak_vram_mb": peak_vram_mb,
        "sec": round(time.time() - t0, 1),
        "judge_usage": {
            "calls": int(usage["calls"]),
            "scored_calls": int(usage["scored_calls"]),
            "error_calls": int(usage["error_calls"]),
            "cap_reached_calls": int(usage["cap_reached_calls"]),
            "cache_hits": int(usage["cache_hits"]),
            "cost_usd": round(float(usage["cost_usd"]), 4),
            "errors": int(usage["errors"]),
        },
        "val_head_to_head": val_h2h,
        "val_history": val_history,
        "val_comparisons": (final_val.get("comparisons") or [])[:16],
        "iter_logs": iter_logs,
    }
    (out_dir / "es_at_scale_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "perturbation_rl_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"DONE ES-at-Scale: updated={iterations_updated}/{len(iter_logs)} peak_vram={peak_vram_mb}MB "
        f"val={json.dumps(val_h2h, ensure_ascii=False)} cost=${report['judge_usage']['cost_usd']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
