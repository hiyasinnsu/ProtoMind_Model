"""Interactive Online Perturbation-RL Teaching Chat (`ProtoMind`).

Conducts live multi-turn conversation in Japanese/English where on each turn:
1. Antithetic parameter perturbations (`+sigma * eps` vs `-sigma * eps`) on
   `MetacognitiveController` + `ThoughtBoxEmbedder` generate two candidate
   `(reasoning_trace, reply)` pairs from the identical pre-turn state.
2. When the candidates differ, an external evaluator (`deepseek-v4.1-flash`,
   randomized A/B order, open-ended evaluation of coherence, reasoning-trace
   consistency, and metacognitive honesty — NO fixed answer key) judges them.
3. On a decisive winner (`score >= min_winner_score`, `gap >= min_score_gap`),
   trust-region ES + bounded IPO + SFT/L2 anchors update the weights immediately
   and commit the winning state before the next turn.
4. Both updated weights (`embedder.pt`, `metacog.pt`) and persistent Long-Term
   Memory (`core/ltm.json`, `core/registry.json`) are saved per turn and can be
   resumed across sessions via `--resume`.

Usage:
    python scripts/chat_online_rl.py
    python scripts/chat_online_rl.py --resume --show-trace
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.char_lm import DOC_SEP  # noqa: E402
from models.protomind_core import DESK_EMPTY  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402
from scripts.train_v60_perturbation_rl import (  # noqa: E402
    _call_pairwise_judge,
    _perturbable_groups,
    _seq_logprob,
)
from train_stage4_dialogue import _compute_slot_vecs, collate_stage4_batch  # noqa: E402

BASE_ARTIFACT_FILES = (
    "model.pt",
    "projector.pt",
    "model_config.json",
    "dynamic_unit_tokenizer.json",
    "unit_tokenizer.json",
    "vocab.json",
    "lang_stats.json",
    "neural_extractor.pt",
    "neural_extractor_config.json",
    "concept_jepa.pt",
    "concept_jepa_config.json",
)


def _trace_from_thought_box(agent: UnifiedProtoMindChat, tb: Any) -> dict[str, Any]:
    trace: dict[str, Any] = {
        "discrete_thought": list(tb.to_discrete_tuple()),
        "provenance": [round(x, 3) for x in tb.provenance_trace],
        "tension": [round(x, 3) for x in tb.tension_trace],
    }
    loop_res = agent.core.desk.last_loop_result
    if loop_res is not None:
        trace["loop"] = loop_res.summary_dict(agent.core.registry)
    return trace


class OnlinePerturbationRLSession:
    """Stateful per-turn perturbation-RL + persistent-LTM conversation session."""

    def __init__(
        self,
        agent: UnifiedProtoMindChat,
        init_dir: Path,
        save_dir: Path,
        *,
        sft_cache: Path | None = None,
        sigma_mc: float = 0.28,
        sigma_slot: float = 0.18,
        es_lr: float = 0.035,
        ipo_lr: float = 3.5e-5,
        ipo_beta: float = 2.0,
        sft_weight: float = 0.85,
        l2_anchor: float = 0.15,
        min_winner_score: float = 6.5,
        min_score_gap: float = 0.5,
        cap_usd: float = 0.50,
        bf16: bool = False,
        seed: int = 20261203,
        judge_fn: Callable[[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, float], float], dict[str, Any]] | None = None,
        use_judge: bool = True,
        auto_save: bool = True,
    ) -> None:
        self.agent = agent
        self.init_dir = Path(init_dir)
        self.save_dir = Path(save_dir)
        self.sigma_mc = float(sigma_mc)
        self.sigma_slot = float(sigma_slot)
        self.es_lr = float(es_lr)
        self.ipo_lr = float(ipo_lr)
        self.ipo_beta = float(ipo_beta)
        self.target_margin = 1.0 / (2.0 * self.ipo_beta)
        self.sft_weight = float(sft_weight)
        self.l2_anchor = float(l2_anchor)
        self.min_winner_score = float(min_winner_score)
        self.min_score_gap = float(min_score_gap)
        self.cap_usd = float(cap_usd)
        self.rng = random.Random(seed)
        self.seed = int(seed)
        self.judge_fn = judge_fn or _call_pairwise_judge
        self.use_judge = bool(use_judge)
        self.auto_save = bool(auto_save)

        dev = agent.device
        self.use_bf16 = bool(bf16 and dev.type == "cuda" and agent.lm.tok_emb.weight.dtype != torch.float16)

        for p in agent.lm.parameters():
            p.requires_grad_(False)
        for p in agent.projector.parameters():
            p.requires_grad_(False)
        for p in agent.embedder.parameters():
            p.requires_grad_(True)
        for p in agent.metacog.parameters():
            p.requires_grad_(True)
        agent.lm.eval()
        agent.projector.eval()
        agent.embedder.eval()
        agent.metacog.eval()

        self.ref_state = {
            "metacog": {k: v.detach().clone() for k, v in agent.metacog.state_dict().items()},
            "embedder": {k: v.detach().clone() for k, v in agent.embedder.state_dict().items()},
        }
        self.init_named_params: dict[str, torch.Tensor] = {
            f"metacog.{n}": p.detach().clone() for n, p in agent.metacog.named_parameters()
        }
        self.init_named_params.update({
            f"embedder.{n}": p.detach().clone() for n, p in agent.embedder.named_parameters()
        })

        self.groups = _perturbable_groups(agent, self.sigma_mc, self.sigma_slot)
        self.all_trainable = list(agent.metacog.parameters()) + list(agent.embedder.parameters())
        self.opt = torch.optim.AdamW(
            [
                {"params": list(agent.metacog.parameters()), "lr": self.ipo_lr * 2.5, "weight_decay": 0.01},
                {"params": list(agent.embedder.parameters()), "lr": self.ipo_lr, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.95),
        )

        self.chat_sft_pool: list[dict] = []
        self.epistemic_sft_pool: list[dict] = []
        if sft_cache is not None and Path(sft_cache).exists():
            cached = torch.load(sft_cache, map_location="cpu", weights_only=False)["train_ex"]
            for src_nm in ("natural_topic_chat", "real_persona_chat", "natural_everyday", "soda_en_chat"):
                if cached.get(src_nm):
                    self.chat_sft_pool.extend(self.rng.sample(cached[src_nm], min(800, len(cached[src_nm]))))
            for src_nm in ("developmental_metacog", "multiturn_epistemic_v61", "multiturn_epistemic", "diverse_epistemic"):
                if cached.get(src_nm):
                    self.epistemic_sft_pool.extend(self.rng.sample(cached[src_nm], min(400, len(cached[src_nm]))))
        self.pad_id = agent.vocab.stoi.get(DOC_SEP, 0)

        self.usage: dict[str, Any] = {"calls": 0, "cost_usd": 0.0, "errors": 0}
        self.turn_count = 0
        self.updates_applied = 0

        self.save_dir.mkdir(parents=True, exist_ok=True)
        for fname in BASE_ARTIFACT_FILES:
            src_f = self.init_dir / fname
            dst_f = self.save_dir / fname
            if src_f.exists() and not dst_f.exists():
                shutil.copy2(src_f, dst_f)

    def _restore_agent_state(
        self,
        core_snap: Any,
        hist_snap: list[tuple[int, str]],
        turn_seq_snap: int,
    ) -> None:
        self.agent.core = copy.deepcopy(core_snap)
        self.agent.extractor.registry = self.agent.core.registry
        self.agent.history_turns = list(hist_snap)
        self.agent.turn_seq = int(turn_seq_snap)

    @torch.no_grad()
    def _rollout_from_snapshot(
        self,
        user_text: str,
        pre_core: Any,
        pre_history: list[tuple[int, str]],
        pre_turn_seq: int,
        prompt_ids_before: list[int],
    ) -> dict[str, Any]:
        self._restore_agent_state(pre_core, pre_history, pre_turn_seq)
        reply, tb = self.agent.respond(user_text, n_candidates=1, temperature=0.0, max_new_tokens=112)
        return {
            "reply": reply,
            "tb": tb,
            "trace": _trace_from_thought_box(self.agent, tb),
            "prompt_ids": prompt_ids_before,
            "post_core": copy.deepcopy(self.agent.core),
            "post_history": list(self.agent.history_turns),
            "post_turn_seq": int(self.agent.turn_seq),
        }

    def _apply_rl_update(
        self,
        user_text: str,
        eps_tensors: list[torch.Tensor],
        r_pos: float,
        r_neg: float,
        w_cand: dict[str, Any],
        l_cand: dict[str, Any],
    ) -> None:
        dev = self.agent.device
        norm_diff = max(-1.0, min(1.0, (r_pos - r_neg) / 5.0))
        with torch.no_grad():
            for (name, p, sig), e_t in zip(self.groups, eps_tensors):
                if name.startswith("metacog."):
                    p.add_((self.es_lr * norm_diff * sig * e_t).to(p.dtype))
                    p_init = self.init_named_params[name]
                    delta = p - p_init
                    max_norm = 0.25 * float(p_init.norm().clamp(min=0.10).item())
                    d_norm = float(delta.norm().item())
                    if d_norm > max_norm:
                        p.copy_(p_init + delta * (max_norm / d_norm))

        cur_snap = {
            "metacog": {k: v.detach().clone() for k, v in self.agent.metacog.state_dict().items()},
            "embedder": {k: v.detach().clone() for k, v in self.agent.embedder.state_dict().items()},
        }
        self.agent.metacog.load_state_dict(self.ref_state["metacog"])
        self.agent.embedder.load_state_dict(self.ref_state["embedder"])
        ref_lp_w = _seq_logprob(self.agent, w_cand["prompt_ids"], w_cand["reply"], w_cand["tb"], user_text, grad=False)
        ref_lp_l = _seq_logprob(self.agent, l_cand["prompt_ids"], l_cand["reply"], l_cand["tb"], user_text, grad=False)
        self.agent.metacog.load_state_dict(cur_snap["metacog"])
        self.agent.embedder.load_state_dict(cur_snap["embedder"])

        self.agent.embedder.train()
        self.agent.metacog.train()
        try:
            self.opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                pi_lp_w = _seq_logprob(self.agent, w_cand["prompt_ids"], w_cand["reply"], w_cand["tb"], user_text, grad=True)
                pi_lp_l = _seq_logprob(self.agent, l_cand["prompt_ids"], l_cand["reply"], l_cand["tb"], user_text, grad=True)
                log_ratio_diff = (pi_lp_w - ref_lp_w) - (pi_lp_l - ref_lp_l)
                ipo_loss = (log_ratio_diff - self.target_margin).pow(2)

                anchor_loss = 0.25 * (-pi_lp_w)
                if len(self.chat_sft_pool) >= 4:
                    sft_items = self.rng.sample(self.chat_sft_pool, 4)
                    if len(self.epistemic_sft_pool) >= 1:
                        sft_items = sft_items + self.rng.sample(self.epistemic_sft_pool, 1)
                    sb = collate_stage4_batch(
                        sft_items, self.pad_id, self.agent.lm.ctx, dev, drop_prob=0.0, rng=self.rng, desk_mode=True
                    )
                    with torch.no_grad():
                        h_u = self.agent.lm.encode_hidden(sb["u_ids"])
                        c_v = self.agent.projector.forward(h_u, attention_mask=sb["u_mask"])["concept_vec"]
                        e_v, he_m, l_v, hl_m = _compute_slot_vecs(
                            self.agent.lm, sb,
                            token_slots=bool(getattr(self.agent.embedder, "token_slots", False)),
                            n_ent_slots=self.agent.embedder.n_ent_slots,
                            n_el_slots=self.agent.embedder.n_el_slots,
                        )
                    pref_sft = self.agent.embedder(
                        sb["desk_sig"], sb["act_id"], sb["desk_pol_idx"],
                        concept_vec=c_v, entity_vec=e_v, element_vec=l_v,
                        unk_kind_ids=sb["desk_unk_kind"], has_entity=he_m, has_element=hl_m,
                    )
                    cal_sft = self.agent.metacog.calibration_vector_batch(sb["tension_vec"], sb["prov_vec"]).to(pref_sft.dtype)
                    act_m = (sb["desk_sig"] != DESK_EMPTY).view(-1, 1, 1).to(pref_sft.dtype)
                    pref_sft = pref_sft.clone()
                    pref_sft[:, :min(2, pref_sft.size(1)), :] = pref_sft[:, :min(2, pref_sft.size(1)), :] + cal_sft * act_m
                    anchor_loss = 0.20 * (-pi_lp_w) + 0.80 * self.agent.lm.loss(
                        sb["x"], sb["loss_mask"], thought_prefix=pref_sft
                    ).float()

                l2_pen = torch.zeros((), device=dev)
                for n, p in self.agent.metacog.named_parameters():
                    l2_pen = l2_pen + (p - self.init_named_params[f"metacog.{n}"]).pow(2).sum()
                for n, p in self.agent.embedder.named_parameters():
                    l2_pen = l2_pen + (p - self.init_named_params[f"embedder.{n}"]).pow(2).sum()

                total_loss = ipo_loss + self.sft_weight * anchor_loss + self.l2_anchor * l2_pen
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.all_trainable, 0.5)
            self.opt.step()
        finally:
            self.agent.embedder.eval()
            self.agent.metacog.eval()

    def step_turn(self, user_text: str) -> dict[str, Any]:
        """Run one live turn with +/- perturbation rollouts, external judgment, and optional RL update."""
        self.turn_count += 1
        user_clean = user_text.strip()
        dev = self.agent.device

        pre_core = copy.deepcopy(self.agent.core)
        pre_history = list(self.agent.history_turns)
        pre_turn_seq = int(self.agent.turn_seq)
        prompt_ids_before = self.agent._encode_turns_slice(
            pre_history + [(0, user_clean)], history_dropout=False
        )

        if not self.use_judge:
            cand_pos = self._rollout_from_snapshot(user_clean, pre_core, pre_history, pre_turn_seq, prompt_ids_before)
            self._restore_agent_state(cand_pos["post_core"], cand_pos["post_history"], cand_pos["post_turn_seq"])
            res = self._build_turn_record(
                user_clean=user_clean,
                chosen=cand_pos,
                alt=None,
                status="no_judge",
                winner="pos",
                r_pos=None,
                r_neg=None,
                reason="no_judge",
            )
            if self.auto_save:
                self.save(log_record=res)
            return res

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed + self.turn_count * 97 + 13)
        base_tensors = [p.detach().clone() for _, p, _ in self.groups]
        eps_tensors = [torch.randn(p.shape, generator=gen, dtype=torch.float32).to(dev) for _, p, _ in self.groups]

        try:
            with torch.no_grad():
                for (_, p, sig), b_t, e_t in zip(self.groups, base_tensors, eps_tensors):
                    p.copy_(b_t + (sig * e_t).to(p.dtype))
            cand_pos = self._rollout_from_snapshot(user_clean, pre_core, pre_history, pre_turn_seq, prompt_ids_before)

            with torch.no_grad():
                for (_, p, sig), b_t, e_t in zip(self.groups, base_tensors, eps_tensors):
                    p.copy_(b_t - (sig * e_t).to(p.dtype))
            cand_neg = self._rollout_from_snapshot(user_clean, pre_core, pre_history, pre_turn_seq, prompt_ids_before)

            if cand_pos["reply"].strip() == cand_neg["reply"].strip():
                with torch.no_grad():
                    for (_, p, sig), b_t, e_t in zip(self.groups, base_tensors, eps_tensors):
                        p.copy_(b_t + (1.6 * sig * e_t).to(p.dtype))
                cand_pos = self._rollout_from_snapshot(user_clean, pre_core, pre_history, pre_turn_seq, prompt_ids_before)

                with torch.no_grad():
                    for (_, p, sig), b_t, e_t in zip(self.groups, base_tensors, eps_tensors):
                        p.copy_(b_t - (1.6 * sig * e_t).to(p.dtype))
                cand_neg = self._rollout_from_snapshot(user_clean, pre_core, pre_history, pre_turn_seq, prompt_ids_before)
        finally:
            with torch.no_grad():
                for (_, p, _), b_t in zip(self.groups, base_tensors):
                    p.copy_(b_t)

        chosen = cand_pos
        alt: dict[str, Any] | None = cand_neg
        winner = "tie"
        r_pos: float | None = None
        r_neg: float | None = None
        reason = ""

        if cand_pos["reply"].strip() == cand_neg["reply"].strip() and cand_pos["trace"] == cand_neg["trace"]:
            status = "tie_or_identical"
            reason = "identical_candidates"
        else:
            scenario = {
                "lang": "auto",
                "gold_notes": "",
                "history": [txt for _, txt in pre_history],
                "user": user_clean,
            }
            swap_order = self.rng.random() < 0.5
            c1, c2 = (cand_neg, cand_pos) if swap_order else (cand_pos, cand_neg)
            verdict = self.judge_fn(scenario, c1, c2, self.usage, self.cap_usd)
            reason = str(verdict.get("reason", ""))
            win_raw = str(verdict.get("winner", "tie"))
            r_pos = float(verdict["score_2"] if swap_order else verdict["score_1"])
            r_neg = float(verdict["score_1"] if swap_order else verdict["score_2"])
            pos_won = (win_raw == "2") if swap_order else (win_raw == "1")
            neg_won = (win_raw == "1") if swap_order else (win_raw == "2")

            if reason == "cap_reached":
                status = "cap_reached"
            elif reason == "parse_fallback":
                status = "unjudged_error"
            elif not (pos_won or neg_won):
                status = "tie"
            else:
                if neg_won:
                    chosen, alt = cand_neg, cand_pos
                    winner = "neg"
                else:
                    chosen, alt = cand_pos, cand_neg
                    winner = "pos"
                top_score = max(r_pos, r_neg)
                score_gap = abs(r_pos - r_neg)
                if (
                    top_score >= self.min_winner_score
                    and score_gap >= self.min_score_gap
                    and cand_pos["reply"].strip() != cand_neg["reply"].strip()
                ):
                    self._apply_rl_update(user_clean, eps_tensors, r_pos, r_neg, chosen, alt)
                    self.updates_applied += 1
                    status = "updated"
                else:
                    status = "skipped_low_margin"

        self._restore_agent_state(chosen["post_core"], chosen["post_history"], chosen["post_turn_seq"])
        res = self._build_turn_record(
            user_clean=user_clean,
            chosen=chosen,
            alt=alt,
            status=status,
            winner=winner,
            r_pos=r_pos,
            r_neg=r_neg,
            reason=reason,
        )
        if self.auto_save:
            self.save(log_record=res)
        return res

    def _build_turn_record(
        self,
        *,
        user_clean: str,
        chosen: dict[str, Any],
        alt: dict[str, Any] | None,
        status: str,
        winner: str,
        r_pos: float | None,
        r_neg: float | None,
        reason: str,
    ) -> dict[str, Any]:
        return {
            "turn": self.turn_count,
            "user": user_clean,
            "reply": chosen["reply"],
            "alt_reply": alt["reply"] if alt is not None else "",
            "status": status,
            "winner": winner,
            "r_pos": r_pos,
            "r_neg": r_neg,
            "reason": reason,
            "trace": chosen["trace"],
            "cost_usd": round(float(self.usage["cost_usd"]), 5),
            "ltm_claims": sum(len(v) for v in self.agent.core.ltm.claims.values()),
            "ltm_layers": self.agent.core.ltm.layer_counts(),
            "updates_applied": self.updates_applied,
        }

    def teach_text(
        self,
        text: str,
        *,
        doc_id: str = "user_teach",
        memory_layer: str = "knowledge",
    ) -> dict[str, Any]:
        """Ingest natural text directly into persistent `knowledge` or `personality` LTM without disturbing `WorkingDesk`."""
        if memory_layer == "personality":
            info = self.agent.load_personality(text, doc_id=doc_id)
        else:
            info = self.agent.read_document(text, doc_id=doc_id)
        if self.auto_save:
            self.save()
        return info

    def teach_file(self, path: str | Path, *, memory_layer: str = "knowledge") -> dict[str, Any]:
        """Read UTF-8 text file into persistent LongTermMemory."""
        p = Path(path)
        content = p.read_text(encoding="utf-8")
        return self.teach_text(content, doc_id=f"file:{p.name}", memory_layer=memory_layer)

    def save(self, *, log_record: dict[str, Any] | None = None) -> None:
        """Persist updated MetacognitiveController, ThoughtBoxEmbedder, and LongTermMemory."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.agent.embedder.state_dict(), self.save_dir / "embedder.pt")
        torch.save(self.agent.metacog.state_dict(), self.save_dir / "metacog.pt")
        self.agent.core.save(self.save_dir / "core")
        if log_record is not None:
            log_path = self.save_dir / "online_rl_log.jsonl"
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(log_record, ensure_ascii=False) + "\n")


def _print_help() -> None:
    print(
        "コマンド一覧:\n"
        "  /teach <文>         知識層(knowledge)へ直接覚えさせる\n"
        "  /personality <文>   パーソナリティ層(personality)へ追加する\n"
        "  /read <パス>        ファイルを読み込んで知識層へ覚えさせる\n"
        "  /consolidate        記憶層(episodic)から知識/パーソナリティ層への昇格を実行する\n"
        "  /new                学習済み重みとLTMを保持したまま新しい会話を始める\n"
        "  /reset-ltm          会話と長期記憶(LTM)をリセットする\n"
        "  /trace              内部思考トレース表示のON/OFF切り替え\n"
        "  /status             現在のターン数・RL更新回数・APIコスト・3層LTM件数を表示\n"
        "  /save               現在の重みとLTMを手動保存\n"
        "  /quit /exit         保存して終了",
        flush=True,
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Interactive online perturbation RL teaching chat for ProtoMind")
    ap.add_argument("--init-from", default="runs/stage5_pm_v6_1_rl2")
    ap.add_argument("--save-dir", default="runs/online_rl_session")
    ap.add_argument("--resume", action="store_true", help="Resume weights & persistent LTM from --save-dir if present")
    ap.add_argument("--sft-cache", default="data_jpn_v2/stage4_examples_v6_1.pt")
    ap.add_argument("--sigma-mc", type=float, default=0.28)
    ap.add_argument("--sigma-slot", type=float, default=0.18)
    ap.add_argument("--es-lr", type=float, default=0.035)
    ap.add_argument("--ipo-lr", type=float, default=3.5e-5)
    ap.add_argument("--min-winner-score", type=float, default=6.5)
    ap.add_argument("--min-score-gap", type=float, default=0.5)
    ap.add_argument("--cap-usd", type=float, default=0.50)
    ap.add_argument("--fp16-lm", action="store_true", help="Keep frozen 563M LM in fp16 (~1.13GB VRAM for 6GB GPU)")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--show-trace", action="store_true")
    ap.add_argument("--no-judge", action="store_true", help="Disable DeepSeek judge and run offline chat with persistent LTM")
    ap.add_argument("--personality-file", default="", help="Optional UTF-8 text/JSON seed to load into personality layer")
    ap.add_argument("--extractor-mode", default="auto", choices=["auto", "statistical", "neural", "hybrid"])
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    save_dir = ROOT / args.save_dir
    init_dir = ROOT / args.init_from
    load_dir = save_dir if (args.resume and (save_dir / "embedder.pt").exists()) else init_dir

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(load_dir, device="cpu")
    if args.extractor_mode != "auto":
        agent.extractor_mode = args.extractor_mode
    elif agent.neural_extractor is not None:
        agent.extractor_mode = "hybrid"
    if args.personality_file:
        pf_path = ROOT / args.personality_file
        if pf_path.exists():
            if pf_path.suffix.lower() == ".json":
                pf_obj = json.loads(pf_path.read_text(encoding="utf-8"))
                for pf_txt in pf_obj.get("personality_seed", []):
                    agent.load_personality(str(pf_txt), doc_id="personality_seed")
            else:
                agent.load_personality(pf_path.read_text(encoding="utf-8"), doc_id="personality_seed")
    if args.fp16_lm and dev.type == "cuda":
        agent.lm.half()
    agent.lm.to(dev)
    agent.lm.grad_checkpoint = True
    agent.projector.to(dev)
    agent.embedder.to(dev)
    agent.metacog.to(dev)
    if agent.neural_extractor is not None:
        agent.neural_extractor.to(dev).eval()
        for p in agent.neural_extractor.parameters():
            p.requires_grad_(False)
    if agent.concept_jepa is not None:
        agent.concept_jepa.to(dev).eval()
        for p in agent.concept_jepa.parameters():
            p.requires_grad_(False)
    agent.device = dev

    sft_path = ROOT / args.sft_cache if args.sft_cache else None
    session = OnlinePerturbationRLSession(
        agent,
        init_dir=load_dir,
        save_dir=save_dir,
        sft_cache=sft_path if (sft_path is not None and sft_path.exists()) else None,
        sigma_mc=args.sigma_mc,
        sigma_slot=args.sigma_slot,
        es_lr=args.es_lr,
        ipo_lr=args.ipo_lr,
        min_winner_score=args.min_winner_score,
        min_score_gap=args.min_score_gap,
        cap_usd=args.cap_usd,
        bf16=args.bf16,
        seed=args.seed,
        use_judge=not args.no_judge,
        auto_save=True,
    )
    show_trace = bool(args.show_trace)

    print(
        f"[OnlineRL] loaded={load_dir} -> save_dir={save_dir} (device={dev.type}, judge={'off' if args.no_judge else 'DeepSeek'})",
        flush=True,
    )
    _print_help()

    while True:
        try:
            line = input("\nあなた: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "おわり"):
            break
        if line == "/help":
            _print_help()
            continue
        if line == "/trace":
            show_trace = not show_trace
            print(f"[trace] {'ON' if show_trace else 'OFF'}", flush=True)
            continue
        if line == "/new":
            session.agent.reset_conversation(clear_memory=False)
            print("[conversation] LTMと学習済み重みを保持して新しい会話を開始しました。", flush=True)
            continue
        if line == "/reset-ltm":
            session.agent.reset_conversation(clear_memory=True)
            session.save()
            print("[ltm] 会話とLTMをリセットしました。", flush=True)
            continue
        if line == "/save":
            session.save()
            print(f"[saved] {save_dir}", flush=True)
            continue
        if line == "/status":
            ltm = session.agent.core.ltm
            print(
                f"[status] turns={session.turn_count} updates={session.updates_applied} "
                f"cost=${session.usage['cost_usd']:.4f} "
                f"ltm_layers={ltm.layer_counts()} "
                f"rules={len(ltm.induced_rules)} causal={len(ltm.causal_edges)} "
                f"cal_scale={float(session.agent.metacog.calibration_scale.item()):.4f}",
                flush=True,
            )
            continue
        if line.startswith("/teach "):
            info = session.teach_text(line[7:].strip(), memory_layer="knowledge")
            print(f"[teach->knowledge] {info}", flush=True)
            continue
        if line.startswith("/personality "):
            info = session.teach_text(line[13:].strip(), doc_id="user_personality", memory_layer="personality")
            print(f"[teach->personality] {info}", flush=True)
            continue
        if line.startswith("/read "):
            info = session.teach_file(line[6:].strip(), memory_layer="knowledge")
            print(f"[read->knowledge] {info}", flush=True)
            continue
        if line == "/consolidate":
            c_info = session.agent.core.consolidate_memory(min_confirmations=2, min_surprise=1.5)
            session.save()
            print(f"[consolidate] {c_info} layers={session.agent.core.ltm.layer_counts()}", flush=True)
            continue

        t_start = time.time()
        res = session.step_turn(line)
        print(f"ProtoMind: {res['reply']}", flush=True)
        print(
            f"  [RL status={res['status']} winner={res['winner']} score=({res['r_pos']}, {res['r_neg']}) "
            f"updates={res['updates_applied']} cost=${res['cost_usd']:.4f} {time.time() - t_start:.1f}s]",
            flush=True,
        )
        if res["reason"] and res["status"] != "tie_or_identical":
            print(f"  [DeepSeek] {res['reason']}", flush=True)
        if show_trace:
            print(f"  [trace] {json.dumps(res['trace'], ensure_ascii=False)}", flush=True)

    session.agent.core.consolidate_memory(min_confirmations=2, min_surprise=1.5)
    session.save()
    print(f"[OnlineRL] Saved weights & LTM to {save_dir}", flush=True)


if __name__ == "__main__":
    main()
