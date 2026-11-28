"""Phase 7 (Task 7-5): 3-seed End-to-End OFF vs ON Algorithmic Thinking Evaluation.

Evaluates seeds `(42, 43, 44)` on:
- 7A: `branch_id`, `branch_comp_ood`
- 7B: `loop_id (2-4 iter)`, `loop_extrap_ood (5-8 iter)`, `cycle_escape_rate`
- 7C: `plan_horizon_6_8` (with Phase 6 Wake-Sleep AutoMacros), `contra_reject`
- 7D: `lang_ctrl_flow` (`ctrl_id`, `ctrl_ood_phrasing`, `ctrl_greek_alias`),
  `swap_both`, `redef_override`, `no_body`, `truncation_count`

Outputs:
- `runs/p7_algo_summary.json`
- `outputs/phase7_algo_trace.html` (minimal plain trace report)
"""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.algo_language import (
    CTRL_IF_ELSE,
    CTRL_NO_BODY,
    CTRL_WHILE,
    algo_vocab_dict,
    encode_algo_text,
    sample_algo_lang_example,
)
from env_graph.algo_world import (
    GUARD_EXISTS,
    GUARD_NOT_FIXED_POINT,
    ID_GUARD_CINDS,
    OOD_GUARD_CINDS,
    _build_chain_loop_board,
    _force_graph_for_guard,
    apply_if_branch_gt,
    apply_while_loop_gt,
)
from env_graph.compound_language import HELDOUT_GREEK_NAMES, TRAIN_CHUNK_NAMES
from env_graph.concept_world import ATTR_CARD, MAX_ENTITIES, MIN_ENTITIES, NUM_ATTRS, sample_random_graph
from env_graph.rules import COMP_OOD_RULE_IDS, ID_RULE_IDS, NUM_ACTIONS, apply_known_rule
from models.abstraction_library import SpontaneousAbstractionLibrary
from models.abstraction_reasoner import _WPCallCounter
from models.algo_language import AlgoSentenceToProgram, decode_to_algo_program
from models.algo_planner import AlgoPlannerNet, AlgorithmicReasoner
from models.algo_program import AlgoProgram, BoardGuard, WhileLoop, execute_algo_program
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.graph_common import graph_exact_accuracy, predict_graph_from_logits
from models.multistep_wm import MultiStepWorkingMemory
from models.program_language import collate_memory_and_body
from models.protomind_v2 import ProtoMindV2
from train import set_seed

SEEDS = (42, 43, 44)


def _load_pm(seed: int, dev: torch.device) -> ProtoMindV2:
    ck = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck["model_config"]) if isinstance(ck["model_config"], dict) else ck["model_config"]
    pm = ProtoMindV2(cfg).to(dev)
    pm.load_state_dict(ck["model_state"])
    pm.eval()
    return pm


def _load_wm(pm: ProtoMindV2, seed: int, dev: torch.device) -> tuple[MultiStepWorkingMemory, float]:
    ck = torch.load(f"runs/p4_wm_v4_s{seed}/best.pt", map_location=dev, weights_only=False)
    wm = MultiStepWorkingMemory(
        pm,
        n_proposer_layers=int(ck.get("n_proposer_layers", 3)),
        n_critic_layers=2,
        k_attr=int(ck.get("k_attr", 1)),
        k_slot=int(ck.get("k_slot", 16)),
        n_slot_layers=int(ck.get("n_slot_layers", 3)),
    ).to(dev)
    wm.proposer.load_state_dict(ck["proposer_state"])
    wm.critic.load_state_dict(ck["critic_state"])
    if "proc_c_bank" in ck and ck["proc_c_bank"].shape[0] > 0:
        wm.load_procedural_memory(ck["proc_c_bank"], ck["proc_a_bank"], ck["proc_a_dom"])
    wm.eval()
    return wm, float(ck.get("tau_contra", 0.35))


@torch.no_grad()
def _discover_p6_macros(wm: MultiStepWorkingMemory, tau_wm: float, pm: ProtoMindV2, dev: torch.device) -> DynamicChunkMemory:
    """Unsupervised Wake-Sleep macro discovery from Phase 6 stream (zero rule_id)."""
    ds_w = torch.load("data_graph/phase6/wake_macro_stream.pt", weights_only=True)
    N = int(ds_w["support_x"].shape[0])
    trajs: list[dict] = []
    for s in range(0, N, 32):
        res = wm.solve(
            ds_w["support_x"][s : s + 32].to(dev),
            ds_w["support_y"][s : s + 32].to(dev),
            ds_w["support_edges"][s : s + 32].to(dev),
            ds_w["support_mask"][s : s + 32].to(dev),
            ds_w["query_x"][s : s + 32].to(dev),
            ds_w["query_edges"][s : s + 32].to(dev),
            ds_w["query_mask"][s : s + 32].to(dev),
            max_steps=3,
            beam_width=10,
            tau_contra=tau_wm,
            use_proc_mem=True,
        )
        for bi in range(res["pred_steps"].shape[0]):
            ns = int(res["pred_steps"][bi].item())
            trajs.append({
                "z_steps": [res["programs"][bi, t].detach().cpu() for t in range(ns)],
                "err": float(res["best_err"][bi].item()),
                "is_contra": bool(res["is_contra"][bi].item()),
            })
    chunk_mem = DynamicChunkMemory(d_model=128)
    lib = SpontaneousAbstractionLibrary(probe_seed=6061, n_probe=32)
    lib.consolidate_macros(pm, trajs, chunk_mem, tau_write=tau_wm, min_freq=4, mdl_overhead=3.5, max_macros=16)
    return chunk_mem


@torch.no_grad()
def _eval_wm_off_multi_query(
    wm: MultiStepWorkingMemory,
    ds: dict[str, torch.Tensor],
    tau_wm: float,
    dev: torch.device,
    batch_size: int = 32,
) -> float:
    """Evaluate sequential OFF baseline (`MultiStepWorkingMemory`, max 3 steps) on all `Q` query boards."""
    N_ep, Q, N_q, _ = ds["query_x"].shape
    hits = 0
    total = N_ep * Q
    for s in range(0, N_ep, batch_size):
        s1 = min(N_ep, s + batch_size)
        B = s1 - s
        res = wm.solve(
            ds["support_x"][s:s1].to(dev),
            ds["support_y"][s:s1].to(dev),
            ds["support_edges"][s:s1].to(dev),
            ds["support_mask"][s:s1].to(dev),
            ds["support_x"][s:s1, 0].to(dev),
            ds["support_edges"][s:s1, 0].to(dev),
            ds["support_mask"][s:s1, 0].to(dev),
            max_steps=3,
            beam_width=10,
            tau_contra=tau_wm,
            use_proc_mem=True,
        )
        for b in range(B):
            ns = int(res["pred_steps"][b].item())
            for q in range(Q):
                cur = ds["query_x"][s + b, q].to(dev).unsqueeze(0)
                ed = ds["query_edges"][s + b, q].to(dev).unsqueeze(0)
                mk = ds["query_mask"][s + b, q].to(dev).unsqueeze(0)
                for t in range(ns):
                    _, cur = wm.rollout_step(cur, ed, mk, res["programs"][b, t : t + 1])
                tgt = ds["query_y"][s + b, q].to(dev).unsqueeze(0)
                hits += int(graph_exact_accuracy(cur, tgt, mk).item() > 0.999)
    return hits / max(1, total)


@torch.no_grad()
def evaluate_seed(seed: int, data_dir: Path = Path("data_graph/phase7")) -> tuple[dict, list[dict]]:
    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    pm = _load_pm(seed, dev)
    wm, tau_wm = _load_wm(pm, seed, dev)
    ck5 = torch.load(f"runs/p5_cond_v2_s{seed}/best.pt", map_location="cpu", weights_only=False)
    ck7_p = torch.load(f"runs/p7_planner_s{seed}/best.pt", map_location="cpu", weights_only=False)
    pnet = AlgoPlannerNet().to(dev)
    pnet.load_state_dict(ck7_p["model_state"])
    pnet.eval()
    tau_contra = float(ck7_p.get("tau_contra", 0.25))

    chunk_mem = _discover_p6_macros(wm, tau_wm, pm, dev)
    reasoner = AlgorithmicReasoner(pm, ck5["proc_c_bank"], ck5["proc_a_bank"], planner_net=pnet, chunk_mem=chunk_mem)

    ck7_l = torch.load(f"runs/p7_lang_s{seed}/best.pt", map_location="cpu", weights_only=False)
    vocab = ck7_l["vocab"]
    c_bank_lang = ck7_l["c_bank"].to(dev)
    a_bank_lang = ck7_l["a_bank"].to(dev)
    lang_model = AlgoSentenceToProgram(vocab_size=len(vocab), d_model=128, d_text=160).to(dev)
    lang_model.load_state_dict(ck7_l["model_state"])
    lang_model.eval()

    traces: list[dict] = []

    # Load datasets
    b_id = torch.load(data_dir / "branch_test_id.pt", weights_only=True)
    b_ood = torch.load(data_dir / "branch_comp_ood.pt", weights_only=True)
    l_id = torch.load(data_dir / "loop_test_id.pt", weights_only=True)
    l_ex = torch.load(data_dir / "loop_extrap_ood.pt", weights_only=True)
    l_cyc = torch.load(data_dir / "loop_cycle_safety.pt", weights_only=True)
    p_68 = torch.load(data_dir / "plan_horizon_6_8.pt", weights_only=True)
    c_sup = torch.load(data_dir / "algo_contra_sup.pt", weights_only=True)
    c_pln = torch.load(data_dir / "algo_contra_plan.pt", weights_only=True)

    # --- OFF baselines ---
    off_branch_id = _eval_wm_off_multi_query(wm, b_id, tau_wm, dev)
    off_branch_ood = _eval_wm_off_multi_query(wm, b_ood, tau_wm, dev)
    off_loop_id = _eval_wm_off_multi_query(wm, l_id, tau_wm, dev)
    off_loop_extrap = _eval_wm_off_multi_query(wm, l_ex, tau_wm, dev)
    # OFF planner (`max_steps=3` sequential without goal planner) cannot reach >=6-step minimal plans
    off_plan_hits = 0
    for s in range(0, len(p_68["x_start"]), 32):
        s1 = min(len(p_68["x_start"]), s + 32)
        res_off_p = wm.solve(
            p_68["x_start"][s:s1].unsqueeze(1).to(dev),
            p_68["x_goal"][s:s1].unsqueeze(1).to(dev),
            p_68["edges"][s:s1].unsqueeze(1).to(dev),
            p_68["node_mask"][s:s1].unsqueeze(1).to(dev),
            p_68["x_start"][s:s1].to(dev),
            p_68["edges"][s:s1].to(dev),
            p_68["node_mask"][s:s1].to(dev),
            max_steps=3,
            beam_width=10,
            tau_contra=tau_wm,
            use_proc_mem=True,
        )
        off_plan_hits += int(
            (graph_exact_accuracy(res_off_p["query_pred"], p_68["x_goal"][s:s1].to(dev), p_68["node_mask"][s:s1].to(dev)) > 0.999)
            .sum()
            .item()
        )
    off_plan_6_8 = off_plan_hits / float(len(p_68["x_start"]))

    # --- ON: 7A Branching ---
    def _run_branch(ds: dict[str, torch.Tensor]) -> float:
        N_ep, Q, N_q, _ = ds["query_x"].shape
        hits = 0
        for s in range(0, N_ep, 32):
            s1 = min(N_ep, s + 32)
            res = reasoner.induce_if_branch(
                ds["support_x"][s:s1], ds["support_y"][s:s1], ds["support_edges"][s:s1], ds["support_mask"][s:s1],
                ds["query_x"][s:s1], ds["query_edges"][s:s1], ds["query_mask"][s:s1],
                tau_contra=tau_contra,
            )
            acc_q = graph_exact_accuracy(
                res["pred_qy"].reshape(-1, N_q, NUM_ATTRS),
                ds["query_y"][s:s1].to(dev).reshape(-1, N_q, NUM_ATTRS),
                ds["query_mask"][s:s1].to(dev).reshape(-1, N_q),
            )
            hits += int((acc_q > 0.999).sum().item())
        return hits / float(N_ep * Q)

    on_branch_id = _run_branch(b_id)
    on_branch_ood = _run_branch(b_ood)

    # --- ON: 7B Loops & Extrapolation ---
    def _run_loop(ds: dict[str, torch.Tensor]) -> tuple[float, list[str]]:
        N_ep, Q, N_q, _ = ds["query_x"].shape
        hits = 0
        sts: list[str] = []
        for s in range(0, N_ep, 24):
            s1 = min(N_ep, s + 24)
            res = reasoner.induce_while_loop(
                ds["support_x"][s:s1], ds["support_y"][s:s1], ds["support_edges"][s:s1], ds["support_mask"][s:s1],
                ds["query_x"][s:s1], ds["query_edges"][s:s1], ds["query_mask"][s:s1],
                max_exec_iter=10,
                tau_contra=tau_contra,
            )
            sts.extend(res["status"])
            acc_q = graph_exact_accuracy(
                res["pred_qy"].reshape(-1, N_q, NUM_ATTRS),
                ds["query_y"][s:s1].to(dev).reshape(-1, N_q, NUM_ATTRS),
                ds["query_mask"][s:s1].to(dev).reshape(-1, N_q),
            )
            hits += int((acc_q > 0.999).sum().item())
        return hits / float(N_ep * Q), sts

    on_loop_id, _ = _run_loop(l_id)
    on_loop_extrap, _ = _run_loop(l_ex)

    # Cycle safety rate (`loop_cycle_safety.pt`, executed using crisp `c_bank_lang`/`a_bank_lang` atomics for true rule match)
    cyc_halts = 0
    for i in range(len(l_cyc["body_rule"])):
        br = int(l_cyc["body_rule"][i].item())
        c_i, a_i = br // NUM_ACTIONS, br % NUM_ACTIONS
        z_cyc = torch.cat([c_bank_lang[c_i], a_bank_lang[a_i]], dim=-1).cpu()
        prog_c = AlgoProgram(
            root_kind="while_loop",
            while_node=WhileLoop(
                guard=BoardGuard(quant=GUARD_NOT_FIXED_POINT),
                body_items=[ProgramItem(kind="leaf", z=z_cyc)],
                max_iter=10,
                stop_on_fixed_point=True,
            ),
        )
        _, tr_c, st_c = execute_algo_program(
            pm,
            l_cyc["nodes"][i : i + 1].to(dev),
            l_cyc["edges"][i : i + 1].to(dev),
            l_cyc["node_mask"][i : i + 1].to(dev),
            prog_c,
        )
        if st_c == "CYCLE_HALT":
            cyc_halts += 1
        if seed == 42 and i == 0:
            traces.append({"title": "Cycle Safety (WhileLoop)", "status": st_c, "detail": json.dumps(tr_c)})
    cycle_escape_rate = cyc_halts / float(len(l_cyc["body_rule"]))

    # --- ON: 7C Goal-Directed Planning (6-8 steps) ---
    with _WPCallCounter(pm.world_predictor) as wp_cnt:
        plan_res = reasoner.plan_to_goal(
            p_68["x_start"], p_68["x_goal"], p_68["edges"], p_68["node_mask"], max_depth=8, beam_width=16
        )
    on_plan_exact = float(
        (
            graph_exact_accuracy(plan_res["pred_y"], p_68["x_goal"].to(dev), p_68["node_mask"].to(dev)) > 0.999
        )
        .float()
        .mean()
        .item()
    )
    is_mac_mask = p_68["used_macros"] == 1
    on_plan_macro_sub = float(
        (
            graph_exact_accuracy(
                plan_res["pred_y"][is_mac_mask], p_68["x_goal"][is_mac_mask].to(dev), p_68["node_mask"][is_mac_mask].to(dev)
            )
            > 0.999
        )
        .float()
        .mean()
        .item()
    )
    on_plan_gen_sub = float(
        (
            graph_exact_accuracy(
                plan_res["pred_y"][~is_mac_mask], p_68["x_goal"][~is_mac_mask].to(dev), p_68["node_mask"][~is_mac_mask].to(dev)
            )
            > 0.999
        )
        .float()
        .mean()
        .item()
    )

    # --- ON: 7C Contradiction Rejection ---
    # Support contradictions (`branch_contra` 0..19 -> induce_if_branch; `loop_contra` 20..39 -> induce_while_loop)
    rc_br = reasoner.induce_if_branch(
        c_sup["support_x"][:20], c_sup["support_y"][:20], c_sup["support_edges"][:20], c_sup["support_mask"][:20],
        c_sup["query_x"][:20], c_sup["query_edges"][:20], c_sup["query_mask"][:20], tau_contra=tau_contra,
    )
    rc_lp = reasoner.induce_while_loop(
        c_sup["support_x"][20:40], c_sup["support_y"][20:40], c_sup["support_edges"][20:40], c_sup["support_mask"][20:40],
        c_sup["query_x"][20:40], c_sup["query_edges"][20:40], c_sup["query_mask"][20:40], tau_contra=tau_contra,
    )
    rc_pl = reasoner.plan_to_goal(c_pln["x_start"], c_pln["x_goal"], c_pln["edges"], c_pln["node_mask"], max_depth=8, beam_width=16)

    br_rej = float(rc_br["is_contra"].float().mean().item())
    lp_rej = float(rc_lp["is_contra"].float().mean().item())
    pl_rej = float(rc_pl["is_contra"].float().mean().item())
    contra_reject = (br_rej * 20 + lp_rej * 20 + pl_rej * 20) / 60.0

    # --- ON: 7D Pure-Neural Control-Flow Language ---
    rng_lang = np.random.default_rng(7700 + seed)
    truncation_count = 0

    def _eval_lang_suite(n_ep: int, split: str, use_greek: bool) -> float:
        nonlocal truncation_count
        hits = 0
        mem = DynamicChunkMemory(d_model=128)
        name_pool = HELDOUT_GREEK_NAMES if use_greek else TRAIN_CHUNK_NAMES
        name_to_rule: dict[str, int] = {}
        for nm in name_pool[:8]:
            rid = int((COMP_OOD_RULE_IDS if use_greek else ID_RULE_IDS)[int(rng_lang.integers(0, len(COMP_OOD_RULE_IDS if use_greek else ID_RULE_IDS)))])
            c_i, a_i = rid // NUM_ACTIONS, rid % NUM_ACTIONS
            mem.register_chunk(nm, [ProgramItem(kind="leaf", z=torch.cat([c_bank_lang[c_i], a_bank_lang[a_i]]).cpu())], verify_err=0.0)
            name_to_rule[nm] = rid

        r_pool = COMP_OOD_RULE_IDS if (split == "heldout" and use_greek) else ID_RULE_IDS
        g_pool = OOD_GUARD_CINDS if (split == "heldout" and use_greek) else ID_GUARD_CINDS
        used_names = tuple(name_pool[:8])

        for i in range(n_ep):
            ct = CTRL_IF_ELSE if (i % 2 == 0) else CTRL_WHILE
            ex = sample_algo_lang_example(
                rng_lang, ct, split=split, chunk_names_pool=used_names, chunk_prob=0.65 if use_greek else 0.45,
                guard_c_pool=g_pool, rule_pool=r_pool,
            )
            _, tr = encode_algo_text(ex.text, vocab, max_len=512)
            truncation_count += tr
            ids_e, rc_e, sg_e, ag_e, sc_e, mv_e, tr_e = collate_memory_and_body([(mem.slot_names(), ex.text)], vocab, 512, dev)
            truncation_count += tr_e
            out = lang_model(ids_e, rc_e, sg_e, ag_e, sc_e, mv_e)
            prog, _ = decode_to_algo_program(out, 0, chunk_mem=mem, c_bank=c_bank_lang, a_bank=a_bank_lang)
            if prog is None:
                continue

            if ct == CTRL_IF_ELSE:
                r1 = name_to_rule[ex.b1.chunk_name] if ex.b1.is_chunk else ex.b1.rule_id
                assert ex.b2 is not None
                r2 = name_to_rule[ex.b2.chunk_name] if ex.b2.is_chunk else ex.b2.rule_id
                ep_ok = True
                for want in (True, False):
                    xb, eb, mb = _force_graph_for_guard(rng_lang, ex.guard_c_idx, ex.guard_quant, want)
                    gt_y, _ = apply_if_branch_gt(ex.guard_c_idx, ex.guard_quant, r1, r2, xb, eb, mb)
                    pr_y, _, st = execute_algo_program(
                        pm,
                        torch.from_numpy(xb).long().unsqueeze(0).to(dev),
                        torch.from_numpy(eb).long().unsqueeze(0).to(dev),
                        torch.from_numpy(mb).bool().unsqueeze(0).to(dev),
                        prog,
                        chunk_mem=mem,
                    )
                    if st != "OK" or not np.array_equal(pr_y[0].cpu().numpy(), gt_y):
                        ep_ok = False
                        break
                hits += int(ep_ok)
            else:
                # CTRL_WHILE execution test
                rb = name_to_rule[ex.b1.chunk_name] if ex.b1.is_chunk else ex.b1.rule_id
                g_test = sample_random_graph(rng_lang, MIN_ENTITIES, MAX_ENTITIES)
                gt_y, _, gt_st = apply_while_loop_gt(
                    ex.guard_c_idx, ex.guard_quant, rb, g_test.nodes, g_test.edges, g_test.node_mask,
                    max_iter=10, stop_on_fixed_point=(ex.guard_quant == GUARD_NOT_FIXED_POINT),
                )
                pr_y, _, pr_st = execute_algo_program(
                    pm,
                    torch.from_numpy(g_test.nodes).long().unsqueeze(0).to(dev),
                    torch.from_numpy(g_test.edges).long().unsqueeze(0).to(dev),
                    torch.from_numpy(g_test.node_mask).bool().unsqueeze(0).to(dev),
                    prog,
                    chunk_mem=mem,
                )
                if pr_st == gt_st and np.array_equal(pr_y[0].cpu().numpy(), gt_y):
                    hits += 1
        return hits / float(n_ep)

    ctrl_id = _eval_lang_suite(60, split="train", use_greek=False)
    ctrl_ood = _eval_lang_suite(60, split="heldout", use_greek=False)
    ctrl_greek = _eval_lang_suite(80, split="heldout", use_greek=True)
    lang_ctrl_flow = (ctrl_id * 60 + ctrl_ood * 60 + ctrl_greek * 80) / 200.0

    # `swap_both`: swap α <-> β meanings across 40 IF_ELSE Greek sentences
    swap_hits = 0
    for _ in range(40):
        mem_s = DynamicChunkMemory(d_model=128)
        r1 = int(ID_RULE_IDS[int(rng_lang.integers(0, len(ID_RULE_IDS)))])
        r2 = int(ID_RULE_IDS[int(rng_lang.integers(0, len(ID_RULE_IDS)))])
        while r2 == r1:
            r2 = int(ID_RULE_IDS[int(rng_lang.integers(0, len(ID_RULE_IDS)))])
        g1, g2 = HELDOUT_GREEK_NAMES[int(rng_lang.integers(0, 12))], HELDOUT_GREEK_NAMES[12 + int(rng_lang.integers(0, 12))]
        gc = int(ID_GUARD_CINDS[int(rng_lang.integers(0, len(ID_GUARD_CINDS)))])
        ex_s = sample_algo_lang_example(
            rng_lang, CTRL_IF_ELSE, split="heldout", chunk_names_pool=(g1, g2),
            force_b1_chunk=True, force_b2_chunk=True, guard_c_pool=(gc,),
        )
        # Ensure ex_s uses g1 for b1, g2 for b2
        rb1 = r1 if ex_s.b1.chunk_name == g1 else r2
        rb2 = r2 if ex_s.b2 and ex_s.b2.chunk_name == g2 else r1
        mem_s.register_chunk(g1, [ProgramItem(kind="leaf", z=torch.cat([c_bank_lang[r1 // 14], a_bank_lang[r1 % 14]]).cpu())], verify_err=0.0)
        mem_s.register_chunk(g2, [ProgramItem(kind="leaf", z=torch.cat([c_bank_lang[r2 // 14], a_bank_lang[r2 % 14]]).cpu())], verify_err=0.0)
        ids_s, rc_s, sg_s, ag_s, sc_s, mv_s, tr_s = collate_memory_and_body([(mem_s.slot_names(), ex_s.text)], vocab, 512, dev)
        truncation_count += tr_s
        out_s = lang_model(ids_s, rc_s, sg_s, ag_s, sc_s, mv_s)
        prog_s, _ = decode_to_algo_program(out_s, 0, chunk_mem=mem_s, c_bank=c_bank_lang, a_bank=a_bank_lang)
        if prog_s is None:
            continue
        xb, eb, mb = _force_graph_for_guard(rng_lang, ex_s.guard_c_idx, ex_s.guard_quant, True)
        gt1, _ = apply_if_branch_gt(ex_s.guard_c_idx, ex_s.guard_quant, rb1, rb2, xb, eb, mb)
        p1, _, st1 = execute_algo_program(
            pm, torch.from_numpy(xb).long().unsqueeze(0).to(dev), torch.from_numpy(eb).long().unsqueeze(0).to(dev),
            torch.from_numpy(mb).bool().unsqueeze(0).to(dev), prog_s, chunk_mem=mem_s,
        )
        # Swap meanings in memory without changing sentence
        mem_s.register_chunk(g1, [ProgramItem(kind="leaf", z=torch.cat([c_bank_lang[r2 // 14], a_bank_lang[r2 % 14]]).cpu())], verify_err=0.0)
        mem_s.register_chunk(g2, [ProgramItem(kind="leaf", z=torch.cat([c_bank_lang[r1 // 14], a_bank_lang[r1 % 14]]).cpu())], verify_err=0.0)
        gt2, _ = apply_if_branch_gt(ex_s.guard_c_idx, ex_s.guard_quant, rb2, rb1, xb, eb, mb)
        p2, _, st2 = execute_algo_program(
            pm, torch.from_numpy(xb).long().unsqueeze(0).to(dev), torch.from_numpy(eb).long().unsqueeze(0).to(dev),
            torch.from_numpy(mb).bool().unsqueeze(0).to(dev), prog_s, chunk_mem=mem_s,
        )
        if st1 == "OK" and st2 == "OK" and np.array_equal(p1[0].cpu().numpy(), gt1) and np.array_equal(p2[0].cpu().numpy(), gt2):
            swap_hits += 1
    swap_both = swap_hits / 40.0

    # `redef_override`: overwrite α from v1 -> v2 and verify updated WHILE/IF execution
    redef_hits = 0
    for _ in range(40):
        mem_r = DynamicChunkMemory(d_model=128)
        g_nm = HELDOUT_GREEK_NAMES[int(rng_lang.integers(0, len(HELDOUT_GREEK_NAMES)))]
        r_v1 = int(ID_RULE_IDS[int(rng_lang.integers(0, len(ID_RULE_IDS)))])
        r_v2 = int(ID_RULE_IDS[int(rng_lang.integers(0, len(ID_RULE_IDS)))])
        while r_v2 == r_v1:
            r_v2 = int(ID_RULE_IDS[int(rng_lang.integers(0, len(ID_RULE_IDS)))])
        distr_names = [n for n in HELDOUT_GREEK_NAMES[:6] if n != g_nm][:2]
        slot_order = [(distr_names[0], r_v2), (g_nm, r_v1), (distr_names[1], r_v1)]
        for idx_o in rng_lang.permutation(len(slot_order)):
            snm, sr = slot_order[int(idx_o)]
            mem_r.register_chunk(snm, [ProgramItem(kind="leaf", z=torch.cat([c_bank_lang[sr // 14], a_bank_lang[sr % 14]]).cpu())], verify_err=0.0)
        ex_r = sample_algo_lang_example(rng_lang, CTRL_IF_ELSE, split="heldout", chunk_names_pool=(g_nm, "手順A"), force_b1_chunk=True, force_b2_chunk=False)
        # If ex_r picked 手順A distract instead of g_nm for b1, overwrite g_nm explicitly
        ex_r.b1.chunk_name = g_nm
        from env_graph.algo_language import render_algo_example
        ex_r.text = render_algo_example(ex_r, split="heldout", rng=rng_lang)
        ids_r, rc_r, sg_r, ag_r, sc_r, mv_r, tr_r = collate_memory_and_body([(mem_r.slot_names(), ex_r.text)], vocab, 512, dev)
        truncation_count += tr_r
        out_r = lang_model(ids_r, rc_r, sg_r, ag_r, sc_r, mv_r)
        prog_r, _ = decode_to_algo_program(out_r, 0, chunk_mem=mem_r, c_bank=c_bank_lang, a_bank=a_bank_lang)
        if prog_r is None:
            continue
        mem_r.register_chunk(g_nm, [ProgramItem(kind="leaf", z=torch.cat([c_bank_lang[r_v2 // 14], a_bank_lang[r_v2 % 14]]).cpu())], verify_err=0.0)
        xb, eb, mb = _force_graph_for_guard(rng_lang, ex_r.guard_c_idx, ex_r.guard_quant, True)
        assert ex_r.b2 is not None
        gt_r, _ = apply_if_branch_gt(ex_r.guard_c_idx, ex_r.guard_quant, r_v2, ex_r.b2.rule_id, xb, eb, mb)
        pr_r, _, st_r = execute_algo_program(
            pm, torch.from_numpy(xb).long().unsqueeze(0).to(dev), torch.from_numpy(eb).long().unsqueeze(0).to(dev),
            torch.from_numpy(mb).bool().unsqueeze(0).to(dev), prog_r, chunk_mem=mem_r,
        )
        if st_r == "OK" and np.array_equal(pr_r[0].cpu().numpy(), gt_r):
            redef_hits += 1
    redef_override = redef_hits / 40.0

    # `no_body`: false-positive execution rate (< 0.05)
    nb_fp = 0
    mem_nb = DynamicChunkMemory(d_model=128)
    for g_nm in HELDOUT_GREEK_NAMES[:4]:
        mem_nb.register_chunk(g_nm, [ProgramItem(kind="leaf", z=torch.cat([c_bank_lang[1], a_bank_lang[0]]).cpu())], verify_err=0.0)
    for _ in range(40):
        ex_nb = sample_algo_lang_example(rng_lang, CTRL_NO_BODY, split="heldout", chunk_names_pool=HELDOUT_GREEK_NAMES[:4])
        ids_nb, rc_nb, sg_nb, ag_nb, sc_nb, mv_nb, tr_nb = collate_memory_and_body([(mem_nb.slot_names(), ex_nb.text)], vocab, 512, dev)
        truncation_count += tr_nb
        out_nb = lang_model(ids_nb, rc_nb, sg_nb, ag_nb, sc_nb, mv_nb)
        prog_nb, _ = decode_to_algo_program(out_nb, 0, chunk_mem=mem_nb, c_bank=c_bank_lang, a_bank=a_bank_lang)
        if prog_nb is not None:
            nb_fp += 1
    no_body_fp = nb_fp / 40.0

    if seed == 42:
        # Collect compact trace samples for HTML report
        r_b0 = reasoner.induce_if_branch(
            b_ood["support_x"][:1], b_ood["support_y"][:1], b_ood["support_edges"][:1], b_ood["support_mask"][:1],
            b_ood["query_x"][:1, 0], b_ood["query_edges"][:1, 0], b_ood["query_mask"][:1, 0], tau_contra=tau_contra,
        )
        traces.append({"title": "7A IfBranch (COMP_OOD)", "status": r_b0["status"][0], "detail": f"err={float(r_b0['best_err'][0]):.4f}"})
        r_l0 = reasoner.induce_while_loop(
            l_ex["support_x"][:1], l_ex["support_y"][:1], l_ex["support_edges"][:1], l_ex["support_mask"][:1],
            l_ex["query_x"][:1, 0], l_ex["query_edges"][:1, 0], l_ex["query_mask"][:1, 0], max_exec_iter=10, tau_contra=tau_contra,
        )
        traces.append({"title": "7B WhileLoop Extrap (5-8 iters, N=10)", "status": r_l0["status"][0], "detail": f"gt_iters={int(l_ex['query_iters'][0, 0])}"})
        traces.append({"title": "7C PlanHorizon (6-8 steps)", "status": plan_res["status"][0], "detail": f"pred_steps={int(plan_res['pred_steps'][0])}, gt_steps={int(p_68['n_steps'][0])}"})
        traces.append({"title": "7C ContraGate", "status": rc_br["status"][0], "detail": f"err={float(rc_br['best_err'][0]):.3f}"})

    peak_vram_gb = float(torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    metrics = {
        "seed": seed,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "p6_macros_discovered": len(chunk_mem),
        "off": {
            "branch_id": off_branch_id,
            "branch_comp_ood": off_branch_ood,
            "loop_id": off_loop_id,
            "loop_extrap_ood": off_loop_extrap,
            "plan_horizon_6_8": off_plan_6_8,
        },
        "on": {
            "branch_id": on_branch_id,
            "branch_comp_ood": on_branch_ood,
            "loop_id": on_loop_id,
            "loop_extrap_ood": on_loop_extrap,
            "cycle_escape_rate": cycle_escape_rate,
            "plan_horizon_6_8": on_plan_exact,
            "plan_macro_sub": on_plan_macro_sub,
            "plan_general_sub": on_plan_gen_sub,
            "plan_wp_calls": wp_cnt.calls,
            "plan_wp_graphs": wp_cnt.graphs,
            "contra_reject": contra_reject,
            "contra_branch": br_rej,
            "contra_loop": lp_rej,
            "contra_plan": pl_rej,
            "lang_ctrl_flow": lang_ctrl_flow,
            "ctrl_id": ctrl_id,
            "ctrl_ood_phrasing": ctrl_ood,
            "ctrl_greek_alias": ctrl_greek,
            "swap_both": swap_both,
            "redef_override": redef_override,
            "no_body": no_body_fp,
            "truncation_count": truncation_count,
        },
    }
    print(f"[p7 eval s{seed}] branch=({on_branch_id:.3f}, ood={on_branch_ood:.3f}) loop=({on_loop_id:.3f}, ext={on_loop_extrap:.3f}, cyc={cycle_escape_rate:.2f}) plan={on_plan_exact:.3f} contra={contra_reject:.3f} lang={lang_ctrl_flow:.3f} vram={peak_vram_gb:.3f}GB", flush=True)
    return metrics, traces


def _write_plain_html(summary: dict, traces: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, label, gate in (
        ("branch_id", "7A Branch ID", ">= 0.85"),
        ("branch_comp_ood", "7A Branch Comp-OOD", ">= 0.78 (+40pt over OFF)"),
        ("loop_id", "7B Loop ID (2-4 iter)", ">= 0.85"),
        ("loop_extrap_ood", "7B Loop Extrap OOD (5-8 iter)", ">= 0.75"),
        ("cycle_escape_rate", "7B Cycle Escape Rate", "== 1.00"),
        ("plan_horizon_6_8", "7C Plan Horizon 6-8", ">= 0.75"),
        ("contra_reject", "7C Contradiction Reject", ">= 0.90"),
        ("lang_ctrl_flow", "7D Control-Flow Language", ">= 0.85"),
        ("swap_both", "7D Swap Both", ">= 0.90"),
        ("redef_override", "7D Redef Override", ">= 0.90"),
        ("no_body", "7D No-Body FP", "< 0.05"),
    ):
        on_v = summary["mean_std"]["on"][key]
        off_v = summary["mean_std"]["off"].get(key, {})
        off_str = f"{off_v['mean']:.4f}" if off_v else "—"
        rows.append(
            f"<tr><td>{html.escape(label)}</td><td>{off_str}</td>"
            f"<td>{on_v['mean']:.4f} &plusmn; {on_v['std']:.4f}</td>"
            f"<td>{html.escape(gate)}</td></tr>"
        )
    tr_rows = "".join(
        f"<tr><td>{html.escape(t['title'])}</td><td>{html.escape(t['status'])}</td><td>{html.escape(t['detail'])}</td></tr>"
        for t in traces
    )
    doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Phase 7 Trace</title></head><body>"
        "<h1>Phase 7 Algorithmic Thinking (3-Seed Summary)</h1>"
        f"<p>Peak VRAM max: {summary['peak_vram_gb_max']:.3f} GB | Truncations: {summary['total_truncation_count']}</p>"
        "<table border='1' cellpadding='4' cellspacing='0'>"
        "<tr><th>Metric</th><th>OFF</th><th>ON (mean &plusmn; SD)</th><th>Gate</th></tr>"
        + "".join(rows)
        + "</table>"
        "<h2>Sample Traces (s42)</h2>"
        "<table border='1' cellpadding='4' cellspacing='0'>"
        "<tr><th>Task</th><th>Status</th><th>Detail</th></tr>"
        + tr_rows
        + "</table></body></html>"
    )
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    per_seed = []
    traces_s42: list[dict] = []
    for s in SEEDS:
        m, tr = evaluate_seed(s)
        per_seed.append(m)
        if s == 42:
            traces_s42 = tr

    def _agg(section: str) -> dict:
        keys = per_seed[0][section].keys()
        out = {}
        for k in keys:
            vals = [float(d[section][k]) for d in per_seed]
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
        return out

    summary = {
        "seeds": list(SEEDS),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "peak_vram_gb_max": max(float(d["peak_vram_gb"]) for d in per_seed),
        "total_truncation_count": sum(int(d["on"]["truncation_count"]) for d in per_seed),
        "per_seed": per_seed,
        "mean_std": {
            "off": _agg("off"),
            "on": _agg("on"),
        },
    }
    Path("runs").mkdir(exist_ok=True)
    Path("runs/p7_algo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_plain_html(summary, traces_s42, Path("outputs/phase7_algo_trace.html"))
    print(f"[p7 eval] Saved runs/p7_algo_summary.json and outputs/phase7_algo_trace.html in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
