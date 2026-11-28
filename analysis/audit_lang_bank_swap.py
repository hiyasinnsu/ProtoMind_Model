"""Audit Recommendation #4: Phase 5 & Phase 7 Language Bank Swap Ablation (Supervised vs Unsupervised proc_bank vs Raw Continuous).

Usage (from PROTO_MIND root):
  python -X utf8 -u analysis/audit_lang_bank_swap.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ModelConfigV2
from env_graph.algo_language import (
    CTRL_IF_ELSE,
    CTRL_WHILE,
    sample_algo_lang_example,
)
from env_graph.algo_world import (
    GUARD_NOT_FIXED_POINT,
    ID_GUARD_CINDS,
    OOD_GUARD_CINDS,
    _force_graph_for_guard,
    apply_if_branch_gt,
    apply_while_loop_gt,
)
from env_graph.compound_language import HELDOUT_GREEK_NAMES, TRAIN_CHUNK_NAMES, compound_vocab_dict, render_compound_clause
from env_graph.concept_world import MAX_ENTITIES, MIN_ENTITIES, sample_random_graph
from env_graph.rules import COMP_OOD_RULE_IDS, ID_RULE_IDS, NUM_ACTIONS
from models.algo_language import AlgoSentenceToProgram, decode_to_algo_program
from models.algo_program import execute_algo_program
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.compound_language import CompoundSentenceToProgram, collate_memory_and_body, decode_compound_steps, execute_compound_program
from models.graph_common import graph_exact_accuracy
from models.program_language import collate_memory_and_body as collate_algo
from models.protomind_v2 import ProtoMindV2
from train import set_seed

SEEDS = (42, 43, 44)


def _snap_vec(vec: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    vn = F.normalize(vec.to(bank.device).unsqueeze(0), dim=-1)
    bn = F.normalize(bank, dim=-1)
    idx = int((vn @ bn.T).argmax().item())
    return bank[idx].detach().cpu()


def _snap_compound_items(items: list[ProgramItem], c_bank: torch.Tensor, a_bank: torch.Tensor) -> list[ProgramItem]:
    out: list[ProgramItem] = []
    for it in items:
        if it.cond_expr is None:
            out.append(it)
            continue
        expr = {
            "z_a": _snap_vec(it.cond_expr["z_a"], a_bank),
            "lits": [
                {
                    "z_c": _snap_vec(lt["z_c"], c_bank),
                    "neg": lt["neg"],
                    "rel_mode": lt["rel_mode"],
                }
                for lt in it.cond_expr["lits"]
            ],
            "ops": list(it.cond_expr["ops"]),
        }
        zc_mean = torch.stack([lt["z_c"] for lt in expr["lits"]], dim=0).mean(dim=0)
        out.append(ProgramItem(kind="leaf", z=torch.cat([zc_mean, expr["z_a"]], dim=-1), cond_expr=expr))
    return out


def _eval_p5_seed(seed: int, pm: ProtoMindV2, proc_c: torch.Tensor, proc_a: torch.Tensor, dev: torch.device) -> dict:
    from evaluate_phase5_session import _ep_to_spec, _load_lang

    enc, _vocab, vocab_idx, max_len, sup_c, sup_a = _load_lang(Path(f"runs/p5_lang_s{seed}/best.pt"), dev)
    modes = ("raw_continuous", "snap_supervised_bank", "snap_unsupervised_proc_bank")
    res: dict[str, dict[str, float]] = {}

    for split_name, path in (("test_id", "data_graph/phase5/test_id.pt"), ("test_comp_ood", "data_graph/phase5/test_comp_ood.pt")):
        ds = torch.load(path, weights_only=True)
        rng = np.random.default_rng((95100 if split_name == "test_id" else 95200) + seed)
        idxs = (ds["is_contra"] == 0).nonzero(as_tuple=True)[0].tolist()[:150]
        mem = DynamicChunkMemory(d_model=pm.d_model)
        hits = {m: 0 for m in modes}

        for ep_i in idxs:
            sp = _ep_to_spec(ds, ep_i)
            body = render_compound_clause(sp, split="train", rng=rng, with_period=True)
            ids, codes, segs, grps, schs, mv, _ = collate_memory_and_body(
                [(mem.slot_names(), body)], vocab_idx, max_len, dev, dynamic_pad=True
            )
            with torch.no_grad():
                out = enc(ids, codes, segs, grps, schs, mv)
                raw_items = decode_compound_steps(out, ep_idx=0, chunk_mem=mem)
            qx = ds["query_x"][ep_i].to(dev)
            qe = ds["query_edges"][ep_i].to(dev)
            qm = ds["query_mask"][ep_i].to(dev)
            qy = ds["query_y"][ep_i].to(dev)

            for m_name in modes:
                if m_name == "raw_continuous":
                    items_m = raw_items
                elif m_name == "snap_supervised_bank":
                    items_m = _snap_compound_items(raw_items, sup_c, sup_a)
                else:
                    items_m = _snap_compound_items(raw_items, proc_c, proc_a)
                if not items_m:
                    continue
                pred, _, _ = execute_compound_program(pm, items_m, mem, qx, qe, qm)
                hits[m_name] += int(graph_exact_accuracy(pred.unsqueeze(0), qy.unsqueeze(0), qm.unsqueeze(0))[0].item() > 0.999)

        res[split_name] = {m_name: hits[m_name] / float(len(idxs)) for m_name in modes}
    return res


def _eval_p7_seed(seed: int, pm: ProtoMindV2, proc_c: torch.Tensor, proc_a: torch.Tensor, dev: torch.device) -> dict:
    ck7_l = torch.load(f"runs/p7_lang_s{seed}/best.pt", map_location="cpu", weights_only=False)
    vocab = ck7_l["vocab"]
    sup_c = ck7_l["c_bank"].to(dev)
    sup_a = ck7_l["a_bank"].to(dev)
    lang_model = AlgoSentenceToProgram(vocab_size=len(vocab), d_model=128, d_text=160).to(dev)
    lang_model.load_state_dict(ck7_l["model_state"])
    lang_model.eval()

    modes = ("supervised_c_a_bank", "unsupervised_proc_bank", "raw_continuous_no_bank")
    out_modes: dict[str, dict[str, float]] = {}

    for m_name in modes:
        rng_lang = np.random.default_rng(7700 + seed)
        c_use = sup_c if m_name == "supervised_c_a_bank" else (proc_c if m_name == "unsupervised_proc_bank" else None)
        a_use = sup_a if m_name == "supervised_c_a_bank" else (proc_a if m_name == "unsupervised_proc_bank" else None)

        def _run_suite(n_ep: int, split: str, use_greek: bool) -> float:
            hits = 0
            mem = DynamicChunkMemory(d_model=128)
            name_pool = HELDOUT_GREEK_NAMES if use_greek else TRAIN_CHUNK_NAMES
            name_to_rule: dict[str, int] = {}
            for nm in name_pool[:8]:
                pool_r = COMP_OOD_RULE_IDS if use_greek else ID_RULE_IDS
                rid = int(pool_r[int(rng_lang.integers(0, len(pool_r)))])
                c_i, a_i = rid // NUM_ACTIONS, rid % NUM_ACTIONS
                if m_name == "supervised_c_a_bank":
                    zc_slot, za_slot = sup_c[c_i].detach().cpu(), sup_a[a_i].detach().cpu()
                else:
                    zc_slot = _snap_vec(sup_c[c_i], proc_c)
                    za_slot = _snap_vec(sup_a[a_i], proc_a)
                mem.register_chunk(nm, [ProgramItem(kind="leaf", z=torch.cat([zc_slot, za_slot]))], verify_err=0.0)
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
                ids_e, rc_e, sg_e, ag_e, sc_e, mv_e, _ = collate_algo([(mem.slot_names(), ex.text)], vocab, 512, dev)
                with torch.no_grad():
                    out = lang_model(ids_e, rc_e, sg_e, ag_e, sc_e, mv_e)
                    prog, _ = decode_to_algo_program(out, 0, chunk_mem=mem, c_bank=c_use, a_bank=a_use)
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
                            prog, chunk_mem=mem,
                        )
                        if st != "OK" or not np.array_equal(pr_y[0].cpu().numpy(), gt_y):
                            ep_ok = False
                            break
                    hits += int(ep_ok)
                else:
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
                        prog, chunk_mem=mem,
                    )
                    if pr_st == gt_st and np.array_equal(pr_y[0].cpu().numpy(), gt_y):
                        hits += 1
            return hits / float(n_ep)

        c_id = _run_suite(60, split="train", use_greek=False)
        c_ood = _run_suite(60, split="heldout", use_greek=False)
        c_grk = _run_suite(80, split="heldout", use_greek=True)
        out_modes[m_name] = {
            "ctrl_id": c_id,
            "ctrl_ood_phrasing": c_ood,
            "ctrl_greek_alias": c_grk,
            "lang_ctrl_flow": (c_id * 60 + c_ood * 60 + c_grk * 80) / 200.0,
        }
    return out_modes


def _agg_mean_sd_ddof1(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "sample_sd_ddof1": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_seed = []

    for seed in SEEDS:
        set_seed(seed)
        ck2 = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location="cpu", weights_only=False)
        pm = ProtoMindV2(ModelConfigV2(**ck2["model_config"])).to(dev).eval()
        pm.load_state_dict(ck2["model_state"])
        ck5 = torch.load(f"runs/p5_cond_v2_s{seed}/best.pt", map_location="cpu", weights_only=False)
        proc_c = ck5["proc_c_bank"].to(dev)
        proc_a = ck5["proc_a_bank"].to(dev)

        p5 = _eval_p5_seed(seed, pm, proc_c, proc_a, dev)
        p7 = _eval_p7_seed(seed, pm, proc_c, proc_a, dev)
        per_seed.append({"seed": seed, "phase5": p5, "phase7": p7})
        print(
            f"[audit_bank_swap s{seed}] P5 id={p5['test_id']} ood={p5['test_comp_ood']} | "
            f"P7 sup={p7['supervised_c_a_bank']['lang_ctrl_flow']:.4f} "
            f"proc={p7['unsupervised_proc_bank']['lang_ctrl_flow']:.4f} "
            f"raw={p7['raw_continuous_no_bank']['lang_ctrl_flow']:.4f}",
            flush=True,
        )

    agg_p5 = {}
    for sp in ("test_id", "test_comp_ood"):
        agg_p5[sp] = {
            m: _agg_mean_sd_ddof1([r["phase5"][sp][m] for r in per_seed])
            for m in ("raw_continuous", "snap_supervised_bank", "snap_unsupervised_proc_bank")
        }
    agg_p7 = {}
    for m in ("supervised_c_a_bank", "unsupervised_proc_bank", "raw_continuous_no_bank"):
        agg_p7[m] = {
            k: _agg_mean_sd_ddof1([r["phase7"][m][k] for r in per_seed])
            for k in ("ctrl_id", "ctrl_ood_phrasing", "ctrl_greek_alias", "lang_ctrl_flow")
        }

    out = {"seeds": list(SEEDS), "sd_note": "sample SD (ddof=1)", "phase5": agg_p5, "phase7": agg_p7, "per_seed": per_seed, "elapsed_sec": time.time() - t0}
    Path("runs/audit_lang_bank_swap.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved runs/audit_lang_bank_swap.json", flush=True)


if __name__ == "__main__":
    main()
