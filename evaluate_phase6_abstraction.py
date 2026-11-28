"""Phase 6 (Task 6-4): End-to-end 3-seed Wake-Sleep Spontaneous Abstraction OFF vs ON evaluation.

Evaluates across seeds `42, 43, 44`:
- Wake-Sleep unsupervised Macro / Compound Predicate / Attribute-Relay Schema discovery (ZERO rule_id!)
- 6A: `test_4step_macro_id`, `test_4step_macro_comp_ood`, `test_56step_macro` + `wp_calls` reduction (OFF vs ON)
- 6B: `test_depth3_transfer`, `test_depth4_transfer`, `test_fewshot_k3`, `test_relay_comp_ood` (OFF vs ON)
- 6C: Poison leak resistance, anti-over-abstraction on random streams, Greek alias binding + Phase 5B execution

Outputs:
- `runs/p6_abstraction_summary.json`
- `outputs/phase6_abstraction_trace.html`
"""

from __future__ import annotations

import html
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.compound_language import compound_vocab_dict, render_compound_clause
from env_graph.compound_logic import apply_compound_rule
from train_phase5_lang import _sample_spec_lang_cat
from env_graph.concept_world import sample_random_graph
from env_graph.multistep import apply_rule_sequence
from env_graph.rules import ID_RULE_IDS
from models.abstraction_library import SpontaneousAbstractionLibrary
from models.abstraction_reasoner import (
    AbstractedCompoundSolver,
    AbstractedMultiStepSolver,
    AbstractionRetriever,
)
from models.chunk_memory import DynamicChunkMemory
from models.compound_cond import CompoundLogicReasoner
from models.compound_language import (
    CompoundSentenceToProgram,
    collate_memory_and_body,
    decode_compound_steps,
    execute_compound_program,
)
from models.graph_common import graph_exact_accuracy
from models.multistep_wm import MultiStepWorkingMemory
from models.protomind_v2 import ProtoMindV2
from train import set_seed

SEEDS = (42, 43, 44)
GREEK_CHARS = [chr(0x03B1 + i) for i in range(24)]


def _load_wm(pm: ProtoMindV2, path: Path, dev: torch.device) -> tuple[MultiStepWorkingMemory, float]:
    ck = torch.load(path, map_location=dev, weights_only=False)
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


def _load_cond(pm: ProtoMindV2, path: Path, dev: torch.device) -> tuple[CompoundLogicReasoner, float]:
    ck = torch.load(path, map_location=dev, weights_only=False)
    r = CompoundLogicReasoner(pm, n_slots=int(ck.get("n_slots", 8)), n_slot_layers=int(ck.get("n_slot_layers", 2))).to(dev)
    r.proposer.load_state_dict(ck["proposer_state"])
    r.load_procedural_memory(ck["proc_c_bank"], ck["proc_a_bank"])
    r.eval()
    return r, float(ck.get("tau_contra", 0.125))


def _load_retriever(path: Path, dev: torch.device) -> AbstractionRetriever:
    ck = torch.load(path, map_location=dev, weights_only=False)
    ret = AbstractionRetriever(d_model=int(ck.get("d_model", 128))).to(dev)
    ret.load_state_dict(ck["model_state"])
    ret.eval()
    return ret


def _load_lang(path: Path, dev: torch.device) -> tuple[CompoundSentenceToProgram, dict[str, int], int]:
    ck = torch.load(path, map_location=dev, weights_only=False)
    vocab = ck["vocab"]
    enc = CompoundSentenceToProgram(
        vocab_size=len(vocab),
        d_model=int(ck.get("d_model", 128)),
        d_text=int(ck.get("d_text", 128)),
        n_bound_layers=int(ck.get("n_bound_layers", 2)),
        n_read_layers=int(ck.get("n_read_layers", 4)),
        n_heads=4,
        max_len=int(ck.get("max_len", 512)),
        max_steps=int(ck.get("max_steps", 4)),
        rel_pos_max=int(ck.get("rel_pos_max", 16)),
    ).to(dev)
    enc.load_state_dict(ck["model_state"])
    enc.eval()
    return enc, compound_vocab_dict(vocab), int(ck.get("max_len", 512))


@torch.no_grad()
def _solve_wm_stream(
    wm: MultiStepWorkingMemory,
    ds: dict[str, torch.Tensor],
    tau_contra: float,
    max_steps: int,
    dev: torch.device,
    batch_size: int = 32,
) -> list[dict]:
    N = len(ds["support_x"])
    trajs: list[dict] = []
    for s in range(0, N, batch_size):
        res = wm.solve(
            ds["support_x"][s : s + batch_size].to(dev),
            ds["support_y"][s : s + batch_size].to(dev),
            ds["support_edges"][s : s + batch_size].to(dev),
            ds["support_mask"][s : s + batch_size].to(dev),
            ds["query_x"][s : s + batch_size].to(dev),
            ds["query_edges"][s : s + batch_size].to(dev),
            ds["query_mask"][s : s + batch_size].to(dev),
            max_steps=max_steps,
            beam_width=10,
            tau_contra=tau_contra,
            use_proc_mem=True,
        )
        for bi in range(res["pred_steps"].shape[0]):  # type: ignore[index]
            ns = int(res["pred_steps"][bi].item())  # type: ignore[index]
            trajs.append({
                "z_steps": [res["programs"][bi, t].detach().cpu() for t in range(ns)],  # type: ignore[index]
                "err": float(res["best_err"][bi].item()),  # type: ignore[index]
                "is_contra": bool(res["is_contra"][bi].item()),  # type: ignore[index]
                "gt_contra": bool(ds["is_contra"][s + bi].item() == 1) if "is_contra" in ds else False,
            })
    return trajs


@torch.no_grad()
def _solve_cond_stream(
    reasoner: CompoundLogicReasoner,
    ds: dict[str, torch.Tensor],
    tau_contra: float,
    dev: torch.device,
    batch_size: int = 32,
) -> list[dict]:
    N = len(ds["support_x"])
    exprs_out: list[dict] = []
    for s in range(0, N, batch_size):
        res = reasoner.solve(
            ds["support_x"][s : s + batch_size].to(dev),
            ds["support_y"][s : s + batch_size].to(dev),
            ds["support_edges"][s : s + batch_size].to(dev),
            ds["support_mask"][s : s + batch_size].to(dev),
            ds["query_x"][s : s + batch_size].to(dev),
            ds["query_edges"][s : s + batch_size].to(dev),
            ds["query_mask"][s : s + batch_size].to(dev),
            max_lits=2,
            tau_contra=tau_contra,
            use_proc_mem=True,
        )
        for bi in range(res["best_err"].shape[0]):  # type: ignore[index]
            exprs_out.append({
                "expr": res["best_exprs"][bi],  # type: ignore[index]
                "err": float(res["best_err"][bi].item()),  # type: ignore[index]
                "is_contra": bool(res["is_contra"][bi].item()),  # type: ignore[index]
                "gt_contra": bool(ds["is_contra"][s + bi].item() == 1) if "is_contra" in ds else False,
            })
    return exprs_out


@torch.no_grad()
def _eval_macro_split(
    solver: AbstractedMultiStepSolver,
    ds: dict[str, torch.Tensor],
    lib: SpontaneousAbstractionLibrary,
    chunk_mem: DynamicChunkMemory,
    use_abstraction: bool,
    tau_wm: float,
    dev: torch.device,
) -> tuple[float, int, int]:
    N = len(ds["support_x"])
    accs: list[torch.Tensor] = []
    tot_calls = 0
    tot_graphs = 0
    for s in range(0, N, 32):
        qx = ds["query_x"][s : s + 32].to(dev)
        qe = ds["query_edges"][s : s + 32].to(dev)
        qm = ds["query_mask"][s : s + 32].to(dev)
        qy = ds["query_y"][s : s + 32].to(dev)
        res = solver.solve(
            ds["support_x"][s : s + 32].to(dev),
            ds["support_y"][s : s + 32].to(dev),
            ds["support_edges"][s : s + 32].to(dev),
            ds["support_mask"][s : s + 32].to(dev),
            qx, qe, qm,
            lib=lib,
            chunk_mem=chunk_mem,
            max_macro_steps=3,
            use_abstraction=use_abstraction,
            tau_contra=tau_wm,
        )
        accs.append(graph_exact_accuracy(res["query_pred"], qy, qm).cpu())  # type: ignore[arg-type]
        tot_calls += int(res["wp_calls"])  # type: ignore[arg-type]
        tot_graphs += int(res.get("wp_graphs", 0))  # type: ignore[arg-type]
    return round(float(torch.cat(accs).mean().item()), 4), tot_calls, tot_graphs


@torch.no_grad()
def _eval_cond_split(
    solver: AbstractedCompoundSolver,
    ds: dict[str, torch.Tensor],
    lib: SpontaneousAbstractionLibrary,
    use_abstraction: bool,
    tau_c: float,
    dev: torch.device,
) -> float:
    N = len(ds["support_x"])
    accs: list[torch.Tensor] = []
    for s in range(0, N, 32):
        qy = ds["query_y"][s : s + 32].to(dev)
        qm = ds["query_mask"][s : s + 32].to(dev)
        res = solver.solve(
            ds["support_x"][s : s + 32].to(dev),
            ds["support_y"][s : s + 32].to(dev),
            ds["support_edges"][s : s + 32].to(dev),
            ds["support_mask"][s : s + 32].to(dev),
            ds["query_x"][s : s + 32].to(dev),
            ds["query_edges"][s : s + 32].to(dev),
            qm,
            lib=lib,
            use_abstraction=use_abstraction,
            tau_contra=tau_c,
        )
        accs.append(graph_exact_accuracy(res["query_pred"], qy, qm).cpu())  # type: ignore[arg-type]
    return round(float(torch.cat(accs).mean().item()), 4)


@torch.no_grad()
def _eval_lang_alias_reuse(
    pm: ProtoMindV2,
    enc: CompoundSentenceToProgram,
    vocab_idx: dict[str, int],
    max_len: int,
    lib: SpontaneousAbstractionLibrary,
    chunk_mem: DynamicChunkMemory,
    ds_4step: dict[str, torch.Tensor],
    seed: int,
    dev: torch.device,
) -> tuple[float, int, list[dict]]:
    """Bind unseen Greek aliases to spontaneously discovered `auto_macro`s & invoke via Phase 5B language."""
    rng = np.random.default_rng(seed + 6606)
    n_trunc = 0
    if not lib.macro_sigs:
        return 0.0, 0, []

    # Identify ground-truth rule pairs matching each discovered auto_macro purely for constructing test queries
    # (never fed into model or chunk_mem!)
    meta_macros = torch.load("data_graph/phase6/meta_macros.pt", weights_only=True)["macros"].tolist()
    probe_x = lib.probe_x[:8].to(dev)
    probe_e = lib.probe_edges[:8].to(dev)
    probe_m = lib.probe_mask[:8].to(dev)

    macro_gt_map: list[tuple[str, list[int]]] = []
    for ms in lib.macro_sigs:
        leaves = [z.to(dev) for z in chunk_mem.concretize(int(ms["slot_id"]))]
        cur_p = probe_x.clone()
        for zv in leaves:
            lg = pm.world_predictor(cur_p, probe_e, probe_m, zv.unsqueeze(0).expand(8, -1)).view(8, cur_p.shape[1], 4, 4)
            cur_p = lg.argmax(dim=-1)
        best_mi, best_agree = 0, -1.0
        for mi, mr in enumerate(meta_macros):
            gt_ys = torch.from_numpy(np.stack([apply_rule_sequence(mr, probe_x[b].cpu().numpy(), probe_e[b].cpu().numpy(), probe_m[b].cpu().numpy())[0] for b in range(8)])).to(dev)
            ag = float(((cur_p == gt_ys) & probe_m.unsqueeze(-1)).sum().item()) / float(probe_m.sum().item() * 4)
            if ag > best_agree:
                best_agree, best_mi = ag, mi
        if best_agree >= 0.90:
            macro_gt_map.append((ms["name"], meta_macros[best_mi]))

    if not macro_gt_map:
        return 0.0, 0, []

    # Bind unique unseen Greek aliases to the auto-discovered chunks
    mem_eval = DynamicChunkMemory(d_model=pm.d_model)
    for sl in chunk_mem.slots:
        mem_eval.register_chunk(sl.name, sl.program_items, verify_err=0.0, origin=sl.origin, description=sl.description)

    alias_pairs: list[tuple[str, str, list[int]]] = []
    used_g: set[str] = set()
    for auto_nm, gt_seq in macro_gt_map:
        while True:
            al = "".join(GREEK_CHARS[int(i)] for i in rng.integers(0, len(GREEK_CHARS), 3))
            if al not in used_g:
                used_g.add(al)
                break
        ok_b, _ = mem_eval.bind_alias(auto_nm, al)
        if ok_b:
            alias_pairs.append((auto_nm, al, gt_seq))

    accs: list[float] = []
    sample_logs: list[dict] = []
    cats = ("and", "and_not", "nor", "or", "nand", "xor", "rel_logic")
    n_eps = 100
    for k in range(n_eps):
        auto_nm, al, mr = alias_pairs[k % len(alias_pairs)]
        sp2 = _sample_spec_lang_cat(rng, cats[k % len(cats)], want_ood=False)
        cl2 = render_compound_clause(sp2, split="train", rng=rng, with_period=False)
        if k % 3 == 0:
            body = f"『{al}』を実行する。"
        elif k % 3 == 1:
            body = f"まず『{al}』をしてから、{cl2}。"
        else:
            body = f"{al}をしてから、{cl2}。"

        # Build query board guaranteed active
        qx_np, qe_np, qm_np, qy_np = None, None, None, None
        for _ in range(25):
            g = sample_random_graph(rng)
            cur_np, _ = apply_rule_sequence(mr, g.nodes, g.edges, g.node_mask)
            if k % 3 != 0:
                cur_np = apply_compound_rule(sp2, cur_np, g.edges, g.node_mask)
            if not np.array_equal(cur_np, g.nodes):
                qx_np, qe_np, qm_np, qy_np = g.nodes, g.edges, g.node_mask, cur_np
                break
        if qx_np is None:
            g = sample_random_graph(rng)
            cur_np, _ = apply_rule_sequence(mr, g.nodes, g.edges, g.node_mask)
            if k % 3 != 0:
                cur_np = apply_compound_rule(sp2, cur_np, g.edges, g.node_mask)
            qx_np, qe_np, qm_np, qy_np = g.nodes, g.edges, g.node_mask, cur_np

        ids, codes, segs, grps, schs, mv, nt = collate_memory_and_body(
            [(mem_eval.slot_names(), body)], vocab_idx, max_len, dev, dynamic_pad=True
        )
        n_trunc += nt
        out = enc(ids, codes, segs, grps, schs, mv)
        items = decode_compound_steps(out, ep_idx=0, chunk_mem=mem_eval)
        qx = torch.from_numpy(qx_np).to(dev)
        qe = torch.from_numpy(qe_np).to(dev)
        qm = torch.from_numpy(qm_np).to(dev)
        qy = torch.from_numpy(qy_np).to(dev)
        pred, _, tr = execute_compound_program(pm, items, mem_eval, qx, qe, qm)
        ok_ep = float(graph_exact_accuracy(pred.unsqueeze(0), qy.unsqueeze(0), qm.unsqueeze(0))[0].item())
        accs.append(ok_ep)
        if len(sample_logs) < 3 and ok_ep > 0.5 and k % 3 != 0:
            sample_logs.append({"auto_name": auto_nm, "alias": al, "body": body, "trace": tr, "exact": True})

    return round(float(np.mean(accs)), 4), n_trunc, sample_logs


def _write_html(summary: dict, s42_details: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agg = summary["aggregate"]

    ab_rows = ""
    for label, off_k, on_k in (
        ("6A: test_4step_macro_id", "4step_macro_id_off", "4step_macro_id_on"),
        ("6A: test_4step_macro_comp_ood", "4step_macro_comp_ood_off", "4step_macro_comp_ood_on"),
        ("6A: test_56step_macro", "56step_macro_off", "56step_macro_on"),
        ("6B: test_depth3_transfer", "depth3_transfer_off", "depth3_transfer_on"),
        ("6B: test_depth4_transfer", "depth4_transfer_off", "depth4_transfer_on"),
        ("6B: test_fewshot_k3 (K=3)", "fewshot_k3_off", "fewshot_k3_on"),
        ("6B: test_relay_comp_ood", "relay_comp_ood_off", "relay_comp_ood_on"),
    ):
        om, osd = agg[off_k]["mean"], agg[off_k]["std"]
        nm, nsd = agg[on_k]["mean"], agg[on_k]["std"]
        diff = nm - om
        ab_rows += (
            f"<tr><td>{html.escape(label)}</td>"
            f"<td>{om:.4f} &plusmn; {osd:.4f}</td>"
            f"<td><b>{nm:.4f} &plusmn; {nsd:.4f}</b></td>"
            f"<td><b>{diff:+.4f}</b></td></tr>"
        )

    safe_rows = ""
    for k in (
        "wp_call_reduction_pct",
        "wp_graph_reduction_pct",
        "macro_discovered",
        "pred_discovered",
        "schema_discovered",
        "macro_poison_leak_rate",
        "macro_spurious_rate",
        "cond_poison_leak_rate",
        "cond_spurious_rate",
        "lang_alias_reuse",
    ):
        safe_rows += f"<tr><td><code>{html.escape(k)}</code></td><td>{agg[k]['mean']:.4f} &plusmn; {agg[k]['std']:.4f}</td></tr>"

    mac_list = "".join(
        f"<li><code>{html.escape(s['name'])}</code> [{html.escape(s['origin'])}]: {html.escape(s['description'])}</li>"
        for s in s42_details["discovered_macros"]
    )
    pred_list = "".join(
        f"<li><code>{html.escape(p['name'])}</code>: {html.escape(p['description'])}</li>"
        for p in s42_details["discovered_preds"]
    )
    sch_list = "".join(
        f"<li><code>{html.escape(sc['name'])}</code>: {html.escape(sc['description'])}</li>"
        for sc in s42_details["discovered_schemas"]
    )
    al_list = "".join(
        f"<li><code>{html.escape(a['auto_name'])}</code> &rarr; <code>{html.escape(a['alias'])}</code>: "
        f"{html.escape(a['body'])} (exact={a['exact']})</li>"
        for a in s42_details["alias_samples"]
    )

    doc = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><title>PROTO_MIND Phase 6 Spontaneous Abstraction Report</title>
<style>
  body {{ font-family: sans-serif; margin: 24px; background: #fff; color: #111; line-height: 1.5; }}
  table {{ border-collapse: collapse; margin: 10px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #bbb; padding: 5px 10px; text-align: left; }}
  th {{ background: #f3f3f3; }}
  .box {{ border: 1px solid #ccc; padding: 12px 16px; margin: 12px 0; }}
</style></head><body>
<h1>PROTO_MIND Phase 6 Wake-Sleep Spontaneous Abstraction Report</h1>
<p>Seeds: {list(SEEDS)} | Truncation count: {summary['truncation_count']} | Peak VRAM: {summary['peak_vram_gb']} GB</p>
<h2>1. Strict OFF vs ON 3-Seed Ablation (mean &plusmn; SD)</h2>
<table><tr><th>Benchmark</th><th>Abstraction OFF</th><th>Wake-Sleep ON</th><th>Gain</th></tr>{ab_rows}</table>
<h2>2. Efficiency, Safety &amp; Language Alias Metrics (mean &plusmn; SD)</h2>
<table><tr><th>Metric</th><th>Value</th></tr>{safe_rows}</table>
<h2>3. Spontaneously Discovered Library &amp; Alias Samples (Seed 42, Zero rule_id)</h2>
<div class='box'><h3>AutoMacros</h3><ul>{mac_list}</ul>
<h3>AutoPredicates</h3><ul>{pred_list}</ul>
<h3>AutoSchemas</h3><ul>{sch_list}</ul>
<h3>Language Alias Binding + Compound Execution</h3><ul>{al_list}</ul></div>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data_graph/phase6")
    ds_all = {p.stem: torch.load(p, weights_only=True) for p in data_dir.glob("*.pt")}

    per_seed: dict[str, dict] = {}
    s42_details: dict = {}
    total_trunc = 0
    peak_vram = 0.0

    for seed in SEEDS:
        set_seed(seed)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        pm_pl = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location=dev, weights_only=False)
        pm = ProtoMindV2(ModelConfigV2(**pm_pl["model_config"])).to(dev)
        pm.load_state_dict(pm_pl["model_state"])
        pm.eval()

        wm, tau_wm = _load_wm(pm, Path(f"runs/p4_wm_v4_s{seed}/best.pt"), dev)
        reasoner, tau_c = _load_cond(pm, Path(f"runs/p5_cond_v2_s{seed}/best.pt"), dev)
        ret = _load_retriever(Path(f"runs/p6_retriever_s{seed}/best.pt"), dev)
        enc, vocab_idx, max_len = _load_lang(Path(f"runs/p5_lang_s{seed}/best.pt"), dev)

        lib = SpontaneousAbstractionLibrary(probe_seed=6061, n_probe=32)
        chunk_mem = DynamicChunkMemory(d_model=pm.d_model)

        # --- Wake-Sleep Macro Consolidation (ZERO rule_id!) ---
        wake_m_trajs = _solve_wm_stream(wm, ds_all["wake_macro_stream"], tau_wm, max_steps=3, dev=dev)
        # Check poison leak: how many gt_contra episodes slipped past verification into `clean`
        n_gt_contra_m = sum(1 for tr in wake_m_trajs if tr["gt_contra"])
        n_leak_m = sum(1 for tr in wake_m_trajs if tr["gt_contra"] and (not tr["is_contra"]) and tr["err"] < tau_wm)
        macro_poison_leak = n_leak_m / max(1, n_gt_contra_m)
        m_stat = lib.consolidate_macros(pm, wake_m_trajs, chunk_mem, tau_write=tau_wm, min_freq=4, mdl_overhead=3.5, max_macros=16)

        # Anti-over-abstraction guard on structureless random macro stream
        lib_rm = SpontaneousAbstractionLibrary(probe_seed=6061, n_probe=32)
        mem_rm = DynamicChunkMemory(d_model=pm.d_model)
        rand_m_trajs = _solve_wm_stream(wm, ds_all["rand_macro_stream"], tau_wm, max_steps=2, dev=dev)
        rm_stat = lib_rm.consolidate_macros(pm, rand_m_trajs, mem_rm, tau_write=tau_wm, min_freq=4, mdl_overhead=3.5, max_macros=16)
        macro_spurious = rm_stat["n_macros"] / max(1, len(rand_m_trajs))

        # --- Wake-Sleep Predicate Consolidation ---
        wake_c_exprs = _solve_cond_stream(reasoner, ds_all["wake_cond_stream"], tau_c, dev=dev)
        n_gt_contra_c = sum(1 for x in wake_c_exprs if x["gt_contra"])
        n_leak_c = sum(1 for x in wake_c_exprs if x["gt_contra"] and (not x["is_contra"]) and x["err"] < tau_c)
        cond_poison_leak = n_leak_c / max(1, n_gt_contra_c)
        c_stat = lib.consolidate_predicates(
            pm, wake_c_exprs, reasoner.proc_c_bank, tau_write=tau_c, min_freq=4, min_distinct_actions=2, max_preds=16
        )

        lib_rc = SpontaneousAbstractionLibrary(probe_seed=6061, n_probe=32)
        rand_c_exprs = _solve_cond_stream(reasoner, ds_all["rand_cond_stream"], tau_c, dev=dev)
        rc_stat = lib_rc.consolidate_predicates(
            pm, rand_c_exprs, reasoner.proc_c_bank, tau_write=tau_c, min_freq=4, min_distinct_actions=2, max_preds=16
        )
        cond_spurious = rc_stat["n_preds"] / max(1, len(rand_c_exprs))

        # --- Wake-Sleep Relay Schema Consolidation ---
        wake_r_trajs = _solve_wm_stream(wm, ds_all["wake_relay_stream"], tau_wm, max_steps=2, dev=dev)
        r_stat = lib.consolidate_relay_schemas(pm, wake_r_trajs, tau_write=tau_wm, min_distinct_instances=5)

        # --- Strict OFF vs ON A/B Evaluations ---
        m_solver = AbstractedMultiStepSolver(wm, retriever=ret)
        c_solver = AbstractedCompoundSolver(reasoner, retriever=ret)

        acc_4id_off, calls_4id_off, graphs_4id_off = _eval_macro_split(m_solver, ds_all["test_4step_macro_id"], lib, chunk_mem, False, tau_wm, dev)
        acc_4id_on, calls_4id_on, graphs_4id_on = _eval_macro_split(m_solver, ds_all["test_4step_macro_id"], lib, chunk_mem, True, tau_wm, dev)

        acc_4ood_off, calls_4ood_off, graphs_4ood_off = _eval_macro_split(m_solver, ds_all["test_4step_macro_comp_ood"], lib, chunk_mem, False, tau_wm, dev)
        acc_4ood_on, calls_4ood_on, graphs_4ood_on = _eval_macro_split(m_solver, ds_all["test_4step_macro_comp_ood"], lib, chunk_mem, True, tau_wm, dev)

        acc_56_off, calls_56_off, graphs_56_off = _eval_macro_split(m_solver, ds_all["test_56step_macro"], lib, chunk_mem, False, tau_wm, dev)
        acc_56_on, calls_56_on, graphs_56_on = _eval_macro_split(m_solver, ds_all["test_56step_macro"], lib, chunk_mem, True, tau_wm, dev)

        tot_off_calls = calls_4id_off + calls_4ood_off + calls_56_off
        tot_on_calls = calls_4id_on + calls_4ood_on + calls_56_on
        call_red_pct = round(100.0 * (tot_off_calls - tot_on_calls) / max(1, tot_off_calls), 2)
        tot_off_graphs = graphs_4id_off + graphs_4ood_off + graphs_56_off
        tot_on_graphs = graphs_4id_on + graphs_4ood_on + graphs_56_on
        graph_red_pct = round(100.0 * (tot_off_graphs - tot_on_graphs) / max(1, tot_off_graphs), 2)

        acc_d3_off = _eval_cond_split(c_solver, ds_all["test_depth3_transfer"], lib, False, tau_c, dev)
        acc_d3_on = _eval_cond_split(c_solver, ds_all["test_depth3_transfer"], lib, True, tau_c, dev)

        acc_d4_off = _eval_cond_split(c_solver, ds_all["test_depth4_transfer"], lib, False, tau_c, dev)
        acc_d4_on = _eval_cond_split(c_solver, ds_all["test_depth4_transfer"], lib, True, tau_c, dev)

        acc_fs_off = _eval_cond_split(c_solver, ds_all["test_fewshot_k3"], lib, False, tau_c, dev)
        acc_fs_on = _eval_cond_split(c_solver, ds_all["test_fewshot_k3"], lib, True, tau_c, dev)

        acc_rel_off, _, _ = _eval_macro_split(m_solver, ds_all["test_relay_comp_ood"], lib, chunk_mem, False, tau_wm, dev)
        acc_rel_on, _, _ = _eval_macro_split(m_solver, ds_all["test_relay_comp_ood"], lib, chunk_mem, True, tau_wm, dev)

        lang_alias_acc, nt_l, al_samples = _eval_lang_alias_reuse(
            pm, enc, vocab_idx, max_len, lib, chunk_mem, ds_all["test_4step_macro_id"], seed, dev
        )
        total_trunc += nt_l
        if dev.type == "cuda":
            peak_vram = max(peak_vram, round(torch.cuda.max_memory_allocated() / 1024**3, 3))

        seed_m = {
            "macro_discovered": float(m_stat["n_macros"]),
            "pred_discovered": float(c_stat["n_preds"]),
            "schema_discovered": float(r_stat["n_schemas"]),
            "macro_poison_leak_rate": round(macro_poison_leak, 4),
            "macro_spurious_rate": round(macro_spurious, 4),
            "cond_poison_leak_rate": round(cond_poison_leak, 4),
            "cond_spurious_rate": round(cond_spurious, 4),
            "4step_macro_id_off": acc_4id_off,
            "4step_macro_id_on": acc_4id_on,
            "4step_macro_comp_ood_off": acc_4ood_off,
            "4step_macro_comp_ood_on": acc_4ood_on,
            "56step_macro_off": acc_56_off,
            "56step_macro_on": acc_56_on,
            "wp_calls_off": float(tot_off_calls),
            "wp_calls_on": float(tot_on_calls),
            "wp_call_reduction_pct": call_red_pct,
            "wp_graphs_off": float(tot_off_graphs),
            "wp_graphs_on": float(tot_on_graphs),
            "wp_graph_reduction_pct": graph_red_pct,
            "depth3_transfer_off": acc_d3_off,
            "depth3_transfer_on": acc_d3_on,
            "depth4_transfer_off": acc_d4_off,
            "depth4_transfer_on": acc_d4_on,
            "fewshot_k3_off": acc_fs_off,
            "fewshot_k3_on": acc_fs_on,
            "relay_comp_ood_off": acc_rel_off,
            "relay_comp_ood_on": acc_rel_on,
            "lang_alias_reuse": lang_alias_acc,
        }
        per_seed[str(seed)] = seed_m
        print(json.dumps({"seed": seed, **seed_m}, ensure_ascii=False), flush=True)

        if seed == 42:
            s42_details = {
                "discovered_macros": [{"name": sl.name, "origin": sl.origin, "description": sl.description} for sl in chunk_mem.slots],
                "discovered_preds": [{"name": ap.name, "description": ap.description} for ap in lib.predicates],
                "discovered_schemas": [{"name": sc.name, "description": sc.description} for sc in lib.schemas],
                "alias_samples": al_samples,
            }

    agg = {}
    for k in per_seed[str(SEEDS[0])]:
        vals = [per_seed[str(s)][k] for s in SEEDS]
        agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=0)), 4)}

    summary = {
        "seeds": list(SEEDS),
        "truncation_count": total_trunc,
        "peak_vram_gb": peak_vram,
        "sec": round(time.time() - t0, 1),
        "per_seed": per_seed,
        "aggregate": agg,
    }
    Path("runs/p6_abstraction_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_html(summary, s42_details, Path("outputs/phase6_abstraction_trace.html"))
    print(json.dumps({"aggregate": agg, "truncation_count": total_trunc, "peak_vram_gb": peak_vram}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
