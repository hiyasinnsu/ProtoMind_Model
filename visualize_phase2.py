"""Minimal white-background HTML trace visualizer for Phase 2 (`ConceptWorld` + Memory + LoRA)."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import torch

from config import ModelConfigV2
from env_graph.concept_world import ATTR_NAMES, EDGE_TYPE_NAMES, MAX_ENTITIES
from env_graph.generator import META_NAMES, ROLE_TEACH, ROLE_DISTRACTOR, ROLE_POISON, ROLE_RECALL, ROLE_REVISION
from models.graph_common import graph_exact_accuracy, predict_graph_from_logits
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch

ROLE_LABELS = {
    ROLE_TEACH: "TEACH",
    ROLE_DISTRACTOR: "DISTRACTOR",
    ROLE_POISON: "POISON_CONTRA",
    ROLE_RECALL: "RECALL_1SHOT",
    ROLE_REVISION: "BELIEF_REVISION",
}


def _fmt_graph_compact(nodes: torch.Tensor, edges: torch.Tensor, mask: torch.Tensor) -> str:
    n_act = int(mask.sum().item())
    rows = []
    for i in range(n_act):
        attrs = "/".join(f"{ATTR_NAMES[a][0]}:{int(nodes[i, a].item())}" for a in range(4))
        out_edges = [
            f"{i}->{j}({EDGE_TYPE_NAMES[int(edges[i, j].item())][:3]})"
            for j in range(n_act)
            if int(edges[i, j].item()) > 0
        ]
        e_str = ", ".join(out_edges) if out_edges else "-"
        rows.append(f"E{i}[{attrs}] edges: {e_str}")
    return "<br>".join(html.escape(r) for r in rows)


def build_phase2_trace_html(
    ckpt_path: Path,
    data_dir: Path,
    out_html: Path,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    m_cfg = ModelConfigV2(**payload["model_config"])
    model = ProtoMindV2(m_cfg).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()

    eval_json_path = ckpt_path.parent / "eval_phase2.json"
    eval_data = json.loads(eval_json_path.read_text(encoding="utf-8")) if eval_json_path.exists() else {}

    # Sample 1 Type 0 session trace comparing Mem OFF vs UnprotectedWrite vs Mem ON
    sess_std = torch.load(data_dir / "sess_test_std.pt", weights_only=True)
    sb = _to_device_batch(sess_std, torch.tensor([0]), device)

    with torch.no_grad():
        outs_off = model.forward_session(sb, n_steps=2, use_memory=False)
        outs_unp = model.forward_session(sb, n_steps=2, use_memory=True, unprotected_write=True)
        outs_on = model.forward_session(sb, n_steps=2, use_memory=True, unprotected_write=False)

    sess_rows = []
    for t in range(5):
        role = ROLE_LABELS.get(int(sb["ep_role"][0, t].item()), str(t))
        meta = META_NAMES[int(sb["meta_label"][0, t].item())]
        qm = sb["query_mask"][0, t].unsqueeze(0)
        qy = sb["query_y"][0, t].unsqueeze(0)
        acc_off = int(graph_exact_accuracy(predict_graph_from_logits(outs_off[t]["query_logits"], qm), qy, qm).item())
        acc_unp = int(graph_exact_accuracy(predict_graph_from_logits(outs_unp[t]["query_logits"], qm), qy, qm).item())
        acc_on = int(graph_exact_accuracy(predict_graph_from_logits(outs_on[t]["query_logits"], qm), qy, qm).item())
        wg = float(outs_on[t]["write_gate"][0].item())
        rg = float(outs_on[t]["read_gate"][0].item())
        ms_err = float(outs_on[t]["mem_sup_err"][0].item())
        verr = float(outs_on[t]["verify_err"][0].item())
        jsd = float(outs_on[t]["jsd"][0].item())
        q_in = _fmt_graph_compact(sb["query_x"][0, t], sb["query_edges"][0, t], sb["query_mask"][0, t])
        sess_rows.append(
            f"<tr><td>ep {t}</td><td>{role}</td><td>{meta}</td>"
            f"<td>{verr:.3f}</td><td>{jsd:.3f}</td>"
            f"<td>{wg:.3f}</td><td>{rg:.3f}</td><td>{ms_err:.3f}</td>"
            f"<td>{acc_off}</td><td>{acc_unp}</td><td>{acc_on}</td>"
            f"<td style='font-size:11px'>{q_in}</td></tr>"
        )

    # Single-episode Rule-OOD vs ID check
    test_id = torch.load(data_dir / "test_id.pt", weights_only=True)
    rule_ood = torch.load(data_dir / "test_rule_ood.pt", weights_only=True)
    ep_rows = []
    for label, dset, idx in [
        ("ID_SOLVABLE", test_id, int((test_id["meta_label"] == 0).nonzero()[0].item())),
        ("ID_AMBIGUOUS", test_id, int((test_id["meta_label"] == 1).nonzero()[0].item())),
        ("ID_CONTRADICTORY", test_id, int((test_id["meta_label"] == 2).nonzero()[0].item())),
        ("RULE_OOD", rule_ood, 0),
    ]:
        eb = _to_device_batch(dset, torch.tensor([idx]), device)
        with torch.no_grad():
            o = model(
                eb["support_x"], eb["support_y"], eb["support_edges"], eb["support_mask"],
                eb["query_x"], eb["query_edges"], eb["query_mask"], use_memory=False,
            )
        probs = torch.softmax(o["meta_logits"][0], dim=-1).cpu().tolist()
        acc = int(graph_exact_accuracy(
            predict_graph_from_logits(o["query_logits"], eb["query_mask"]), eb["query_y"], eb["query_mask"]
        ).item())
        cmask = o["cond_mask"][0, :int(eb["query_mask"][0].sum().item())].cpu().tolist()
        cmask_str = ", ".join(f"{v:.2f}" for v in cmask)
        ep_rows.append(
            f"<tr><td>{label}</td><td>{float(o['verify_err'][0].item()):.4f}</td>"
            f"<td>{float(o['jsd'][0].item()):.4f}</td>"
            f"<td>[{probs[0]:.2f}, {probs[1]:.2f}, {probs[2]:.2f}]</td>"
            f"<td>{acc}</td><td><code>[{cmask_str}]</code></td></tr>"
        )

    lora_section = ""
    if "fast_lora_continual" in eval_data:
        fl = eval_data["fast_lora_continual"]
        r_rows = "".join(
            f"<tr><td>{html.escape(r['rule'])}</td><td>{r['accepted']} ({html.escape(r['reason'])})</td>"
            f"<td>{r['err_before']:.3f} -> {r['err_after']:.3f}</td>"
            f"<td>{r['base_query_acc']:.3f} -> {r['adapt_query_acc']:.3f}</td></tr>"
            for r in fl.get("per_rule", [])
        )
        lora_section = f"""
        <h2>3. FastLoRAAdapter Online Continual Learning</h2>
        <p>OOD accepted: {fl['ood_rules_accepted']} | Contra rejected: {fl['contra_batches_rejected']} |
        OOD Query Mean: {fl['ood_base_acc_mean']:.4f} -&gt; {fl['ood_adapt_acc_mean']:.4f} |
        ID Forgetting: {fl['id_forgetting']:.4f}</p>
        <table>
          <tr><th>OOD Rule</th><th>Status</th><th>Support VerifyErr</th><th>Held-out Query Acc</th></tr>
          {r_rows}
        </table>
        """

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ProtoMindV2 ConceptWorld &amp; Memory Trace</title>
<style>
  body {{ background: #ffffff; color: #111111; font-family: sans-serif; margin: 24px; }}
  h1, h2 {{ font-size: 18px; margin-top: 22px; }}
  table {{ border-collapse: collapse; margin-top: 8px; width: 100%; }}
  th, td {{ border: 1px solid #888888; padding: 6px 8px; text-align: left; vertical-align: top; font-size: 13px; }}
  th {{ background: #f2f2f2; }}
</style>
</head>
<body>
<h1>ProtoMindV2 ConceptWorld &amp; Multi-Timescale Memory Trace</h1>
<p>Checkpoint: <code>{html.escape(str(ckpt_path))}</code></p>

<h2>1. Single-Episode Diagnostics</h2>
<table>
  <tr><th>Type</th><th>VerifyErr</th><th>JSD</th><th>Meta Probs [Solv, Amb, Con]</th><th>Query Exact</th><th>Discovered Cond Mask</th></tr>
  {''.join(ep_rows)}
</table>

<h2>2. Multi-Episode Session Timeline (Sample 0)</h2>
<table>
  <tr>
    <th>Step</th><th>Role</th><th>Meta</th><th>VerifyErr</th><th>JSD</th>
    <th>WriteGate</th><th>ReadGate</th><th>MemSupErr</th>
    <th>MemOFF Acc</th><th>Unprot Acc</th><th>MemON Acc</th><th>Query Graph</th>
  </tr>
  {''.join(sess_rows)}
</table>

{lora_section}
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_doc, encoding="utf-8")
    print(f"Wrote HTML trace -> {out_html}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize Phase 2 ConceptWorld & Memory trace")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data_graph/smoke")
    parser.add_argument("--out", type=str, default="outputs/concept_memory_trace.html")
    args = parser.parse_args()
    build_phase2_trace_html(Path(args.ckpt), Path(args.data_dir), Path(args.out))


if __name__ == "__main__":
    main()
