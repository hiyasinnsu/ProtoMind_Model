"""Simple thinking-trace visualizer (CLI text + minimal HTML report) for ProtoMindV1."""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ModelConfig, ModelConfigV15, TrainConfig, TrainConfigV15
from env.generator import META_AMBIGUOUS, META_CONTRADICTORY, META_NAMES, META_SOLVABLE
from models.common import predict_grid_from_logits
from train import build_model

SHAPE_CHARS = {0: ".", 1: "O", 2: "T", 3: "S", 4: "D"}  # Circle, Triangle, Square, Diamond
SIZE_CHARS = {0: "", 1: "s", 2: "L"}
COLOR_BG = {
    0: "#ffffff",
    1: "#f8d7da",
    2: "#d1ecf1",
    3: "#d4edda",
    4: "#fff3cd",
    5: "#e2d9f3",
    6: "#fce5cd",
}


def grid_to_ascii(grid: torch.Tensor) -> str:
    lines = []
    g = grid.cpu()
    for r in range(5):
        cells = []
        for c in range(5):
            col, shp, siz = int(g[r, c, 0]), int(g[r, c, 1]), int(g[r, c, 2])
            if col == 0:
                cells.append("  .  ")
            else:
                cells.append(f"C{col}{SHAPE_CHARS.get(shp, '?')}{SIZE_CHARS.get(siz, '?')} ")
        lines.append(" ".join(cells))
    return "\n".join(lines)


def grid_to_html_table(grid: torch.Tensor, title: str = "") -> str:
    g = grid.cpu()
    rows_html = []
    for r in range(5):
        tds = []
        for c in range(5):
            col, shp, siz = int(g[r, c, 0]), int(g[r, c, 1]), int(g[r, c, 2])
            bg = COLOR_BG.get(col, "#ffffff")
            txt = "." if col == 0 else f"C{col}{SHAPE_CHARS.get(shp, '?')}{SIZE_CHARS.get(siz, '?')}"
            tds.append(f"<td style='background:{bg};width:42px;height:30px;text-align:center;font-family:monospace;font-size:12px;'>{html.escape(txt)}</td>")
        rows_html.append("<tr>" + "".join(tds) + "</tr>")
    cap = f"<div><b>{html.escape(title)}</b></div>" if title else ""
    return f"<div style='display:inline-block;margin:4px;vertical-align:top;'>{cap}<table border='1' cellspacing='0' cellpadding='2'>{''.join(rows_html)}</table></div>"


def mask_to_html_table(mask_5x5: torch.Tensor, title: str = "") -> str:
    m = mask_5x5.cpu()
    rows_html = []
    for r in range(5):
        tds = []
        for c in range(5):
            v = float(m[r, c].item())
            shade = max(140, min(255, int(255 - round(v * 110))))
            bg = f"rgb({shade},{shade},{shade})"
            tds.append(f"<td style='background:{bg};width:42px;height:30px;text-align:center;font-family:monospace;font-size:11px;'>{v:.2f}</td>")
        rows_html.append("<tr>" + "".join(tds) + "</tr>")
    cap = f"<div><b>{html.escape(title)}</b></div>" if title else ""
    return f"<div style='display:inline-block;margin:4px;vertical-align:top;'>{cap}<table border='1' cellspacing='0' cellpadding='2'>{''.join(rows_html)}</table></div>"


def _trace_episode(
    model: torch.nn.Module,
    ex_x: torch.Tensor,
    ex_y: torch.Tensor,
    qx: torch.Tensor,
    device: torch.device,
) -> tuple[list[dict], torch.Tensor, list[torch.Tensor], torch.Tensor | None]:
    with torch.no_grad():
        out = model(ex_x.unsqueeze(0).to(device), ex_y.unsqueeze(0).to(device), qx.unsqueeze(0).to(device))
    rows = []
    for t_idx, st in enumerate(out["step_outputs"], start=1):
        probs = torch.softmax(st["meta_logits"][0], dim=-1).cpu().tolist()
        weights = st["hyp_weights"][0].cpu().tolist()
        rows.append({
            "step": t_idx,
            "min_ver_err": float(st["min_ver_err"][0].item()),
            "max_ex_ver_err": float(st["max_ex_ver_err"][0].item()),
            "js_mean": float(st["js_mean"][0].item()),
            "js_max": float(st["js_max"][0].item()),
            "halt_prob": float(torch.sigmoid(st["halt_logit"][0]).item()),
            "meta_probs": [round(p, 3) for p in probs],
            "hyp_weights": [round(w, 3) for w in weights],
        })
    pred_grid = predict_grid_from_logits(out["logits"])[0].cpu()
    hyp_grids = [predict_grid_from_logits(tuple(lg[:, m] for lg in out["hyp_logits"]))[0].cpu() for m in range(len(out["hyp_weights"][0]))]
    cond_mask_5x5 = None
    if "cond_mask" in out:
        best_h = int(out["verify_err"][0].argmin().item())
        cond_mask_5x5 = out["cond_mask"][0, best_h].reshape(5, 5).cpu()
    return rows, pred_grid, hyp_grids, cond_mask_5x5


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize ProtoMindV1 thinking trace")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out", type=str, default="outputs/thinking_trace.html")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    m_type = ckpt["model_type"]
    if m_type not in ("protomind", "protomind_v15"):
        raise ValueError("visualize.py expects a protomind or protomind_v15 checkpoint")

    is_v15 = m_type == "protomind_v15"
    m_cls = ModelConfigV15 if is_v15 else ModelConfig
    t_cls = TrainConfigV15 if is_v15 else TrainConfig
    mcfg = m_cls(**{
        k: (tuple(v) if isinstance(v, list) else v)
        for k, v in ckpt.get("model_config", {}).items()
        if hasattr(m_cls, k)
    })
    tcfg = t_cls(**{
        k: (tuple(v) if isinstance(v, list) else v)
        for k, v in ckpt.get("train_config", {}).items()
        if hasattr(t_cls, k)
    })
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)

    model = build_model(m_type, mcfg, tcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    data_dir = Path(args.data_dir)
    test_id = torch.load(data_dir / "test_id.pt", map_location="cpu", weights_only=True)
    test_comp = torch.load(data_dir / "test_comp_ood.pt", map_location="cpu", weights_only=True)
    test_rule = torch.load(data_dir / "test_rule_ood.pt", map_location="cpu", weights_only=True)

    cases: list[tuple[str, dict[str, torch.Tensor], int]] = []
    for lbl, title in (
        (META_SOLVABLE, "ID SOLVABLE"),
        (META_AMBIGUOUS, "ID AMBIGUOUS"),
        (META_CONTRADICTORY, "ID CONTRADICTORY"),
    ):
        idxs = (test_id["meta_label"] == lbl).nonzero(as_tuple=False).flatten()
        if len(idxs) > 0:
            cases.append((title, test_id, int(idxs[0].item())))

    comp_solv = (test_comp["meta_label"] == META_SOLVABLE).nonzero(as_tuple=False).flatten()
    if len(comp_solv) > 0:
        cases.append(("Comp-OOD SOLVABLE", test_comp, int(comp_solv[0].item())))
    if len(test_rule["query_x"]) > 0:
        cases.append(("Rule-OOD (Unseen Operation)", test_rule, 0))

    html_sections = []
    for title, split_data, idx in cases:
        ex_x = split_data["examples_x"][idx]
        ex_y = split_data["examples_y"][idx]
        qx = split_data["query_x"][idx]
        qy = split_data["query_y"][idx]
        true_lbl = int(split_data["meta_label"][idx].item())
        true_name = META_NAMES.get(true_lbl, "RULE_OOD")

        rows, pred_grid, hyp_grids, cond_mask_5x5 = _trace_episode(model, ex_x, ex_y, qx, device)
        print(f"\n=== {title} (true={true_name}) ===")
        for r in rows:
            print(
                f"  step {r['step']}: min_ver={r['min_ver_err']:.4f}, max_ex_ver={r['max_ex_ver_err']:.4f}, "
                f"js_mean={r['js_mean']:.4f}, js_max={r['js_max']:.4f}, "
                f"meta_p={r['meta_probs']}, halt_p={r['halt_prob']:.3f}"
            )

        grids_html = []
        for k in range(ex_x.shape[0]):
            grids_html.append(grid_to_html_table(ex_x[k], f"Ex{k+1} X") + grid_to_html_table(ex_y[k], f"Ex{k+1} Y"))
        q_bundle = (
            grid_to_html_table(qx, "Query X")
            + grid_to_html_table(qy, "True Query Y")
            + grid_to_html_table(pred_grid, "Model Pred Y")
        )
        if cond_mask_5x5 is not None:
            q_bundle += mask_to_html_table(cond_mask_5x5, "Discovered Cond Mask")
        grids_html.append(q_bundle)
        hyp_html = "".join(grid_to_html_table(hg, f"Hyp{m} (w={rows[-1]['hyp_weights'][m]})") for m, hg in enumerate(hyp_grids))

        table_rows = "".join(
            f"<tr><td>{r['step']}</td><td>{r['min_ver_err']:.4f}</td><td>{r['max_ex_ver_err']:.4f}</td>"
            f"<td>{r['js_mean']:.4f}</td><td>{r['js_max']:.4f}</td><td>{r['halt_prob']:.3f}</td>"
            f"<td>{r['meta_probs']}</td><td>{r['hyp_weights']}</td></tr>"
            for r in rows
        )
        trace_table = (
            "<table border='1' cellspacing='0' cellpadding='4' style='border-collapse:collapse;font-family:monospace;font-size:12px;'>"
            "<tr><th>Step</th><th>min_ver_err</th><th>max_ex_ver</th><th>js_mean</th><th>js_max</th><th>halt_p</th><th>meta_probs [S,A,C]</th><th>hyp_weights</th></tr>"
            f"{table_rows}</table>"
        )

        clar_html = ""
        if true_lbl == META_AMBIGUOUS and int(split_data["best_cand_idx"][idx].item()) >= 0:
            cx = split_data["cand_x"][idx]
            cy = split_data["cand_y"][idx]
            best_c = int(split_data["best_cand_idx"][idx].item())
            with torch.no_grad():
                scores = model.score_candidates(ex_x.unsqueeze(0).to(device), ex_y.unsqueeze(0).to(device), cx.unsqueeze(0).to(device))[0]
                chosen = int(scores.argmax().item())
            ex4_x = torch.cat([ex_x, cx[chosen : chosen + 1]], dim=0)
            ex4_y = torch.cat([ex_y, cy[chosen : chosen + 1]], dim=0)
            rows4, pred4, _, _ = _trace_episode(model, ex4_x, ex4_y, qx, device)
            print(f"  [Active Question] model_chosen={chosen}, oracle_best={best_c}, scores={[round(float(s), 4) for s in scores.cpu().tolist()]}")
            print(f"  [After Question step {rows4[-1]['step']}] min_ver={rows4[-1]['min_ver_err']:.4f}, js_mean={rows4[-1]['js_mean']:.4f}, meta_p={rows4[-1]['meta_probs']}")
            t4_rows = "".join(
                f"<tr><td>{r['step']}</td><td>{r['min_ver_err']:.4f}</td><td>{r['max_ex_ver_err']:.4f}</td>"
                f"<td>{r['js_mean']:.4f}</td><td>{r['js_max']:.4f}</td><td>{r['meta_probs']}</td></tr>"
                for r in rows4
            )
            clar_html = (
                f"<h4>Active Clarification: chosen={chosen} (oracle={best_c}), scores={[round(float(s), 3) for s in scores.cpu().tolist()]}</h4>"
                + grid_to_html_table(cx[chosen], "Asked Cand X")
                + grid_to_html_table(cy[chosen], "Observed Cand Y")
                + grid_to_html_table(pred4, "Post-Question Pred Y")
                + "<table border='1' cellspacing='0' cellpadding='4' style='border-collapse:collapse;font-family:monospace;font-size:12px;'>"
                + "<tr><th>Step</th><th>min_ver_err</th><th>max_ex_ver</th><th>js_mean</th><th>js_max</th><th>meta_probs</th></tr>"
                + f"{t4_rows}</table>"
            )

        html_sections.append(
            f"<section style='margin-bottom:24px;padding:12px;border:1px solid #999;'>"
            f"<h3>{html.escape(title)} (true: {html.escape(true_name)})</h3>"
            f"<div>{''.join(grids_html)}</div>"
            f"<div><h4>Hypotheses at final step</h4>{hyp_html}</div>"
            f"<h4>Step-by-step Thinking Trace</h4>{trace_table}{clar_html}</section>"
        )

    full_html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>ProtoMind Thinking Trace</title></head>"
        "<body style='background:#fff;color:#000;font-family:sans-serif;margin:16px;'>"
        f"<h2>ProtoMind Thinking Trace ({html.escape(str(args.checkpoint))})</h2>"
        "<p>Legend: C1..C6=Color, O/T/S/D=Shape, s/L=Size, .=Empty</p>"
        f"{''.join(html_sections)}</body></html>"
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(full_html, encoding="utf-8")
    print(f"\nSaved HTML trace to {out_path}")


if __name__ == "__main__":
    main()
