"""Step 3A ②: 発話器の自己監視データ（自分の耳で読み返して内部判断と一致した発話だけを残す）。

人が応答文のテンプレートを書く代わりに、エージェント自身を訓練用の小世界対話（small_world_train / cal）で動かし、
実行時に発話器へ届く本物の入力欄を集める。各入力について発話器から複数の軌道（貪欲 1 本＋温度サンプリング K 本）を出させ、
自分の読解器（耳）で読み返した命題を照合器にかけ、

  - 応答が問いと同じ状況について述べているか（照合器の SAME）
  - その主張の極性が内部判断（ThoughtBox の極性）と一致しているか
  - 回答すべき場面で質問になっていないか
  - 自前の素の言語モデルで測った流暢さが、置き換える貪欲応答より劣らないか（相対比較、固定閾値なし）

を確かめる。内部判断と一致した軌道だけを教材に残す（原則 4：自前モデルの複数軌道の差分強化）。
評価用の採点器・評価分割の正解ラベルは使わない（原則 7）。対象は回答（KNOWN / DERIVED、極性 ±1）の場面だけ。
封印ファイル・評価分割（val / val2 / val3 / val4）には触れない。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.eval_meta_v1 import GEN, ProtoMindRunner  # noqa: E402
from models.speech_realizer import thoughtbox_to_speech_fields  # noqa: E402
from scripts.eval_small_world_meta import normalize_small_world_doc  # noqa: E402

ENV_SPLITS = ("data_jpn_v2/small_world_train.jsonl", "data_jpn_v2/small_world_cal.jsonl")
FORBIDDEN = ("small_world_val", "meta_eval_v1", "sealed_results")
MATCH_SAME, MATCH_ENTAILED = 0, 4  # relate_many_probs の列: SAME, NEG, EXC, UNR, ENT


def _load_env(path: str) -> dict[str, Any]:
    if any(m in path for m in FORBIDDEN):
        raise RuntimeError(f"evaluation / sealed split refused: {path}")
    raw = [json.loads(x) for x in (ROOT / path).read_text(encoding="utf-8").splitlines() if x.strip()]
    for d in raw:  # 評価軸の名前は使わない（環境として対話を流すだけ）
        for c in d["cases"]:
            c.setdefault("axis", "env")
    tmp = ROOT / "runs" / "sr_selfmonitor" / (Path(path).stem + "_env.jsonl")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in raw) + "\n", encoding="utf-8")
    doc, _ = normalize_small_world_doc(tmp)
    return doc


@torch.no_grad()
def _sample(sr: Any, prompt_ids: list[int], temperature: float, gen: torch.Generator) -> str:
    """Temperature-sampled trajectory of the speech LoRA (training-data generation only; runtime stays greedy)."""
    lm, inp, dev = sr.lm, sr.inp, sr.device
    ctx = int(getattr(lm, "ctx", 512))
    out: list[int] = []
    with sr.adapter.active(lm):
        logits, kvs, pos = lm.forward_with_cache(torch.tensor([prompt_ids[-ctx:]], dtype=torch.long, device=dev))
        for _ in range(sr.max_new):
            lg = logits.reshape(-1, logits.shape[-1])[-1].float() / max(1e-3, temperature)
            nxt = int(torch.multinomial(torch.softmax(lg, -1).cpu(), 1, generator=gen).item())
            if nxt in inp.stop_ids or pos >= ctx:
                break
            out.append(nxt)
            logits, kvs, pos = lm.forward_with_cache(
                torch.tensor([[nxt]], dtype=torch.long, device=dev), past_kvs=kvs, pos_offset=pos
            )
    return sr.vocab.decode(out).split("\n", 1)[0].strip() if out else ""


@torch.no_grad()
def _lm_nll(sr: Any, question: str, reply: str) -> float:
    """Mean per-token NLL of `reply` after `question` under the bare language model (speech LoRA off).

    The system's own sense of fluency: a trajectory is kept only if the bare LM finds it no less natural than the
    greedy reply it replaces (a relative comparison; no fixed threshold).
    """
    lm, inp, voc, dev = sr.lm, sr.inp, sr.vocab, sr.device
    q_ids = [inp.turn_a] + voc.encode(question.strip()) + [inp.turn_b]
    r_ids = voc.encode(reply.strip()) + [inp.end]
    ctx = int(getattr(lm, "ctx", 512))
    ids = (q_ids + r_ids)[-ctx:]
    n_r = min(len(r_ids), len(ids) - 1)
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=dev)
    logits = lm(x).float()
    nll = torch.nn.functional.cross_entropy(logits[0, -n_r:], y[0, -n_r:], reduction="mean")
    return float(nll.item())


def _facts(agent: Any, text: str) -> list[dict[str, Any]]:
    from models.unified_agent import _split_sentences_keep_punct

    out: list[dict[str, Any]] = []
    prev = ""
    for s in _split_sentences_keep_punct(text) or [text]:
        try:
            fs = agent.reading_extractor.extract(s, prev)
        except Exception:
            fs = []
        last_subj = ""
        for f in fs:
            subj = str(f.get("subject", "")).strip()
            if subj == "@prev":
                subj = last_subj
            else:
                last_subj = subj or last_subj
            out.append({**f, "subject": subj})
        prev = s
    return out


def _judge(agent: Any, question: str, reply: str, tb_pol: int) -> tuple[bool, float, str]:
    """Own ear + matcher: does `reply` assert the asked situation with the decided polarity (and ask nothing)?

    The reply is read back by the reading extractor (ear). The asked situation is not re-read into atoms: the matcher
    reads the question utterance itself in two views (whole utterance, its last sentence), as in the condition path.
    """
    from models.unified_agent import _split_sentences_keep_punct

    if not reply.strip():
        return False, 0.0, "empty"
    r_facts = _facts(agent, reply)
    if any(str(f.get("act")) == "Q" for f in r_facts):
        return False, 0.0, "asks_instead"
    cands = [
        f for f in r_facts
        if str(f.get("act")) in ("A", "R") and str(f.get("relation")) != "is_a" and str(f.get("object", "")).strip()
    ]
    if not cands:
        return False, 0.0, "no_assertion"
    sents = _split_sentences_keep_punct(question) or [question]
    views = [question.strip()] + ([sents[-1].strip()] if len(sents) > 1 else [])
    m = agent.core.knowledge.atomic_matcher
    pairs = [(str(f.get("subject", "")), str(f.get("object", ""))) for f in cands]
    best = 0.0
    why = "off_topic"
    for clause in views:
        for f, row in zip(cands, m.relate_many_probs(pairs, clause)):
            on_topic = float(row[MATCH_SAME])  # 問われた状況そのもの（含意だけの言い換えは採らない）
            pol = 1 if int(f.get("polarity", 1)) >= 0 else -1
            if on_topic >= 0.5 and pol != tb_pol and why == "off_topic":
                why = "wrong_polarity"
            if on_topic >= 0.5 and pol == tb_pol and on_topic > best:
                best = on_topic
    return (best > 0.0), best, ("ok" if best > 0.0 else why)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reading-extractor", default="runs/reading_extractor_v4w/ckpt_step_2400.pt")
    ap.add_argument("--speech-realizer", default="runs/speech_realizer_v3g/speech_realizer.pt")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out", default="data_jpn_v2/speech_realizer_selfmon.jsonl")
    ap.add_argument("--audit", default="runs/sr_selfmonitor/audit.json")
    ap.add_argument("--limit-domains", type=int, default=0)
    args = ap.parse_args()

    runner = ProtoMindRunner(
        ROOT / "runs/stage8_pm_v7_2_s2c", ROOT / "runs/cross_matcher_v4_iter5/atomic_matcher.pt", "hybrid",
        ROOT / args.reading_extractor, ROOT / "runs/morph/morph_paradigms.json", 0.70,
        ROOT / args.speech_realizer, None,
    )
    agent = runner.agent
    agent.metacog.set_eval_frozen(True)
    sr = agent.speech_realizer
    gen = torch.Generator().manual_seed(args.seed)
    random.seed(args.seed)

    rows: list[dict[str, Any]] = []
    audit: dict[str, Any] = {"turns": 0, "answer_turns": 0, "greedy_ok": 0, "fixed_by_sample": 0, "none_ok": 0,
                             "greedy_fail_reasons": {}, "by_lang": {}}
    cur: dict[str, Any] = {}
    orig_generate = sr.generate

    def generate(user_text: str, tb: Any, registry: Any = None) -> str:
        greedy = orig_generate(user_text, tb, registry=registry)
        cur["call"] = (user_text, tb, registry, greedy)
        return greedy

    sr.generate = generate  # type: ignore[assignment]

    for split in ENV_SPLITS:
        doc = _load_env(split)
        doms = doc["domains"][: args.limit_domains] if args.limit_domains else doc["domains"]
        for d in doms:
            lang = d["lang"]
            for case in d["cases"]:
                runner.set_case(case)
                runner.reset_and_load(d, list(d["prose"]) + list(case.get("extra_prose", [])))
                for turn in case["turns"]:
                    cur.clear()
                    agent.respond(turn["prompt"], n_candidates=GEN["n_candidates"], temperature=GEN["temperature"],
                                  max_new_tokens=GEN["max_new_tokens"])
                    audit["turns"] += 1
                    if "call" not in cur:
                        continue
                    user_text, tb, registry, greedy = cur["call"]
                    fields = thoughtbox_to_speech_fields(user_text, tb, registry=registry, version=sr.version)
                    if fields["state"] not in ("KNOWN", "DERIVED") or int(fields["polarity"]) not in (1, -1):
                        continue
                    audit["answer_turns"] += 1
                    bl = audit["by_lang"].setdefault(lang, {"answer_turns": 0, "greedy_ok": 0, "fixed": 0})
                    bl["answer_turns"] += 1
                    tb_pol = int(fields["polarity"])
                    ok_g, sc_g, why_g = _judge(agent, user_text, greedy, tb_pol)
                    chosen, kind = None, ""
                    if ok_g:
                        chosen, kind = greedy, "greedy_ok"
                        audit["greedy_ok"] += 1
                        bl["greedy_ok"] += 1
                    else:
                        audit["greedy_fail_reasons"][why_g] = audit["greedy_fail_reasons"].get(why_g, 0) + 1
                        ids = sr.inp.prompt(user_text, tb, registry=registry)
                        best = (float("inf"), "")
                        nll_g = _lm_nll(sr, user_text, greedy) if greedy.strip() else float("inf")
                        seen = {greedy}
                        for _ in range(args.k):
                            cand = _sample(sr, ids, args.temperature, gen)
                            if cand in seen:
                                continue
                            seen.add(cand)
                            ok_c, _sc_c, _ = _judge(agent, user_text, cand, tb_pol)
                            if not ok_c:
                                continue
                            nll_c = _lm_nll(sr, user_text, cand)
                            if nll_c <= nll_g and nll_c < best[0]:
                                best = (nll_c, cand)
                        if best[1]:
                            chosen, kind = best[1], "fixed_by_sample"
                            audit["fixed_by_sample"] += 1
                            bl["fixed"] += 1
                        else:
                            audit["none_ok"] += 1
                    if chosen:
                        rows.append({**fields, "lang": lang, "reply": chosen, "slot_tag": f"selfmon_{kind}",
                                     "entity_style": "env", "pair_id": "", "group_id": f"{d['id']}::{case['id']}",
                                     "source": "selfmon", "greedy_reply": greedy, "greedy_judge": why_g})
                    print(d["id"], case["id"], kind or "none", "|", greedy[:60], "=>", (chosen or "")[:60], flush=True)

    out = ROOT / args.out
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    audit["rows"] = len(rows)
    ap_ = ROOT / args.audit
    ap_.parent.mkdir(parents=True, exist_ok=True)
    ap_.write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
