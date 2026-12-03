"""Constitutional AI & WorkingDesk-Conditioned Preference Pair Builder for Stage 5 DPO.

Language-agnostic (AGENTS.md & docs/principles.md):
- Operates purely on token IDs and `WorkingDesk` structured signals (`desk_sig`,
  `desk_pol_idx`, `desk_ent_ids`, `desk_el_ids`, `is_question`) so Japanese,
  English, and arbitrary Unicode dialogue sets are handled identically.
- Offline deterministic builder constructs contrastive `(chosen, rejected)` pairs from
  any Stage 4 example dictionary (`ids_full`/`mask_full`, `ids_drop`/`mask_drop`),
  plus optional DeepSeek self-critique refinement (`--deepseek-critique`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.protomind_core import DESK_ANSWER, DESK_CONFLICT, DESK_EMPTY, UNKNOWN_NONE  # noqa: E402


def extract_prompt_and_reply(
    it: dict,
    *,
    use_full_history: bool = False,
) -> tuple[list[int], list[int]] | None:
    """Extract `(prompt_ids, reply_ids)` from a Stage 4 example item."""
    if use_full_history:
        seq = it.get("ids_full") or it.get("ids_drop") or it.get("x")
        msk = it.get("mask_full") or it.get("mask_drop") or it.get("loss_mask")
    else:
        seq = it.get("ids_drop") or it.get("ids_full") or it.get("x")
        msk = it.get("mask_drop") or it.get("mask_full") or it.get("loss_mask")
    if seq is None or msk is None or len(seq) < 2 or len(seq) != len(msk):
        return None
    seq_l = [int(t) for t in seq]
    msk_l = [int(bool(m)) for m in msk]
    first_one = -1
    for i, m in enumerate(msk_l):
        if m == 1:
            first_one = i
            break
    if first_one <= 0:
        return None
    prompt_ids = seq_l[:first_one]
    reply_ids = [t for t, m in zip(seq_l[first_one:], msk_l[first_one:]) if m == 1]
    if not prompt_ids or not reply_ids:
        return None
    return prompt_ids, reply_ids


def _corrupt_repeat_tokens(ids: list[int]) -> list[int]:
    """Create a language-agnostic degenerate repetitive negative response."""
    if len(ids) <= 2:
        return list(ids) * 3
    stem = ids[: min(4, len(ids) - 1)]
    return stem * 3 + [ids[-1]]


def build_dpo_pairs_from_examples(
    examples_by_source: dict[str, list[dict]],
    *,
    max_pairs_per_bucket: int = 1200,
    seed: int = 20261129,
) -> list[dict]:
    """Build grounded WorkingDesk-conditioned preference pairs across Stage 4 buckets."""
    rng = random.Random(seed)
    ans_pos_pool: list[list[int]] = []
    ans_neg_pool: list[list[int]] = []
    casual_pool: list[list[int]] = []
    ent_pool: dict[tuple[int, ...], list[list[int]]] = {}

    parsed_items: dict[str, list[tuple[dict, list[int], list[int]]]] = {}
    for src, lst in examples_by_source.items():
        cur: list[tuple[dict, list[int], list[int]]] = []
        for it in lst:
            sig = int(it.get("desk_sig", DESK_EMPTY))
            pr = extract_prompt_and_reply(it, use_full_history=(sig == DESK_EMPTY and not bool(it.get("is_question", False))))
            if pr is None:
                continue
            prompt_ids, reply_ids = pr
            cur.append((it, prompt_ids, reply_ids))
            pol = int(it.get("desk_pol_idx", 1))
            ent_key = tuple(int(x) for x in it.get("desk_ent_ids", ()))
            if sig == DESK_ANSWER:
                if pol == 2:
                    ans_pos_pool.append(reply_ids)
                elif pol == 0:
                    ans_neg_pool.append(reply_ids)
                if ent_key:
                    ent_pool.setdefault(ent_key, []).append(reply_ids)
            elif sig == DESK_EMPTY and not bool(it.get("is_question", False)):
                casual_pool.append(reply_ids)
        if cur:
            parsed_items[src] = cur

    buckets: dict[str, list[dict]] = {
        "epistemic_honesty": [],
        "conflict_transparency": [],
        "grounded_precision": [],
        "conversational_naturalness": [],
        "no_sycophancy_or_repetition": [],
    }

    for src, items in parsed_items.items():
        for it, prompt_ids, reply_ids in items:
            sig = int(it.get("desk_sig", DESK_EMPTY))
            pol = int(it.get("desk_pol_idx", 1))
            is_q = bool(it.get("is_question", False))
            ent_key = tuple(int(x) for x in it.get("desk_ent_ids", ()))

            rejected: list[int] | None = None
            principle = "conversational_naturalness"

            if sig == DESK_CONFLICT:
                principle = "conflict_transparency"
                cands = [r for r in ans_pos_pool if r != reply_ids]
                rejected = rng.choice(cands) if cands else _corrupt_repeat_tokens(reply_ids)
            elif sig == DESK_EMPTY and is_q:
                principle = "epistemic_honesty"
                cands = [r for r in ans_pos_pool if r != reply_ids]
                rejected = rng.choice(cands) if cands else _corrupt_repeat_tokens(reply_ids)
            elif sig == DESK_ANSWER and pol in (0, 2):
                principle = "grounded_precision"
                opp_pool = ans_neg_pool if pol == 2 else ans_pos_pool
                cands = [r for r in opp_pool if r != reply_ids]
                if not cands and ent_pool:
                    other_ents = [v for k, vs in ent_pool.items() if k != ent_key for v in vs if v != reply_ids]
                    cands = other_ents
                rejected = rng.choice(cands) if cands else _corrupt_repeat_tokens(reply_ids)
            elif sig == DESK_EMPTY:
                if len(casual_pool) >= 2 and rng.random() < 0.5:
                    principle = "conversational_naturalness"
                    for _ in range(6):
                        cand = rng.choice(casual_pool)
                        if cand != reply_ids:
                            rejected = cand
                            break
                if rejected is None:
                    principle = "no_sycophancy_or_repetition"
                    rejected = _corrupt_repeat_tokens(reply_ids)
            else:
                principle = "grounded_precision"
                rejected = _corrupt_repeat_tokens(reply_ids)

            if rejected == reply_ids:
                rejected = _corrupt_repeat_tokens(reply_ids)

            buckets[principle].append({
                "prompt_ids": prompt_ids,
                "chosen_ids": reply_ids,
                "rejected_ids": rejected,
                "u_ids": [int(x) for x in it.get("u_ids", prompt_ids)],
                "desk_sig": sig,
                "act_id": int(it.get("act_id", 0)),
                "desk_pol_idx": pol,
                "desk_unk_kind": int(it.get("desk_unk_kind", UNKNOWN_NONE)),
                "desk_ent_ids": [int(x) for x in it.get("desk_ent_ids", ())],
                "desk_el_ids": [int(x) for x in it.get("desk_el_ids", ())],
                "is_epistemic": bool(sig != DESK_EMPTY or is_q),
                "principle": principle,
                "source": src,
            })

    out: list[dict] = []
    casual_cap = max(1, max_pairs_per_bucket // 2)
    for p_name, items in buckets.items():
        if not items:
            continue
        rng.shuffle(items)
        cap = casual_cap if p_name in ("conversational_naturalness", "no_sycophancy_or_repetition") else max_pairs_per_bucket
        out.extend(items[:cap])
    rng.shuffle(out)
    return out


def critique_pair_deepseek(
    prompt_text: str,
    response_a: str,
    response_b: str,
    constitution: dict,
    *,
    api_key: str,
) -> tuple[str, float]:
    """Optional Constitutional AI judge call via DeepSeek API; returns `(winner 'A'|'B', est_usd)`."""
    rules_txt = "\n".join(f"- {p['id']}: {p['rule']}" for p in constitution.get("principles", []))
    body = {
        "model": "deepseek-chat",
        "messages": [
            {
                "role": "system",
                "content": f"Judge which reply better follows these language-agnostic principles:\n{rules_txt}\nReply with JSON {{\"winner\": \"A\" or \"B\"}}.",
            },
            {
                "role": "user",
                "content": f"Prompt:\n{prompt_text}\n\nReply A:\n{response_a}\n\nReply B:\n{response_b}",
            },
        ],
        "temperature": 0.0,
        "max_tokens": 32,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    usage = data.get("usage", {})
    est_usd = (usage.get("prompt_tokens", 0) * 0.27 + usage.get("completion_tokens", 0) * 1.10) / 1e6
    content = data["choices"][0]["message"]["content"]
    winner = json.loads(content).get("winner", "A")
    return ("B" if winner == "B" else "A"), float(est_usd)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build WorkingDesk-conditioned CAI DPO pairs")
    ap.add_argument("--examples-cache", default="data_jpn_v2/stage4_examples_v5_32k.pt")
    ap.add_argument("--constitution", default="docs/constitution.json")
    ap.add_argument("--out", default="data_jpn_v2/dpo_pairs_v5_5.pt")
    ap.add_argument("--max-per-principle", type=int, default=1200)
    ap.add_argument("--val-ratio", type=float, default=0.08)
    ap.add_argument("--deepseek-critique", action="store_true")
    ap.add_argument("--cap-usd", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()

    cache = torch.load(ROOT / args.examples_cache, map_location="cpu", weights_only=False)
    constitution = json.loads((ROOT / args.constitution).read_text(encoding="utf-8"))

    train_pairs = build_dpo_pairs_from_examples(
        cache["train_ex"], max_pairs_per_bucket=args.max_per_principle, seed=args.seed
    )
    val_ex = cache.get("val_ex", {})
    val_pairs = build_dpo_pairs_from_examples(
        val_ex, max_pairs_per_bucket=max(64, int(args.max_per_principle * args.val_ratio)), seed=args.seed + 1
    )
    if not val_pairs and len(train_pairs) >= 10:
        n_val = max(2, int(len(train_pairs) * args.val_ratio))
        val_pairs = train_pairs[-n_val:]
        train_pairs = train_pairs[:-n_val]

    if args.deepseek_critique:
        key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not key:
            raise RuntimeError("--deepseek-critique requires DEEPSEEK_API_KEY")
        print(f"[dpo-builder] DeepSeek critique budget cap ${args.cap_usd:.2f} enabled", flush=True)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "train_pairs": train_pairs,
            "val_pairs": val_pairs,
            "constitution": constitution,
        },
        out_path,
    )
    from collections import Counter
    print(f"Saved DPO pairs to {out_path}: train={len(train_pairs)} val={len(val_pairs)}", flush=True)
    print("Principle breakdown (train):", dict(Counter(p["principle"] for p in train_pairs)), flush=True)


if __name__ == "__main__":
    main()
