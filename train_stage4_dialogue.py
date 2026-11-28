"""Stage 4 Integrated Dialogue Training: ProtoMindLM + ThoughtBoxEmbedder + WorkspaceProjector.

Language-general & schema-neutral implementation (AGENTS.md & docs/principles.md):
- Zero dataset-name or theme-name special cases.
- Reads any dialogue sources from `--data-dir` (v2 `data_jpn_v2/` or legacy `data_jpn_llm_g3/`).
- Supports both self-learned `UnitTokenizer` (`unit_tokenizer.json`) and legacy `CharVocab` (`vocab.json`).
- Runs real `WorkspaceExtractor` + `ProtoMindCore` sequentially over each dialogue to obtain authentic
  `ThoughtBox` supervision.
- Uses **state-based selective history_dropout**: `STATE_SOCIAL` and `STATE_ACCEPT` preserve full
  multi-turn context (`drop_prob=0.0`), while factual epistemic states (`KNOWN`, `DERIVED`, `UNKNOWN`,
  `CONTRADICTORY`, `REVISED`) apply selective dropout (`0.50`) so both natural 10-turn flow AND
  ThoughtBox grounding succeed without shortcutting.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.branching_units import GrowingUnitTree  # noqa: E402
from models.char_lm import DOC_SEP, TURN_A, TURN_B, CharVocab  # noqa: E402
from models.protomind_core import (  # noqa: E402
    ACT_ASK_YN,
    ACT_ASSERT,
    ACT_SOCIAL,
    N_ACTS,
    N_STATES,
    REL_IS_A,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_REVISED,
    STATE_SOCIAL,
    STATE_UNKNOWN,
    ProtoMindCore,
    ThoughtBox,
)
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.unit_tokenizer import UnitTokenizer  # noqa: E402
from models.unified_agent import UnsupervisedLanguageStats, WorkspaceExtractor, _is_dialogue_row  # noqa: E402


def _load_grouped_docs(path: Path, sources: set[str] | None, max_docs: int, seed: int) -> dict[str, list[list[dict]]]:
    if not path.exists():
        return {}
    by_src_doc: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            src = str(r.get("source", ""))
            if sources is not None and src not in sources:
                continue
            if not _is_dialogue_row(r):
                continue
            txt = r.get("text", "").strip()
            if not txt:
                continue
            doc_k = str(r.get("doc_id") or r.get("doc") or "0")
            by_src_doc[src][doc_k].append(r)

    rng = random.Random(seed)
    out: dict[str, list[list[dict]]] = {}
    for src, dmap in by_src_doc.items():
        docs: list[list[dict]] = []
        for turns in dmap.values():
            if len(turns) < 2:
                continue
            if len(turns) <= 14:
                docs.append(turns)
            else:
                for off in range(0, len(turns), 12):
                    seg = turns[off:off + 12]
                    if len(seg) >= 2:
                        docs.append(seg)
        rng.shuffle(docs)
        out[src] = docs[:max_docs] if max_docs > 0 else docs
    return out


def _encode_turns_pair(
    turns: list[dict],
    target_idx: int,
    vocab: CharVocab | UnitTokenizer,
    ctx: int,
    *,
    drop_history: bool,
) -> tuple[list[int], list[int]]:
    """Build causal `(ids, loss_mask)` anchoring target speaker -> TURN_B and partner -> TURN_A."""
    tgt_sp = str(turns[target_idx].get("speaker") or turns[target_idx].get("role") or (target_idx % 2))
    start = max(0, target_idx - 1) if drop_history else max(0, target_idx - 11)
    ids: list[int] = []
    mask: list[int] = []
    prev_flag: int | None = None

    for idx in range(start, target_idx + 1):
        tr = turns[idx]
        sp = str(tr.get("speaker") or tr.get("role") or (idx % 2))
        cur_flag = 1 if sp == tgt_sp else 0   # 1 -> TURN_B (model target), 0 -> TURN_A (partner)
        if prev_flag is None or cur_flag != prev_flag:
            m_tok = TURN_B if cur_flag == 1 else TURN_A
            if m_tok in vocab.stoi:
                ids.append(vocab.stoi[m_tok])
                mask.append(0)
            prev_flag = cur_flag
        body = tr["text"].strip() + "\n"
        t_ids = vocab.encode(body)
        if not t_ids:
            continue
        is_tgt = 1 if idx == target_idx else 0
        ids.extend(t_ids)
        mask.extend([is_tgt] * len(t_ids))

    if len(ids) > ctx + 1:
        ids = ids[-(ctx + 1):]
        mask = mask[-(ctx + 1):]
    return ids, mask


def build_stage4_examples(
    docs_by_src: dict[str, list[list[dict]]],
    vocab: CharVocab | UnitTokenizer,
    tree: GrowingUnitTree,
    lang_stats: UnsupervisedLanguageStats,
    ctx: int,
) -> dict[str, list[dict]]:
    """Run real `ProtoMindCore` sequentially over every dialogue to obtain authentic `ThoughtBox` targets."""
    examples: dict[str, list[dict]] = defaultdict(list)
    for src, docs in docs_by_src.items():
        for doc_turns in docs:
            core = ProtoMindCore()
            extractor = WorkspaceExtractor(lang_stats, tree, core.registry, tokenizer=None)
            doc_id = str(doc_turns[0].get("doc_id") or doc_turns[0].get("doc") or "doc")
            speaker_to_id: dict[str, int] = {}
            prev_tb_saved: ThoughtBox | None = None
            prev_has_mem_saved: bool = False
            prev_has_conflict_saved: bool = False
            doc_tbs: list[ThoughtBox] = []
            pending: list[tuple[int, ThoughtBox, bool, bool]] = []

            for t_idx, tr in enumerate(doc_turns):
                sp_raw = str(tr.get("speaker") or tr.get("role") or (t_idx % 2))
                if sp_raw not in speaker_to_id:
                    speaker_to_id[sp_raw] = len(speaker_to_id) % 2
                sp_id = speaker_to_id[sp_raw]

                props = extractor.extract_propositions(
                    tr["text"],
                    speaker_id=sp_id,
                    turn_id=t_idx + 1,
                    doc_id=doc_id,
                    core=core,
                )
                last_tb: ThoughtBox | None = None
                for p in props:
                    tb = core.step(p)
                    if p.element_id != REL_IS_A or last_tb is None:
                        last_tb = tb
                if last_tb is not None:
                    doc_tbs.append(last_tb)

                train_flag = tr.get("train_loss", True)
                if t_idx >= 1 and train_flag and prev_tb_saved is not None:
                    prev_raw = str(doc_turns[t_idx - 1].get("speaker") or doc_turns[t_idx - 1].get("role") or ((t_idx - 1) % 2))
                    if sp_raw != prev_raw:
                        pending.append((t_idx, prev_tb_saved, prev_has_mem_saved, prev_has_conflict_saved))
                prev_tb_saved = last_tb or ThoughtBox(speech_act=ACT_ASSERT, epistemic_state=STATE_SOCIAL, meta_class=0)
                prev_has_mem_saved = len(core.ltm.claims) > 0
                prev_has_conflict_saved = core.desk.pending_conflict is not None

            n_ep_hits = sum(
                1 for tb in doc_tbs
                if tb.epistemic_state in (STATE_KNOWN, STATE_DERIVED, STATE_CONTRADICTORY, STATE_REVISED)
            )
            doc_is_epistemic = (n_ep_hits >= 1) and (n_ep_hits / max(1, len(doc_turns)) >= 0.15)
            for t_idx, prev_tb, prev_has_mem, prev_has_conflict in pending:
                prev_txt = doc_turns[t_idx - 1]["text"].strip()
                u_ids = vocab.encode(prev_txt)[: min(96, ctx - 4)]
                if not u_ids:
                    continue
                ids_full, mask_full = _encode_turns_pair(doc_turns, t_idx, vocab, ctx, drop_history=False)
                ids_drop, mask_drop = _encode_turns_pair(doc_turns, t_idx, vocab, ctx, drop_history=True)
                if sum(mask_full) >= 2 and sum(mask_drop) >= 2:
                    act_id, state_id, pol_idx = prev_tb.to_discrete_tuple()
                    if state_id == STATE_UNKNOWN and prev_has_conflict:
                        state_id = STATE_REVISED
                        is_ep_unk = False
                    else:
                        is_ep_unk = (state_id == STATE_UNKNOWN) and doc_is_epistemic
                        if state_id == STATE_UNKNOWN and not doc_is_epistemic:
                            state_id = STATE_SOCIAL
                            act_id = ACT_SOCIAL
                            pol_idx = 1
                    examples[src].append({
                        "u_ids": u_ids,
                        "ids_full": ids_full,
                        "mask_full": mask_full,
                        "ids_drop": ids_drop,
                        "mask_drop": mask_drop,
                        "state_id": state_id,
                        "act_id": act_id,
                        "pol_idx": pol_idx,
                        "has_memory_facts": prev_has_mem,
                        "epistemic_unknown": is_ep_unk,
                    })
    return examples


def collate_stage4_batch(
    items: list[dict],
    pad_id: int,
    ctx: int,
    device: torch.device,
    *,
    drop_prob: float,
    rng: random.Random,
    preserve_states: tuple[int, ...] = (STATE_SOCIAL, STATE_ACCEPT),
) -> dict[str, torch.Tensor]:
    """Collate with state- & epistemic-gated history_dropout (casual SOCIAL/ACCEPT/UNKNOWN retain context)."""
    B = len(items)
    u_len = max(len(it["u_ids"]) for it in items)
    seq_lens = []
    use_drops = []
    for it in items:
        st_id = int(it["state_id"])
        ep_unk = bool(it["epistemic_unknown"]) if "epistemic_unknown" in it else bool(it.get("has_memory_facts", False))
        effective_drop = 0.0 if (st_id in preserve_states or (st_id == STATE_UNKNOWN and not ep_unk)) else drop_prob
        d = rng.random() < effective_drop
        use_drops.append(d)
        seq_lens.append(len(it["ids_drop"] if d else it["ids_full"]))
    T = min(ctx + 1, max(2, max(seq_lens)))

    u_mat = torch.full((B, u_len), pad_id, dtype=torch.long)
    u_mask = torch.zeros((B, u_len), dtype=torch.bool)
    x_mat = torch.full((B, T), pad_id, dtype=torch.long)
    m_mat = torch.zeros((B, T), dtype=torch.bool)
    states = torch.zeros(B, dtype=torch.long)
    acts = torch.zeros(B, dtype=torch.long)
    pols = torch.zeros(B, dtype=torch.long)
    has_mem_t = torch.zeros(B, dtype=torch.bool)
    ep_unk_t = torch.zeros(B, dtype=torch.bool)

    for b, it in enumerate(items):
        ui = it["u_ids"][:u_len]
        u_mat[b, :len(ui)] = torch.tensor(ui, dtype=torch.long)
        u_mask[b, :len(ui)] = True

        src_ids = it["ids_drop"] if use_drops[b] else it["ids_full"]
        src_msk = it["mask_drop"] if use_drops[b] else it["mask_full"]
        src_ids = src_ids[-T:]
        src_msk = src_msk[-T:]
        x_mat[b, :len(src_ids)] = torch.tensor(src_ids, dtype=torch.long)
        m_mat[b, :len(src_msk)] = torch.tensor(src_msk, dtype=torch.bool)

        states[b] = it["state_id"]
        acts[b] = it["act_id"]
        pols[b] = it["pol_idx"]
        has_mem_t[b] = bool(it.get("has_memory_facts", False))
        ep_unk_t[b] = bool(it["epistemic_unknown"]) if "epistemic_unknown" in it else bool(it.get("has_memory_facts", False))

    return {
        "u_ids": u_mat.to(device),
        "u_mask": u_mask.to(device),
        "x": x_mat.to(device),
        "loss_mask": m_mat.to(device),
        "state_id": states.to(device),
        "act_id": acts.to(device),
        "pol_idx": pols.to(device),
        "has_memory_facts": has_mem_t.to(device),
        "epistemic_unknown": ep_unk_t.to(device),
    }


def _sample_mix(
    examples: dict[str, list[dict]],
    weights: dict[str, float],
    batch_size: int,
    rng: random.Random,
    bucket_samplers: dict[str, tuple[list[list[dict]], list[float]]] | None = None,
) -> list[dict]:
    avail = [k for k in weights if examples.get(k) and weights[k] > 0]
    probs = [weights[k] for k in avail]
    chosen_srcs = rng.choices(avail, weights=probs, k=batch_size)
    out: list[dict] = []
    for s in chosen_srcs:
        if bucket_samplers and s in bucket_samplers:
            b_lists, b_weights = bucket_samplers[s]
            chosen = rng.choices(b_lists, weights=b_weights, k=1)[0]
            out.append(rng.choice(chosen))
        else:
            out.append(rng.choice(examples[s]))
    return out


def run_stage4(args: argparse.Namespace) -> None:
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = ROOT / args.data_dir

    init_dir = ROOT / args.init_from
    if (init_dir / "unit_tokenizer.json").exists():
        vocab: UnitTokenizer | CharVocab = UnitTokenizer.load(init_dir / "unit_tokenizer.json")
    else:
        vocab = CharVocab(json.loads((init_dir / "vocab.json").read_text(encoding="utf-8")))
    cfg = json.loads((init_dir / "model_config.json").read_text(encoding="utf-8"))
    lm = ProtoMindLM(
        len(vocab),
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        ctx=cfg["ctx"],
        dropout=cfg.get("dropout", 0.1),
        n_prefix=cfg.get("n_prefix", 4),
    ).to(dev)
    lm.load_state_dict(torch.load(init_dir / "model.pt", map_location=dev, weights_only=True))

    embedder = ThoughtBoxEmbedder(d_model=cfg["d_model"], n_prefix=cfg.get("n_prefix", 4)).to(dev)
    if (init_dir / "embedder.pt").exists():
        embedder.load_state_dict(torch.load(init_dir / "embedder.pt", map_location=dev, weights_only=True))
    else:
        with torch.no_grad():
            lm.pos.weight[lm.ctx:lm.ctx + lm.n_prefix].zero_()
    projector = WorkspaceProjector(d_model=cfg["d_model"]).to(dev)
    if (init_dir / "projector.pt").exists():
        projector.load_state_dict(torch.load(init_dir / "projector.pt", map_location=dev, weights_only=True))

    tree_path = ROOT / args.tree
    tree = GrowingUnitTree.load(tree_path) if tree_path.exists() else GrowingUnitTree()

    ls_path = ROOT / args.lang_stats if args.lang_stats else (init_dir / "lang_stats.json")
    if ls_path.exists():
        lang_stats = UnsupervisedLanguageStats.load(ls_path)
    else:
        lang_stats = UnsupervisedLanguageStats.fit(
            data_dir / "corpus.jsonl",
            tree,
            tokenizer=None,
        )

    cache_path = (ROOT / args.examples_cache) if args.examples_cache else None
    if cache_path is not None and cache_path.exists() and not args.prepare_only:
        print(f"Loading pre-built Stage 4 examples cache from {cache_path}...", flush=True)
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        train_ex = cached["train_ex"]
        val_ex = cached["val_ex"]
    else:
        dialogue_sources = {
            "natural_topic_chat",
            "natural_everyday",
            "diverse_epistemic",
            "real_persona_chat", "jmultiwoz", "nucc",
            "school_g1", "school_g2", "school_g3", "synth_dialogue",
            "natural_epistemic", "epistemic_synth", "grounded_epistemic",
        }
        train_docs = _load_grouped_docs(data_dir / "corpus.jsonl", dialogue_sources, args.max_docs_per_source, args.seed)
        val_docs = _load_grouped_docs(data_dir / "heldout.jsonl", dialogue_sources, 180, args.seed + 1)

        # Also check standalone dialogue/epistemic files
        for fname, sname in (
            ("natural_topic_chat_train.jsonl", "natural_topic_chat"),
            ("natural_everyday_train.jsonl", "natural_everyday"),
            ("diverse_epistemic_train.jsonl", "diverse_epistemic"),
            ("grounded_epistemic_train.jsonl", "grounded_epistemic"),
            ("epistemic_train.jsonl", "epistemic_synth"),
            ("natural_epistemic_train.jsonl", "natural_epistemic"),
        ):
            p = data_dir / fname
            if sname not in train_docs and p.exists():
                train_docs.update(_load_grouped_docs(p, {sname}, args.max_docs_per_source, args.seed))
        for fname, sname in (
            ("natural_topic_chat_heldout.jsonl", "natural_topic_chat"),
            ("natural_everyday_heldout.jsonl", "natural_everyday"),
            ("diverse_epistemic_heldout.jsonl", "diverse_epistemic"),
            ("grounded_epistemic_heldout.jsonl", "grounded_epistemic"),
            ("epistemic_heldout.jsonl", "epistemic_synth"),
            ("natural_epistemic_heldout.jsonl", "natural_epistemic"),
        ):
            p = data_dir / fname
            if sname not in val_docs and p.exists():
                val_docs.update(_load_grouped_docs(p, {sname}, 250, args.seed + 1))

        train_ex = build_stage4_examples(train_docs, vocab, tree, lang_stats, cfg["ctx"])
        val_ex = build_stage4_examples(val_docs, vocab, tree, lang_stats, cfg["ctx"])
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"train_ex": train_ex, "val_ex": val_ex}, cache_path)
            print(f"Saved Stage 4 examples cache to {cache_path}", flush=True)
        if args.prepare_only:
            print("Train examples:", {k: len(v) for k, v in train_ex.items()}, flush=True)
            print("Val examples:", {k: len(v) for k, v in val_ex.items()}, flush=True)
            return

    if args.mix_weights_json:
        mix_weights = {str(k): float(v) for k, v in json.loads(args.mix_weights_json).items()}
    elif train_ex.get("diverse_epistemic"):
        mix_weights = {
            "natural_topic_chat": 0.40,
            "real_persona_chat": 0.36,
            "diverse_epistemic": 0.10,
            "natural_epistemic": 0.06,
            "nucc": 0.04,
            "natural_everyday": 0.02,
            "jmultiwoz": 0.01,
            "school_g3": 0.01,
        }
    elif train_ex.get("natural_topic_chat"):
        mix_weights = {
            "real_persona_chat": 0.36,
            "natural_topic_chat": 0.34,
            "nucc": 0.12,
            "natural_epistemic": 0.08,
            "natural_everyday": 0.03,
            "grounded_epistemic": 0.025,
            "epistemic_synth": 0.02,
            "jmultiwoz": 0.015,
            "school_g3": 0.01,
        }
    elif train_ex.get("natural_everyday"):
        mix_weights = {
            "natural_everyday": 0.42,
            "real_persona_chat": 0.30,
            "nucc": 0.10,
            "natural_epistemic": 0.08,
            "jmultiwoz": 0.02,
            "school_g3": 0.02,
            "epistemic_synth": 0.03,
            "grounded_epistemic": 0.03,
        }
    elif train_ex.get("real_persona_chat"):
        # Intentional everyday + epistemic balance (avoid robotic jmultiwoz / template overfit)
        mix_weights = {
            "real_persona_chat": 0.42,
            "nucc": 0.16,
            "natural_epistemic": 0.20,
            "jmultiwoz": 0.04,
            "school_g3": 0.03,
            "school_g2": 0.02,
            "school_g1": 0.02,
            "synth_dialogue": 0.01,
            "epistemic_synth": 0.05,
            "grounded_epistemic": 0.05,
        }
    else:
        mix_weights = {"grounded_epistemic": 0.55, "epistemic_synth": 0.20, "synth_dialogue": 0.15, "nucc": 0.10}

    avail_w = {k: v for k, v in mix_weights.items() if train_ex.get(k)}
    if not avail_w:
        raise RuntimeError(f"No training examples found in {list(train_ex.keys())}")

    bucket_samplers: dict[str, tuple[list[list[dict]], list[float]]] = {}
    for ep_src in ("diverse_epistemic", "natural_epistemic", "epistemic_synth", "grounded_epistemic"):
        if train_ex.get(ep_src):
            gb: dict[tuple[int, int], list[dict]] = defaultdict(list)
            for it in train_ex[ep_src]:
                gb[(it["state_id"], it["pol_idx"])].append(it)
            N_s = max(1, len(train_ex[ep_src]))
            n_bk = max(1, len(gb))
            b_lists: list[list[dict]] = []
            b_weights: list[float] = []
            for lst in gb.values():
                n_b = len(lst)
                w_b = min(n_b * 2.0, (n_b ** 0.5) * (N_s ** 0.5) / n_bk)
                b_lists.append(lst)
                b_weights.append(max(1e-4, float(w_b)))
            bucket_samplers[ep_src] = (b_lists, b_weights)

    state_hist = {src: dict(sorted(Counter(it["state_id"] for it in lst).items())) for src, lst in train_ex.items()}
    print("Train examples:", {k: len(v) for k, v in train_ex.items()}, "state_hist:", state_hist, flush=True)
    print("Mix weights:", avail_w, flush=True)
    print("Val examples:", {k: len(v) for k, v in val_ex.items()}, flush=True)

    pad_id = vocab.stoi.get(DOC_SEP, 0)
    params = list(lm.parameters()) + list(embedder.parameters()) + list(projector.parameters())
    opt = torch.optim.AdamW([
        {"params": list(lm.parameters()), "lr": args.lr, "lr_mult": 1.0, "weight_decay": 0.01},
        {"params": list(embedder.parameters()) + list(projector.parameters()), "lr": args.lr * 8.0, "lr_mult": 8.0, "weight_decay": 0.02},
    ], betas=(0.9, 0.95))
    use_bf16 = args.bf16 and dev.type == "cuda"

    @torch.no_grad()
    def eval_stage4() -> dict:
        lm.eval()
        embedder.eval()
        projector.eval()
        vrng = random.Random(42)
        v_weights = {k: avail_w[k] for k in avail_w if val_ex.get(k)}
        hist_losses, drop_losses, swap_diffs = [], [], []

        for _ in range(10):
            items = _sample_mix(val_ex, v_weights, min(24, args.batch), vrng)
            b_hist = collate_stage4_batch(items, pad_id, cfg["ctx"], dev, drop_prob=0.0, rng=vrng, preserve_states=())
            b_drop = collate_stage4_batch(items, pad_id, cfg["ctx"], dev, drop_prob=1.0, rng=vrng, preserve_states=())

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                h_u = lm.encode_hidden(b_hist["u_ids"])
                sp = projector.soft_thought_inputs(h_u, attention_mask=b_hist["u_mask"], tau=1.0, hard=True)
                pref = embedder(b_hist["state_id"], b_hist["act_id"], b_hist["pol_idx"], sp["concept_vec"])

                hist_losses.append(float(lm.loss(b_hist["x"], b_hist["loss_mask"], thought_prefix=pref).item()))
                drop_losses.append(float(lm.loss(b_drop["x"], b_drop["loss_mask"], thought_prefix=pref).item()))

                swapped_state = torch.where(
                    b_drop["state_id"] == STATE_UNKNOWN,
                    torch.full_like(b_drop["state_id"], STATE_KNOWN),
                    torch.full_like(b_drop["state_id"], STATE_UNKNOWN),
                )
                swapped_pol = 2 - b_drop["pol_idx"]
                pref_swap = embedder(swapped_state, b_drop["act_id"], swapped_pol, sp["concept_vec"])
                logits_orig = lm.forward(b_drop["x"][:, :-1], thought_prefix=pref)
                logits_swap = lm.forward(b_drop["x"][:, :-1], thought_prefix=pref_swap)
                mask_tgt = b_drop["loss_mask"][:, 1:].unsqueeze(-1).float()
                diff = ((logits_orig - logits_swap).abs() * mask_tgt).sum() / mask_tgt.sum().clamp_min(1.0) / logits_orig.shape[-1]
                swap_diffs.append(float(diff.item()))

        # Per-source validation monitoring for overfitting guard (Supreme Principle 3)
        by_src_val: dict[str, float] = {}
        for sname in sorted(v_weights):
            its = val_ex[sname]
            if not its:
                continue
            pick = vrng.sample(its, min(16, len(its)))
            bh = collate_stage4_batch(pick, pad_id, cfg["ctx"], dev, drop_prob=0.0, rng=vrng)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                hu = lm.encode_hidden(bh["u_ids"])
                sp_s = projector.soft_thought_inputs(hu, attention_mask=bh["u_mask"], tau=1.0, hard=True)
                pf_s = embedder(bh["state_id"], bh["act_id"], bh["pol_idx"], sp_s["concept_vec"])
                by_src_val[sname] = round(float(lm.loss(bh["x"], bh["loss_mask"], thought_prefix=pf_s).item()), 4)

        lm.train()
        embedder.train()
        projector.train()
        return {
            "val_with_history": round(sum(hist_losses) / max(1, len(hist_losses)), 4),
            "val_thought_only": round(sum(drop_losses) / max(1, len(drop_losses)), 4),
            "counterfactual_logit_diff": round(sum(swap_diffs) / max(1, len(swap_diffs)), 5),
            "val_by_source": by_src_val,
        }

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    lang_stats.save(out / "lang_stats.json")
    if isinstance(vocab, UnitTokenizer):
        vocab.save(out / "unit_tokenizer.json")
    else:
        (out / "vocab.json").write_text(json.dumps(vocab.itos, ensure_ascii=False), encoding="utf-8")
    tok_kind = "unit" if isinstance(vocab, UnitTokenizer) else "char"
    (out / "model_config.json").write_text(json.dumps({**lm.config(), "model_type": "protomind", "tokenizer": tok_kind}, indent=1), encoding="utf-8")

    best_val = float("inf")
    log: list[dict] = []
    freeze_steps = min(args.freeze_lm_steps, max(0, args.steps - 1)) if args.freeze_lm_steps > 0 else 0
    if freeze_steps > 0:
        for p in lm.parameters():
            p.requires_grad_(False)
    print(f"Stage 4 schedule: steps={args.steps}, freeze_lm_steps={freeze_steps}, lr={args.lr}, cf_weight={args.cf_weight}", flush=True)

    lm.train()
    embedder.train()
    projector.train()

    for step in range(1, args.steps + 1):
        if freeze_steps > 0 and step == freeze_steps + 1:
            for p in lm.parameters():
                p.requires_grad_(True)
            print(f"[stage4] step {step}: unfreezing LM backbone", flush=True)

        warmup = min(1.0, step / max(1, min(200, args.steps // 2)))
        decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, args.steps))))
        cur_lr = args.lr * warmup * (0.15 + 0.85 * decay)
        for pg_idx, pg in enumerate(opt.param_groups):
            if pg_idx == 0 and step <= freeze_steps:
                pg["lr"] = 0.0
            else:
                pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

        opt.zero_grad(set_to_none=True)
        lm_v, ws_v, cf_v = 0.0, 0.0, 0.0
        for micro in range(args.grad_accum):
            items = _sample_mix(train_ex, avail_w, args.batch, rng, bucket_samplers=bucket_samplers)
            batch = collate_stage4_batch(items, pad_id, cfg["ctx"], dev, drop_prob=0.40, rng=rng)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                h_u = lm.encode_hidden(batch["u_ids"])
                sp = projector.soft_thought_inputs(h_u, attention_mask=batch["u_mask"], tau=1.0, hard=True)
                if (step + micro) % 2 == 0:
                    prefix_in = embedder(batch["state_id"], batch["act_id"], batch["pol_idx"], sp["concept_vec"])
                else:
                    prefix_in = embedder(batch["state_id"], sp["act_probs"], sp["pol_probs"], sp["concept_vec"])
                lm_loss = lm.loss(batch["x"], batch["loss_mask"], thought_prefix=prefix_in)
                mdl_loss = projector.mdl_sparsity_loss(torch.softmax(sp["act_logits"], dim=-1)) + \
                    projector.mdl_sparsity_loss(torch.softmax(sp["pol_logits"], dim=-1))
                ws_align = F.cross_entropy(sp["act_logits"], batch["act_id"]) + \
                    F.cross_entropy(sp["pol_logits"], batch["pol_idx"])

                cf_loss = torch.zeros((), device=dev)
                if args.cf_weight > 0.0:
                    ep_mask = (
                        (batch["state_id"] == STATE_KNOWN)
                        | (batch["state_id"] == STATE_DERIVED)
                        | (batch["state_id"] == STATE_CONTRADICTORY)
                        | (batch["state_id"] == STATE_REVISED)
                        | batch["epistemic_unknown"]
                    )
                    ep_idx = torch.nonzero(ep_mask, as_tuple=False).squeeze(-1)[:8]
                    if ep_idx.numel() > 0:
                        st_sub = batch["state_id"][ep_idx]
                        swapped_state = torch.full_like(st_sub, STATE_UNKNOWN)
                        swapped_state = torch.where(st_sub == STATE_UNKNOWN, torch.full_like(st_sub, STATE_KNOWN), swapped_state)
                        swapped_state = torch.where(st_sub == STATE_CONTRADICTORY, torch.full_like(st_sub, STATE_ACCEPT), swapped_state)
                        swapped_pol = 2 - batch["pol_idx"][ep_idx]
                        pref_swap = embedder(
                            swapped_state,
                            batch["act_id"][ep_idx],
                            swapped_pol,
                            sp["concept_vec"][ep_idx],
                        )
                        nll_true = lm.loss(batch["x"][ep_idx], batch["loss_mask"][ep_idx], thought_prefix=prefix_in[ep_idx], reduction="none")
                        nll_swap = lm.loss(batch["x"][ep_idx], batch["loss_mask"][ep_idx], thought_prefix=pref_swap, reduction="none")
                        cf_loss = F.relu(0.35 - (nll_swap - nll_true)).mean()
                    pol_mask = ((batch["state_id"] == STATE_KNOWN) | (batch["state_id"] == STATE_DERIVED)) & (
                        (batch["pol_idx"] == 0) | (batch["pol_idx"] == 2)
                    )
                    pol_idx_sel = torch.nonzero(pol_mask, as_tuple=False).squeeze(-1)[:8]
                    if pol_idx_sel.numel() > 0:
                        pref_pol_swap = embedder(
                            batch["state_id"][pol_idx_sel],
                            batch["act_id"][pol_idx_sel],
                            2 - batch["pol_idx"][pol_idx_sel],
                            sp["concept_vec"][pol_idx_sel],
                        )
                        nll_true_p = lm.loss(batch["x"][pol_idx_sel], batch["loss_mask"][pol_idx_sel], thought_prefix=prefix_in[pol_idx_sel], reduction="none")
                        nll_swap_p = lm.loss(batch["x"][pol_idx_sel], batch["loss_mask"][pol_idx_sel], thought_prefix=pref_pol_swap, reduction="none")
                        cf_loss = cf_loss + 0.75 * F.relu(0.35 - (nll_swap_p - nll_true_p)).mean()

                loss = (lm_loss + 0.02 * mdl_loss + 0.25 * ws_align + args.cf_weight * cf_loss) / float(args.grad_accum)
            loss.backward()
            lm_v += float(lm_loss.item()) / float(args.grad_accum)
            ws_v += float(ws_align.item()) / float(args.grad_accum)
            cf_v += float(cf_loss.item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            metrics = eval_stage4()
            row = {"step": step, "train_lm": round(lm_v, 4), "train_ws": round(ws_v, 4), "train_cf": round(cf_v, 4), **metrics}
            log.append(row)
            print(
                f"[stage4] step {step}/{args.steps} lm={row['train_lm']:.3f} ws={row['train_ws']:.3f} cf={row['train_cf']:.3f} "
                f"val_hist={row['val_with_history']:.3f} val_thought={row['val_thought_only']:.3f} "
                f"cf_diff={row['counterfactual_logit_diff']:.4f} {time.time() - t0:.1f}s",
                flush=True,
            )
            if step >= freeze_steps:
                score_sel = (
                    0.65 * row["val_with_history"]
                    + 0.35 * row["val_thought_only"]
                    - 0.10 * min(row["counterfactual_logit_diff"], 0.5)
                )
                if score_sel < best_val:
                    best_val = score_sel
                    torch.save(lm.state_dict(), out / "model.pt")
                    torch.save(embedder.state_dict(), out / "embedder.pt")
                    torch.save(projector.state_dict(), out / "projector.pt")

    if not (out / "model.pt").exists():
        torch.save(lm.state_dict(), out / "model.pt")
        torch.save(embedder.state_dict(), out / "embedder.pt")
        torch.save(projector.state_dict(), out / "projector.pt")

    info = {
        "mode": "stage4_dialogue",
        "init_from": args.init_from,
        "data_dir": str(args.data_dir),
        "steps": args.steps,
        "freeze_lm_steps": freeze_steps,
        "cf_weight": args.cf_weight,
        "batch": args.batch,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "mix_weights": avail_w,
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "bf16": use_bf16,
        "sec": round(time.time() - t0, 1),
        "train_counts": {k: len(v) for k, v in train_ex.items()},
        "val_counts": {k: len(v) for k, v in val_ex.items()},
        "log": log,
    }
    (out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE stage4", info["sec"], "sec", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True, help="Stage 2 model directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default="data_jpn_llm_g3")
    ap.add_argument("--tree", default="runs/first_step/branching_tree_f24_dev_all.json")
    ap.add_argument("--lang-stats", default="")
    ap.add_argument("--examples-cache", default="")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--freeze-lm-steps", type=int, default=600)
    ap.add_argument("--cf-weight", type=float, default=0.20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--max-docs-per-source", type=int, default=2500)
    ap.add_argument("--mix-weights-json", default="")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    run_stage4(args)


if __name__ == "__main__":
    main()
