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
from models.conceptual_loop import MetacognitiveController  # noqa: E402
from models.protomind_core import (  # noqa: E402
    ACT_ASK_WH,
    ACT_ASK_YN,
    ACT_ASSERT,
    ACT_SOCIAL,
    DESK_ANSWER,
    DESK_CONFLICT,
    DESK_EMPTY,
    DESK_INQUIRY,
    DESK_REVISED,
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
    UNKNOWN_NONE,
    ProtoMindCore,
    ThoughtBox,
)
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.unit_tokenizer import UnitTokenizer  # noqa: E402
from models.unified_agent import (  # noqa: E402
    UnsupervisedLanguageStats,
    WorkspaceExtractor,
    _is_dialogue_row,
    _resolve_thought_slot_strings,
    select_turn_focus_tbs,
)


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
    vocab: CharVocab | UnitTokenizer | MinimalSubstitutionTokenizer,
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
    vocab: CharVocab | UnitTokenizer | MinimalSubstitutionTokenizer,
    tree: GrowingUnitTree,
    lang_stats: UnsupervisedLanguageStats,
    ctx: int,
) -> dict[str, list[dict]]:
    """Run isolated per-speaker `ProtoMindCore` sequentially over each dialogue for authentic `ThoughtBox` supervision."""
    examples: dict[str, list[dict]] = defaultdict(list)
    tok_for_ext = vocab if isinstance(vocab, MinimalSubstitutionTokenizer) else None
    for src, docs in docs_by_src.items():
        for doc_turns in docs:
            speakers: list[str] = []
            speaker_to_id: dict[str, int] = {}
            for t_idx, tr in enumerate(doc_turns):
                sp_raw = str(tr.get("speaker") or tr.get("role") or (t_idx % 2))
                if sp_raw not in speaker_to_id:
                    speaker_to_id[sp_raw] = len(speaker_to_id) % 2
                    speakers.append(sp_raw)

            cores = {sp: ProtoMindCore(init_transition=False) for sp in speakers}
            extractors = {sp: WorkspaceExtractor(lang_stats, tree, cores[sp].registry, tokenizer=tok_for_ext) for sp in speakers}
            doc_id = str(doc_turns[0].get("doc_id") or doc_turns[0].get("doc") or "doc")
            bg_sentences = doc_turns[0].get("bg_sentences") or []
            causal_links = doc_turns[0].get("causal_links") or []
            if bg_sentences or causal_links:
                for sp in speakers:
                    c_bg = cores[sp]
                    ex_bg = extractors[sp]
                    bg_props = []
                    for idx_b, b_sent in enumerate(bg_sentences):
                        bg_props.extend(ex_bg.extract_propositions(str(b_sent), speaker_id=2, turn_id=idx_b + 1, doc_id=f"{doc_id}_bg"))
                    if bg_props:
                        c_bg.read_document(bg_props, doc_id=f"{doc_id}_bg")
                    for lk in causal_links:
                        if len(lk) >= 4:
                            s_st, s_sf, _ = ex_bg.canonical_element_surface(str(lk[0]))
                            d_st, d_sf, _ = ex_bg.canonical_element_surface(str(lk[2]))
                            s_eid = ex_bg._register_element_with_tokens(s_st, s_sf, pol=1, raw_pred=str(lk[0]))
                            d_eid = ex_bg._register_element_with_tokens(d_st, d_sf, pol=1, raw_pred=str(lk[2]))
                            c_bg.add_causal_link(s_eid, int(lk[1]), d_eid, int(lk[3]), float(lk[4]) if len(lk) >= 5 else 1.0)
            latest_tb: dict[str, ThoughtBox] = {}
            latest_desk_tb: dict[str, ThoughtBox] = {}
            latest_has_mem: dict[str, bool] = {sp: False for sp in speakers}
            latest_has_conflict: dict[str, bool] = {sp: False for sp in speakers}
            latest_slots: dict[str, tuple[str, str]] = {sp: ("", "") for sp in speakers}
            latest_desk_slots: dict[str, tuple[str, str]] = {sp: ("", "") for sp in speakers}
            ep_hits: dict[str, int] = {sp: 0 for sp in speakers}
            pending_by_sp: dict[
                str,
                list[tuple[int, ThoughtBox, ThoughtBox, bool, bool, tuple[str, str], tuple[str, str]]],
            ] = defaultdict(list)

            prev_raw: str | None = None
            for t_idx, tr in enumerate(doc_turns):
                sp_raw = str(tr.get("speaker") or tr.get("role") or (t_idx % 2))
                sp_id = speaker_to_id[sp_raw]

                train_flag = tr.get("train_loss", True)
                if t_idx >= 1 and train_flag and prev_raw is not None and sp_raw != prev_raw and sp_raw in latest_tb:
                    pending_by_sp[sp_raw].append((
                        t_idx,
                        latest_tb[sp_raw],
                        latest_desk_tb[sp_raw],
                        latest_has_mem[sp_raw],
                        latest_has_conflict[sp_raw],
                        latest_slots[sp_raw],
                        latest_desk_slots[sp_raw],
                    ))

                for other_sp in speakers:
                    if other_sp == sp_raw:
                        continue
                    c_sp = cores[other_sp]
                    ext_sp = extractors[other_sp]
                    props = ext_sp.extract_propositions(
                        tr["text"],
                        speaker_id=sp_id,
                        turn_id=t_idx + 1,
                        doc_id=doc_id,
                        core=c_sp,
                    )
                    turn_tbs: list[ThoughtBox] = [c_sp.step(p) for p in props]
                    last_tb, _, active_tbs = select_turn_focus_tbs(props, turn_tbs)
                    if last_tb is not None:
                        desk_tb = active_tbs[-1] if active_tbs else last_tb
                        if active_tbs:
                            ep_hits[other_sp] += 1
                        latest_tb[other_sp] = last_tb
                        latest_desk_tb[other_sp] = desk_tb
                        latest_slots[other_sp] = _resolve_thought_slot_strings(last_tb, c_sp.registry)
                        latest_desk_slots[other_sp] = (
                            _resolve_thought_slot_strings(desk_tb, c_sp.registry)
                            if desk_tb.has_desk_evidence()
                            else ("", "")
                        )
                    else:
                        social_tb = ThoughtBox(speech_act=ACT_SOCIAL, epistemic_state=STATE_SOCIAL, meta_class=0)
                        latest_tb[other_sp] = social_tb
                        latest_desk_tb[other_sp] = social_tb
                        latest_slots[other_sp] = ("", "")
                        latest_desk_slots[other_sp] = ("", "")
                    latest_has_mem[other_sp] = len(c_sp.ltm.claims) > 0
                    latest_has_conflict[other_sp] = c_sp.desk.pending_conflict is not None
                prev_raw = sp_raw

            sp_is_ep = {
                sp: (ep_hits[sp] >= 1) and (ep_hits[sp] / max(1, len(pending_by_sp[sp])) >= 0.18)
                for sp in speakers
            }
            any_ep = any(sp_is_ep.values())

            for sp, pend_list in pending_by_sp.items():
                if any_ep and not sp_is_ep[sp]:
                    # Asymmetric interrogator/teacher turns are prompts/challenges rather than grounded learner replies
                    continue
                doc_is_epistemic = sp_is_ep[sp]
                for t_idx, prev_tb, desk_tb, prev_has_mem, prev_has_conflict, (ent_str, el_str), (d_ent_str, d_el_str) in pend_list:
                    prev_txt = doc_turns[t_idx - 1]["text"].strip()
                    u_ids = vocab.encode(prev_txt)[: min(96, ctx - 4)]
                    if not u_ids:
                        continue
                    ids_full, mask_full = _encode_turns_pair(doc_turns, t_idx, vocab, ctx, drop_history=False)
                    ids_drop, mask_drop = _encode_turns_pair(doc_turns, t_idx, vocab, ctx, drop_history=True)
                    if sum(mask_full) >= 2 and sum(mask_drop) >= 2:
                        act_id, state_id, pol_idx = prev_tb.to_discrete_tuple()
                        unk_kind_id = prev_tb.unknown_kind_id()
                        if state_id == STATE_UNKNOWN and prev_has_conflict:
                            state_id = STATE_REVISED
                            is_ep_unk = False
                            unk_kind_id = 0
                        else:
                            is_ep_unk = (state_id == STATE_UNKNOWN) and doc_is_epistemic
                        if state_id == STATE_SOCIAL:
                            ent_str, el_str = "", ""
                        ent_ids = vocab.encode(ent_str)[:24] if ent_str else []
                        el_ids = vocab.encode(el_str)[:24] if el_str else []

                        desk_sig, desk_pol_idx, desk_unk_kind = desk_tb.to_desk_tuple()
                        if desk_sig == DESK_EMPTY:
                            d_ent_str, d_el_str = "", ""
                        desk_ent_ids = vocab.encode(d_ent_str)[:24] if d_ent_str else []
                        desk_el_ids = vocab.encode(d_el_str)[:24] if d_el_str else []
                        is_question = bool(prev_tb.speech_act in (ACT_ASK_YN, ACT_ASK_WH))

                        active_prov = list(desk_tb.provenance_trace) if desk_sig != DESK_EMPTY else [0.0, 0.0, 0.0, 0.0]
                        active_tens = list(desk_tb.tension_trace) if desk_sig != DESK_EMPTY else [0.0, 0.0, 0.0, 0.0]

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
                            "ent_ids": ent_ids,
                            "el_ids": el_ids,
                            "unk_kind_id": unk_kind_id,
                            "desk_sig": desk_sig,
                            "desk_pol_idx": desk_pol_idx,
                            "desk_unk_kind": desk_unk_kind,
                            "desk_ent_ids": desk_ent_ids,
                            "desk_el_ids": desk_el_ids,
                            "is_question": is_question,
                            "prov_vec": active_prov,
                            "tension_vec": active_tens,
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
    distractor_prob: float = 0.0,
    desk_mode: bool = False,
) -> dict[str, torch.Tensor]:
    """Collate with state/desk-gated history_dropout plus optional cross-entity distractor prepending."""
    B = len(items)
    use_desk = bool(desk_mode and items and "desk_sig" in items[0])
    ent_key = "desk_ent_ids" if use_desk else "ent_ids"
    el_key = "desk_el_ids" if use_desk else "el_ids"

    u_len = max(len(it["u_ids"]) for it in items)
    use_drops: list[bool] = []
    chosen_seqs: list[list[int]] = []
    chosen_masks: list[list[int]] = []
    for b, it in enumerate(items):
        if use_desk:
            is_factual = int(it["desk_sig"]) != DESK_EMPTY
            effective_drop = drop_prob if is_factual else 0.0
        else:
            st_id = int(it["state_id"])
            ep_unk = bool(it["epistemic_unknown"]) if "epistemic_unknown" in it else bool(it.get("has_memory_facts", False))
            effective_drop = 0.0 if (st_id in preserve_states or (st_id == STATE_UNKNOWN and not ep_unk)) else drop_prob
            is_factual = (
                st_id in (STATE_KNOWN, STATE_DERIVED, STATE_CONTRADICTORY, STATE_REVISED)
                or (st_id == STATE_UNKNOWN and ep_unk)
            )
        d = rng.random() < effective_drop
        use_drops.append(d)
        seq = list(it["ids_drop"] if d else it["ids_full"])
        msk = list(it["mask_drop"] if d else it["mask_full"])
        if not d and is_factual and distractor_prob > 0.0 and B >= 2 and rng.random() < distractor_prob:
            my_ent = tuple(it.get(ent_key, ()))
            cands = [
                j for j in range(B)
                if j != b and tuple(items[j].get(ent_key, ())) != my_ent and len(items[j]["ids_drop"]) <= ctx // 2
            ]
            if not cands:
                cands = [j for j in range(B) if j != b and len(items[j]["ids_drop"]) <= ctx // 2]
            if cands:
                pick = items[rng.choice(cands)]
                d_ids = list(pick["ids_drop"])
                seq = d_ids + list(it["ids_drop"])
                msk = ([0] * len(d_ids)) + list(it["mask_drop"])
        chosen_seqs.append(seq)
        chosen_masks.append(msk)
    T = min(ctx + 1, max(2, max(len(s) for s in chosen_seqs)))

    u_mat = torch.full((B, u_len), pad_id, dtype=torch.long)
    u_mask = torch.zeros((B, u_len), dtype=torch.bool)
    x_mat = torch.full((B, T), pad_id, dtype=torch.long)
    m_mat = torch.zeros((B, T), dtype=torch.bool)
    states = torch.zeros(B, dtype=torch.long)
    acts = torch.zeros(B, dtype=torch.long)
    pols = torch.zeros(B, dtype=torch.long)
    has_mem_t = torch.zeros(B, dtype=torch.bool)
    ep_unk_t = torch.zeros(B, dtype=torch.bool)
    unk_kinds = torch.zeros(B, dtype=torch.long)
    desk_sigs = torch.zeros(B, dtype=torch.long)
    desk_pols = torch.ones(B, dtype=torch.long)
    desk_unk_kinds = torch.zeros(B, dtype=torch.long)
    is_questions = torch.zeros(B, dtype=torch.bool)
    prov_mat = torch.zeros((B, 4), dtype=torch.float32)
    tens_mat = torch.zeros((B, 4), dtype=torch.float32)
    ent_len = max(1, max((len(it.get(ent_key, ())) for it in items), default=0))
    el_len = max(1, max((len(it.get(el_key, ())) for it in items), default=0))
    ent_mat = torch.full((B, ent_len), pad_id, dtype=torch.long)
    ent_mask = torch.zeros((B, ent_len), dtype=torch.bool)
    el_mat = torch.full((B, el_len), pad_id, dtype=torch.long)
    el_mask = torch.zeros((B, el_len), dtype=torch.bool)

    for b, it in enumerate(items):
        ui = it["u_ids"][:u_len]
        u_mat[b, :len(ui)] = torch.tensor(ui, dtype=torch.long)
        u_mask[b, :len(ui)] = True

        src_ids = chosen_seqs[b][-T:]
        src_msk = chosen_masks[b][-T:]
        x_mat[b, :len(src_ids)] = torch.tensor(src_ids, dtype=torch.long)
        m_mat[b, :len(src_msk)] = torch.tensor(src_msk, dtype=torch.bool)

        states[b] = it["state_id"]
        acts[b] = it["act_id"]
        pols[b] = it["pol_idx"]
        has_mem_t[b] = bool(it.get("has_memory_facts", False))
        ep_unk_t[b] = bool(it["epistemic_unknown"]) if "epistemic_unknown" in it else bool(it.get("has_memory_facts", False))
        unk_kinds[b] = int(it.get("unk_kind_id", 0))
        dsig_b = int(it.get("desk_sig", DESK_EMPTY))
        desk_sigs[b] = dsig_b
        desk_pols[b] = int(it.get("desk_pol_idx", 1))
        desk_unk_kinds[b] = int(it.get("desk_unk_kind", UNKNOWN_NONE))
        is_questions[b] = bool(it.get("is_question", False))
        if "prov_vec" in it:
            prov_mat[b] = torch.tensor(it["prov_vec"][:4], dtype=torch.float32)
        elif dsig_b != DESK_EMPTY:
            prov_mat[b] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        if "tension_vec" in it:
            tens_mat[b] = torch.tensor(it["tension_vec"][:4], dtype=torch.float32)
        elif dsig_b == DESK_CONFLICT:
            tens_mat[b] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        e_i = it.get(ent_key, ())[:ent_len]
        if e_i:
            ent_mat[b, :len(e_i)] = torch.tensor(e_i, dtype=torch.long)
            ent_mask[b, :len(e_i)] = True
        l_i = it.get(el_key, ())[:el_len]
        if l_i:
            el_mat[b, :len(l_i)] = torch.tensor(l_i, dtype=torch.long)
            el_mask[b, :len(l_i)] = True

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
        "unk_kind_ids": unk_kinds.to(device),
        "desk_sig": desk_sigs.to(device),
        "desk_pol_idx": desk_pols.to(device),
        "desk_unk_kind": desk_unk_kinds.to(device),
        "is_question": is_questions.to(device),
        "prov_vec": prov_mat.to(device),
        "tension_vec": tens_mat.to(device),
        "ent_ids": ent_mat.to(device),
        "ent_mask": ent_mask.to(device),
        "el_ids": el_mat.to(device),
        "el_mask": el_mask.to(device),
    }


def _compute_slot_vecs(
    lm: ProtoMindLM,
    batch: dict[str, torch.Tensor],
    *,
    token_slots: bool = False,
    n_ent_slots: int = 4,
    n_el_slots: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if token_slots:
        ent_vec, has_ent = lm.slot_token_embeddings(batch["ent_ids"], batch["ent_mask"], max_slots=n_ent_slots)
        el_vec, has_el = lm.slot_token_embeddings(batch["el_ids"], batch["el_mask"], max_slots=n_el_slots)
    else:
        ent_vec, has_ent = lm.pool_slot_embeddings(batch["ent_ids"], batch["ent_mask"])
        el_vec, has_el = lm.pool_slot_embeddings(batch["el_ids"], batch["el_mask"])
    return ent_vec, has_ent, el_vec, has_el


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
    if (init_dir / "dynamic_unit_tokenizer.json").exists():
        vocab: MinimalSubstitutionTokenizer | UnitTokenizer | CharVocab = MinimalSubstitutionTokenizer.load(
            init_dir / "dynamic_unit_tokenizer.json"
        )
    elif (init_dir / "unit_tokenizer.json").exists():
        vocab = UnitTokenizer.load(init_dir / "unit_tokenizer.json")
    else:
        vocab = CharVocab(json.loads((init_dir / "vocab.json").read_text(encoding="utf-8")))
    cfg = json.loads((init_dir / "model_config.json").read_text(encoding="utf-8"))
    lm_overrides: dict = {"grad_checkpoint": bool(getattr(args, "grad_checkpoint", False))}
    if not (init_dir / "embedder.pt").exists() and cfg.get("arch") == "modern" and "prefix_scale" not in cfg:
        lm_overrides["prefix_scale"] = 1.0 / math.sqrt(int(cfg["d_model"]))
    lm = ProtoMindLM.from_config(len(vocab), cfg, **lm_overrides).to(dev)
    lm.load_state_dict(torch.load(init_dir / "model.pt", map_location=dev, weights_only=True))

    use_desk_mode = bool(getattr(args, "desk_mode", True) and not getattr(args, "legacy_state_mode", False))
    if (init_dir / "embedder.pt").exists():
        embedder = ThoughtBoxEmbedder.from_state_dict(
            torch.load(init_dir / "embedder.pt", map_location=dev, weights_only=True),
            d_model=cfg["d_model"],
            n_prefix=cfg.get("n_prefix", 4),
        ).to(dev)
        lm.resize_prefix_positions(embedder.n_prefix)
        use_desk_mode = bool(getattr(embedder, "desk_mode", False))
    else:
        target_np = max(4, int(args.n_prefix))
        lm.resize_prefix_positions(target_np)
        embedder = ThoughtBoxEmbedder(
            d_model=cfg["d_model"], n_prefix=target_np, slot_separated=True, desk_mode=use_desk_mode
        ).to(dev)
    projector = WorkspaceProjector(d_model=cfg["d_model"]).to(dev)
    if (init_dir / "projector.pt").exists():
        projector.load_state_dict(torch.load(init_dir / "projector.pt", map_location=dev, weights_only=True))

    enable_mc = bool(getattr(args, "enable_metacog", False))
    metacog = MetacognitiveController(d_model=cfg["d_model"], calibrated_init=enable_mc).to(dev)
    if getattr(args, "metacog_init", "") and (ROOT / args.metacog_init).exists():
        metacog.load_state_dict(torch.load(ROOT / args.metacog_init, map_location=dev, weights_only=True))
    elif (init_dir / "metacog.pt").exists():
        metacog.load_state_dict(torch.load(init_dir / "metacog.pt", map_location=dev, weights_only=True))
    if enable_mc and abs(float(metacog.calibration_scale.item())) < 1e-6:
        with torch.no_grad():
            metacog.calibration_scale.fill_(0.25)

    tree_path = ROOT / args.tree
    tree = GrowingUnitTree.load(tree_path) if tree_path.exists() else GrowingUnitTree()

    ls_path = ROOT / args.lang_stats if args.lang_stats else (init_dir / "lang_stats.json")
    if ls_path.exists():
        lang_stats = UnsupervisedLanguageStats.load(ls_path)
    else:
        ls_tok = vocab if isinstance(vocab, MinimalSubstitutionTokenizer) else None
        lang_stats = UnsupervisedLanguageStats.fit(
            data_dir / "corpus.jsonl",
            tree,
            tokenizer=ls_tok,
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
            "multiturn_epistemic",
            "soda_en_chat",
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
            ("multiturn_epistemic_train.jsonl", "multiturn_epistemic"),
            ("soda_en_chat_train.jsonl", "soda_en_chat"),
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
            ("multiturn_epistemic_heldout.jsonl", "multiturn_epistemic"),
            ("soda_en_chat_heldout.jsonl", "soda_en_chat"),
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
    elif train_ex.get("multiturn_epistemic"):
        mix_weights = {
            "natural_topic_chat": 0.32,
            "real_persona_chat": 0.29,
            "natural_everyday": 0.08,
            "nucc": 0.07,
            "soda_en_chat": 0.06,
            "multiturn_epistemic": 0.08,
            "diverse_epistemic": 0.04,
            "natural_epistemic": 0.04,
            "jmultiwoz": 0.01,
            "school_g3": 0.01,
        }
    elif train_ex.get("diverse_epistemic"):
        mix_weights = {
            "natural_topic_chat": 0.38,
            "real_persona_chat": 0.36,
            "nucc": 0.10,
            "diverse_epistemic": 0.09,
            "natural_epistemic": 0.05,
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
    for ep_src, src_items in train_ex.items():
        if src_items and ("epistemic" in ep_src or "metacog" in ep_src or any(int(it.get("desk_sig", 0)) != DESK_EMPTY for it in src_items[:250])):
            gb: dict[tuple[int, ...], list[dict]] = defaultdict(list)
            for it in src_items:
                if use_desk_mode and "desk_sig" in it:
                    gb[(int(it["desk_sig"]), int(it["desk_pol_idx"]), int(bool(it.get("is_question", False))))].append(it)
                else:
                    gb[(int(it["state_id"]), int(it["pol_idx"]))].append(it)
            N_s = max(1, len(src_items))
            n_bk = max(1, len(gb))
            b_lists: list[list[dict]] = []
            b_weights: list[float] = []
            for key_t, lst in gb.items():
                n_b = len(lst)
                sig_val = key_t[0]
                active_boost = 1.5 if (use_desk_mode and sig_val != DESK_EMPTY) else 1.0
                w_b = min(n_b * 2.5, (n_b ** 0.5) * (N_s ** 0.5) / n_bk * active_boost)
                b_lists.append(lst)
                b_weights.append(max(1e-4, float(w_b)))
            bucket_samplers[ep_src] = (b_lists, b_weights)

    if use_desk_mode:
        desk_hist = {src: dict(sorted(Counter(int(it.get("desk_sig", 0)) for it in lst).items())) for src, lst in train_ex.items()}
        print("Train examples:", {k: len(v) for k, v in train_ex.items()}, "desk_mode=True desk_hist:", desk_hist, flush=True)
    else:
        state_hist = {src: dict(sorted(Counter(it["state_id"] for it in lst).items())) for src, lst in train_ex.items()}
        print("Train examples:", {k: len(v) for k, v in train_ex.items()}, "state_hist:", state_hist, flush=True)
    total_w = max(1e-9, sum(avail_w.values()))
    total_rows = int(args.steps) * int(args.batch)
    proj_epochs = {
        src: round((total_rows * (avail_w[src] / total_w)) / max(1, len(train_ex[src])), 3)
        for src in avail_w
    }
    print("Mix weights:", avail_w, flush=True)
    print("Projected Stage 4 epochs:", proj_epochs, flush=True)
    over_4 = {k: v for k, v in proj_epochs.items() if v > 4.0}
    if over_4:
        print(f"WARNING: Stage 4 sources exceed 4.0 projected epochs: {over_4}", flush=True)
    print("Val examples:", {k: len(v) for k, v in val_ex.items()}, flush=True)

    pad_id = vocab.stoi.get(DOC_SEP, 0)
    use_token_slots = bool(getattr(embedder, "token_slots", False))
    n_ent_s = int(getattr(embedder, "n_ent_slots", 4))
    n_el_s = int(getattr(embedder, "n_el_slots", 4))
    params = list(lm.parameters()) + list(embedder.parameters()) + list(projector.parameters()) + list(metacog.parameters())
    head_mult = float(getattr(args, "head_lr_mult", 20.0))
    opt = torch.optim.AdamW([
        {"params": list(lm.parameters()), "lr": args.lr, "lr_mult": 1.0, "weight_decay": 0.01},
        {
            "params": list(embedder.parameters()) + list(projector.parameters()) + list(metacog.parameters()),
            "lr": args.lr * head_mult,
            "lr_mult": head_mult,
            "weight_decay": 0.02,
        },
    ], betas=(0.9, 0.95))

    def _apply_batch_metacog(pref_t: torch.Tensor, b_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        if not enable_mc and abs(float(metacog.calibration_scale.item())) <= 1e-8:
            return pref_t
        active_m = (b_dict["desk_sig"] != DESK_EMPTY).view(-1, 1, 1).to(pref_t.dtype) if use_desk_mode else torch.ones((pref_t.size(0), 1, 1), device=pref_t.device, dtype=pref_t.dtype)
        cal = metacog.calibration_vector_batch(b_dict["tension_vec"], b_dict["prov_vec"]).to(pref_t.dtype) * active_m
        out_p = pref_t.clone()
        k_s = min(2, out_p.size(1))
        out_p[:, :k_s, :] = out_p[:, :k_s, :] + cal
        return out_p
    use_bf16 = bool(args.bf16 and dev.type == "cuda")
    use_fp16 = bool(getattr(args, "fp16", False) and dev.type == "cuda" and not use_bf16)
    amp_enabled = use_bf16 or use_fp16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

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
            b_hist = collate_stage4_batch(
                items, pad_id, cfg["ctx"], dev, drop_prob=0.0, rng=vrng, preserve_states=(), desk_mode=use_desk_mode
            )
            b_drop = collate_stage4_batch(
                items, pad_id, cfg["ctx"], dev, drop_prob=1.0, rng=vrng, preserve_states=(), desk_mode=use_desk_mode
            )

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                h_u = lm.encode_hidden(b_hist["u_ids"])
                sp = projector.soft_thought_inputs(h_u, attention_mask=b_hist["u_mask"], tau=1.0, hard=True)
                ent_vec, has_ent, el_vec, has_el = _compute_slot_vecs(
                    lm, b_hist, token_slots=use_token_slots, n_ent_slots=n_ent_s, n_el_slots=n_el_s
                )
                sig_k = "desk_sig" if use_desk_mode else "state_id"
                pol_k = "desk_pol_idx" if use_desk_mode else "pol_idx"
                unk_k = "desk_unk_kind" if use_desk_mode else "unk_kind_ids"
                pref = _apply_batch_metacog(embedder(
                    b_hist[sig_k], b_hist["act_id"], b_hist[pol_k], sp["concept_vec"],
                    entity_vec=ent_vec, element_vec=el_vec, unk_kind_ids=b_hist[unk_k],
                    has_entity=has_ent, has_element=has_el,
                ), b_hist)

                hist_losses.append(float(lm.loss(b_hist["x"], b_hist["loss_mask"], thought_prefix=pref).item()))
                drop_losses.append(float(lm.loss(b_drop["x"], b_drop["loss_mask"], thought_prefix=pref).item()))

                if use_desk_mode:
                    swapped_sig = torch.where(
                        b_drop["desk_sig"] != DESK_EMPTY,
                        torch.full_like(b_drop["desk_sig"], DESK_EMPTY),
                        torch.full_like(b_drop["desk_sig"], DESK_ANSWER),
                    )
                    swapped_pol = torch.where(
                        b_drop["desk_sig"] != DESK_EMPTY,
                        torch.ones_like(b_drop["desk_pol_idx"]),
                        torch.full_like(b_drop["desk_pol_idx"], 2),
                    )
                    pref_swap = embedder(
                        swapped_sig, b_drop["act_id"], swapped_pol, sp["concept_vec"],
                        entity_vec=ent_vec, element_vec=el_vec, unk_kind_ids=torch.zeros_like(b_drop["desk_unk_kind"]),
                        has_entity=torch.zeros_like(has_ent), has_element=torch.zeros_like(has_el),
                    )
                else:
                    swapped_state = torch.where(
                        b_drop["state_id"] == STATE_UNKNOWN,
                        torch.full_like(b_drop["state_id"], STATE_KNOWN),
                        torch.full_like(b_drop["state_id"], STATE_UNKNOWN),
                    )
                    swapped_pol = 2 - b_drop["pol_idx"]
                    pref_swap = embedder(
                        swapped_state, b_drop["act_id"], swapped_pol, sp["concept_vec"],
                        entity_vec=ent_vec, element_vec=el_vec, unk_kind_ids=b_drop["unk_kind_ids"],
                        has_entity=has_ent, has_element=has_el,
                    )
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
            bh = collate_stage4_batch(pick, pad_id, cfg["ctx"], dev, drop_prob=0.0, rng=vrng, desk_mode=use_desk_mode)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                hu = lm.encode_hidden(bh["u_ids"])
                sp_s = projector.soft_thought_inputs(hu, attention_mask=bh["u_mask"], tau=1.0, hard=True)
                ent_s, has_ent_s, el_s, has_el_s = _compute_slot_vecs(
                    lm, bh, token_slots=use_token_slots, n_ent_slots=n_ent_s, n_el_slots=n_el_s
                )
                sig_k = "desk_sig" if use_desk_mode else "state_id"
                pol_k = "desk_pol_idx" if use_desk_mode else "pol_idx"
                unk_k = "desk_unk_kind" if use_desk_mode else "unk_kind_ids"
                pf_s = _apply_batch_metacog(embedder(
                    bh[sig_k], bh["act_id"], bh[pol_k], sp_s["concept_vec"],
                    entity_vec=ent_s, element_vec=el_s, unk_kind_ids=bh[unk_k],
                    has_entity=has_ent_s, has_element=has_el_s,
                ), bh)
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
    if isinstance(vocab, MinimalSubstitutionTokenizer):
        vocab.save(out / "dynamic_unit_tokenizer.json")
        tok_kind = "dynamic_unit"
    elif isinstance(vocab, UnitTokenizer):
        vocab.save(out / "unit_tokenizer.json")
        tok_kind = "unit"
    else:
        (out / "vocab.json").write_text(json.dumps(vocab.itos, ensure_ascii=False), encoding="utf-8")
        tok_kind = "char"
    (out / "model_config.json").write_text(json.dumps({**lm.config(), "model_type": "protomind", "tokenizer": tok_kind}, indent=1), encoding="utf-8")

    best_val = float("inf")
    log: list[dict] = []
    freeze_steps = min(args.freeze_lm_steps, max(0, args.steps - 1)) if args.freeze_lm_steps > 0 else 0
    if freeze_steps > 0:
        for p in lm.parameters():
            p.requires_grad_(False)
    print(f"Stage 4 schedule: n_prefix={lm.n_prefix} (token_slots={use_token_slots}), steps={args.steps}, freeze_lm_steps={freeze_steps}, lr={args.lr}, cf_weight={args.cf_weight}, concept_cf_weight={args.concept_cf_weight}, drop_prob={args.factual_drop_prob}, distractor_prob={args.distractor_prob}", flush=True)

    lm.train()
    embedder.train()
    projector.train()

    for step in range(1, args.steps + 1):
        if freeze_steps > 0 and step == freeze_steps + 1:
            for p in lm.parameters():
                p.requires_grad_(True)
            print(f"[stage4] step {step}: unfreezing LM backbone", flush=True)

        emb_warmup = min(1.0, step / max(1, min(200, args.steps // 2)))
        emb_decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, args.steps))))
        cur_emb_lr = args.lr * emb_warmup * (0.15 + 0.85 * emb_decay)

        if step <= freeze_steps:
            cur_lm_lr = 0.0
        else:
            lm_step = step - freeze_steps
            lm_total = max(1, args.steps - freeze_steps)
            lm_warmup = min(1.0, lm_step / max(1, min(100, lm_total // 4))) if freeze_steps > 0 else min(1.0, step / max(1, min(200, args.steps // 2)))
            lm_decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, lm_step / lm_total)))
            cur_lm_lr = args.lr * lm_warmup * (0.15 + 0.85 * lm_decay)

        for pg_idx, pg in enumerate(opt.param_groups):
            if pg_idx == 0:
                pg["lr"] = cur_lm_lr * float(pg.get("lr_mult", 1.0))
            else:
                pg["lr"] = cur_emb_lr * float(pg.get("lr_mult", 1.0))

        opt.zero_grad(set_to_none=True)
        lm_v, ws_v, cf_v, ccf_v = 0.0, 0.0, 0.0, 0.0
        for micro in range(args.grad_accum):
            items = _sample_mix(train_ex, avail_w, args.batch, rng, bucket_samplers=bucket_samplers)
            batch = collate_stage4_batch(
                items, pad_id, cfg["ctx"], dev,
                drop_prob=args.factual_drop_prob,
                rng=rng,
                distractor_prob=args.distractor_prob,
                desk_mode=use_desk_mode,
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                h_u = lm.encode_hidden(batch["u_ids"])
                sp = projector.soft_thought_inputs(h_u, attention_mask=batch["u_mask"], tau=1.0, hard=True)
                ent_vec, has_ent, el_vec, has_el = _compute_slot_vecs(
                    lm, batch, token_slots=use_token_slots, n_ent_slots=n_ent_s, n_el_slots=n_el_s
                )
                if use_desk_mode:
                    # Keep ground-truth WorkingDesk polarity on desk_sig != DESK_EMPTY rows so question neutral text does not erase answer +/- polarity
                    prefix_in = embedder(
                        batch["desk_sig"], batch["act_id"], batch["desk_pol_idx"], sp["concept_vec"],
                        entity_vec=ent_vec, element_vec=el_vec, unk_kind_ids=batch["desk_unk_kind"],
                        has_entity=has_ent, has_element=has_el,
                    )
                elif (step + micro) % 2 == 0:
                    prefix_in = embedder(
                        batch["state_id"], batch["act_id"], batch["pol_idx"], sp["concept_vec"],
                        entity_vec=ent_vec, element_vec=el_vec, unk_kind_ids=batch["unk_kind_ids"],
                        has_entity=has_ent, has_element=has_el,
                    )
                else:
                    prefix_in = embedder(
                        batch["state_id"], sp["act_probs"], sp["pol_probs"], sp["concept_vec"],
                        entity_vec=ent_vec, element_vec=el_vec, unk_kind_ids=batch["unk_kind_ids"],
                        has_entity=has_ent, has_element=has_el,
                    )
                prefix_in = _apply_batch_metacog(prefix_in, batch)
                lm_loss = lm.loss(batch["x"], batch["loss_mask"], thought_prefix=prefix_in)
                mdl_loss = projector.mdl_sparsity_loss(torch.softmax(sp["act_logits"], dim=-1)) + \
                    projector.mdl_sparsity_loss(torch.softmax(sp["pol_logits"], dim=-1))
                ws_align = F.cross_entropy(sp["act_logits"], batch["act_id"]) + \
                    F.cross_entropy(sp["pol_logits"], batch["pol_idx"])

                if use_desk_mode:
                    ep_mask = (batch["desk_sig"] != DESK_EMPTY)
                else:
                    ep_mask = (
                        (batch["state_id"] == STATE_KNOWN)
                        | (batch["state_id"] == STATE_DERIVED)
                        | (batch["state_id"] == STATE_CONTRADICTORY)
                        | (batch["state_id"] == STATE_REVISED)
                        | batch["epistemic_unknown"]
                    )
                cf_loss = torch.zeros((), device=dev)
                if args.cf_weight > 0.0:
                    ep_idx = torch.nonzero(ep_mask, as_tuple=False).squeeze(-1)[:8]
                    if ep_idx.numel() > 0:
                        if use_desk_mode:
                            pref_swap = embedder(
                                torch.full_like(batch["desk_sig"][ep_idx], DESK_EMPTY),
                                batch["act_id"][ep_idx],
                                torch.ones_like(batch["desk_pol_idx"][ep_idx]),
                                sp["concept_vec"][ep_idx],
                                entity_vec=ent_vec[ep_idx],
                                element_vec=el_vec[ep_idx],
                                unk_kind_ids=torch.zeros_like(batch["desk_unk_kind"][ep_idx]),
                                has_entity=torch.zeros_like(has_ent[ep_idx]),
                                has_element=torch.zeros_like(has_el[ep_idx]),
                            )
                            margin_cf = 0.40
                        else:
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
                                entity_vec=ent_vec[ep_idx],
                                element_vec=el_vec[ep_idx],
                                unk_kind_ids=batch["unk_kind_ids"][ep_idx],
                                has_entity=has_ent[ep_idx],
                                has_element=has_el[ep_idx],
                            )
                            margin_cf = 0.35
                        nll_true = lm.loss(batch["x"][ep_idx], batch["loss_mask"][ep_idx], thought_prefix=prefix_in[ep_idx], reduction="none")
                        nll_swap = lm.loss(batch["x"][ep_idx], batch["loss_mask"][ep_idx], thought_prefix=pref_swap, reduction="none")
                        cf_loss = F.relu(margin_cf - (nll_swap - nll_true)).mean()
                    if use_desk_mode:
                        pol_mask = (batch["desk_sig"] == DESK_ANSWER) & (
                            (batch["desk_pol_idx"] == 0) | (batch["desk_pol_idx"] == 2)
                        )
                        pol_sig_t = batch["desk_sig"]
                        pol_val_t = batch["desk_pol_idx"]
                        unk_src_t = batch["desk_unk_kind"]
                        pol_weight = 0.85
                        pol_margin = 0.45
                    else:
                        pol_mask = ((batch["state_id"] == STATE_KNOWN) | (batch["state_id"] == STATE_DERIVED)) & (
                            (batch["pol_idx"] == 0) | (batch["pol_idx"] == 2)
                        )
                        pol_sig_t = batch["state_id"]
                        pol_val_t = batch["pol_idx"]
                        unk_src_t = batch["unk_kind_ids"]
                        pol_weight = 0.75
                        pol_margin = 0.35
                    pol_idx_sel = torch.nonzero(pol_mask, as_tuple=False).squeeze(-1)[:8]
                    if pol_idx_sel.numel() > 0:
                        pref_pol_swap = embedder(
                            pol_sig_t[pol_idx_sel],
                            batch["act_id"][pol_idx_sel],
                            2 - pol_val_t[pol_idx_sel],
                            sp["concept_vec"][pol_idx_sel],
                            entity_vec=ent_vec[pol_idx_sel],
                            element_vec=el_vec[pol_idx_sel],
                            unk_kind_ids=unk_src_t[pol_idx_sel],
                            has_entity=has_ent[pol_idx_sel],
                            has_element=has_el[pol_idx_sel],
                        )
                        nll_true_p = lm.loss(batch["x"][pol_idx_sel], batch["loss_mask"][pol_idx_sel], thought_prefix=prefix_in[pol_idx_sel], reduction="none")
                        nll_swap_p = lm.loss(batch["x"][pol_idx_sel], batch["loss_mask"][pol_idx_sel], thought_prefix=pref_pol_swap, reduction="none")
                        cf_loss = cf_loss + pol_weight * F.relu(pol_margin - (nll_swap_p - nll_true_p)).mean()
                    if use_desk_mode:
                        con_idx = torch.nonzero(batch["desk_sig"] == DESK_CONFLICT, as_tuple=False).squeeze(-1)[:8]
                        if con_idx.numel() > 0:
                            pref_con_swap = embedder(
                                torch.full_like(batch["desk_sig"][con_idx], DESK_ANSWER),
                                batch["act_id"][con_idx],
                                torch.full_like(batch["desk_pol_idx"][con_idx], 2),
                                sp["concept_vec"][con_idx],
                                entity_vec=ent_vec[con_idx],
                                element_vec=el_vec[con_idx],
                                unk_kind_ids=torch.zeros_like(batch["desk_unk_kind"][con_idx]),
                                has_entity=has_ent[con_idx],
                                has_element=has_el[con_idx],
                            )
                            nll_true_c = lm.loss(batch["x"][con_idx], batch["loss_mask"][con_idx], thought_prefix=prefix_in[con_idx], reduction="none")
                            nll_swap_c = lm.loss(batch["x"][con_idx], batch["loss_mask"][con_idx], thought_prefix=pref_con_swap, reduction="none")
                            cf_loss = cf_loss + 0.85 * F.relu(0.45 - (nll_swap_c - nll_true_c)).mean()

                concept_cf = torch.zeros((), device=dev)
                if args.concept_cf_weight > 0.0:
                    has_ent_row = has_ent.any(dim=-1) if has_ent.dim() == 2 else has_ent
                    has_el_row = has_el.any(dim=-1) if has_el.dim() == 2 else has_el
                    c_mask = ep_mask & (has_ent_row | has_el_row)
                    c_idx = torch.nonzero(c_mask, as_tuple=False).squeeze(-1)[:12]
                    if c_idx.numel() >= 2:
                        ent_c = ent_vec[c_idx]
                        el_c = el_vec[c_idx]
                        has_ent_c = has_ent[c_idx]
                        has_el_c = has_el[c_idx]
                        ent_row_c = has_ent_row[c_idx]
                        el_row_c = has_el_row[c_idx]
                        ent_ids_c = batch["ent_ids"][c_idx].masked_fill(~batch["ent_mask"][c_idx], pad_id)
                        el_ids_c = batch["el_ids"][c_idx].masked_fill(~batch["el_mask"][c_idx], pad_id)

                        ent_roll = ent_c.roll(1, dims=0)
                        has_ent_roll = has_ent_c.roll(1, dims=0)
                        diff_ent = (ent_ids_c != ent_ids_c.roll(1, dims=0)).any(dim=-1) & ent_row_c & ent_row_c.roll(1, dims=0)

                        el_roll = el_c.roll(1, dims=0)
                        has_el_roll = has_el_c.roll(1, dims=0)
                        diff_el = (el_ids_c != el_ids_c.roll(1, dims=0)).any(dim=-1) & el_row_c & el_row_c.roll(1, dims=0)

                        c_sig_t = batch["desk_sig"] if use_desk_mode else batch["state_id"]
                        c_pol_t = batch["desk_pol_idx"] if use_desk_mode else batch["pol_idx"]
                        c_unk_t = batch["desk_unk_kind"] if use_desk_mode else batch["unk_kind_ids"]
                        nll_c_true = lm.loss(batch["x"][c_idx], batch["loss_mask"][c_idx], thought_prefix=prefix_in[c_idx], reduction="none")
                        ccf_terms: list[torch.Tensor] = []
                        if diff_ent.any():
                            pref_ent_swap = embedder(
                                c_sig_t[c_idx], batch["act_id"][c_idx], c_pol_t[c_idx],
                                sp["concept_vec"][c_idx],
                                entity_vec=ent_roll, element_vec=el_c,
                                unk_kind_ids=c_unk_t[c_idx],
                                has_entity=has_ent_roll, has_element=has_el_c,
                            )
                            nll_ent_swap = lm.loss(batch["x"][c_idx], batch["loss_mask"][c_idx], thought_prefix=pref_ent_swap, reduction="none")
                            w_e = diff_ent.float()
                            ccf_terms.append((F.relu(0.45 - (nll_ent_swap - nll_c_true)) * w_e).sum() / w_e.sum().clamp_min(1.0))
                        if diff_el.any():
                            pref_el_swap = embedder(
                                c_sig_t[c_idx], batch["act_id"][c_idx], c_pol_t[c_idx],
                                sp["concept_vec"][c_idx],
                                entity_vec=ent_c, element_vec=el_roll,
                                unk_kind_ids=c_unk_t[c_idx],
                                has_entity=has_ent_c, has_element=has_el_roll,
                            )
                            nll_el_swap = lm.loss(batch["x"][c_idx], batch["loss_mask"][c_idx], thought_prefix=pref_el_swap, reduction="none")
                            w_l = diff_el.float()
                            ccf_terms.append((F.relu(0.45 - (nll_el_swap - nll_c_true)) * w_l).sum() / w_l.sum().clamp_min(1.0))
                        if ccf_terms:
                            concept_cf = sum(ccf_terms) / float(len(ccf_terms))

                prov_cf = torch.zeros((), device=dev)
                if enable_mc:
                    ab_mask = ep_mask & (batch["prov_vec"][:, 2] > 0.5)
                    ab_idx = torch.nonzero(ab_mask, as_tuple=False).squeeze(-1)[:8]
                    if ab_idx.numel() > 0:
                        fake_direct_prov = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev, dtype=torch.float32).expand(ab_idx.numel(), -1)
                        fake_zero_tens = torch.zeros_like(batch["tension_vec"][ab_idx])
                        base_ab = embedder(
                            (batch["desk_sig"] if use_desk_mode else batch["state_id"])[ab_idx],
                            batch["act_id"][ab_idx],
                            (batch["desk_pol_idx"] if use_desk_mode else batch["pol_idx"])[ab_idx],
                            sp["concept_vec"][ab_idx],
                            entity_vec=ent_vec[ab_idx],
                            element_vec=el_vec[ab_idx],
                            unk_kind_ids=(batch["desk_unk_kind"] if use_desk_mode else batch["unk_kind_ids"])[ab_idx],
                            has_entity=has_ent[ab_idx],
                            has_element=has_el[ab_idx],
                        )
                        cal_fake = metacog.calibration_vector_batch(fake_zero_tens, fake_direct_prov).to(base_ab.dtype)
                        pref_fake = base_ab.clone()
                        pref_fake[:, :min(2, pref_fake.size(1)), :] += cal_fake
                        nll_ab_true = lm.loss(batch["x"][ab_idx], batch["loss_mask"][ab_idx], thought_prefix=prefix_in[ab_idx], reduction="none")
                        nll_ab_fake = lm.loss(batch["x"][ab_idx], batch["loss_mask"][ab_idx], thought_prefix=pref_fake, reduction="none")
                        prov_cf = F.relu(0.30 - (nll_ab_fake - nll_ab_true)).mean()

                loss = (lm_loss + 0.02 * mdl_loss + 0.25 * ws_align + args.cf_weight * cf_loss + args.concept_cf_weight * concept_cf + 0.35 * prov_cf) / float(args.grad_accum)
            if use_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            lm_v += float(lm_loss.item()) / float(args.grad_accum)
            ws_v += float(ws_align.item()) / float(args.grad_accum)
            cf_v += float(cf_loss.item()) / float(args.grad_accum)
            ccf_v += float(concept_cf.item()) / float(args.grad_accum)

        if use_fp16:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        if step in (1, 10) and step % args.eval_every != 0:
            print(
                f"[stage4] step {step}/{args.steps} lm={lm_v:.3f} ws={ws_v:.3f} cf={cf_v:.3f} ccf={ccf_v:.3f} "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            metrics = eval_stage4()
            row = {"step": step, "train_lm": round(lm_v, 4), "train_ws": round(ws_v, 4), "train_cf": round(cf_v, 4), "train_ccf": round(ccf_v, 4), **metrics}
            log.append(row)
            print(
                f"[stage4] step {step}/{args.steps} lm={row['train_lm']:.3f} ws={row['train_ws']:.3f} cf={row['train_cf']:.3f} ccf={row['train_ccf']:.3f} "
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
                    torch.save(metacog.state_dict(), out / "metacog.pt")

    if not (out / "model.pt").exists():
        torch.save(lm.state_dict(), out / "model.pt")
        torch.save(embedder.state_dict(), out / "embedder.pt")
        torch.save(projector.state_dict(), out / "projector.pt")
        torch.save(metacog.state_dict(), out / "metacog.pt")

    info = {
        "mode": "stage4_dialogue",
        "desk_mode": use_desk_mode,
        "init_from": args.init_from,
        "data_dir": str(args.data_dir),
        "n_prefix": lm.n_prefix,
        "steps": args.steps,
        "freeze_lm_steps": freeze_steps,
        "cf_weight": args.cf_weight,
        "concept_cf_weight": args.concept_cf_weight,
        "factual_drop_prob": args.factual_drop_prob,
        "distractor_prob": args.distractor_prob,
        "batch": args.batch,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "mix_weights": avail_w,
        "projected_epochs": proj_epochs,
        "grad_checkpoint": bool(getattr(args, "grad_checkpoint", False)),
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "bf16": use_bf16,
        "fp16": use_fp16,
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
    ap.add_argument("--n-prefix", type=int, default=10)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--freeze-lm-steps", type=int, default=600)
    ap.add_argument("--cf-weight", type=float, default=0.20)
    ap.add_argument("--concept-cf-weight", type=float, default=0.25)
    ap.add_argument("--factual-drop-prob", type=float, default=0.65)
    ap.add_argument("--distractor-prob", type=float, default=0.30)
    ap.add_argument("--desk-mode", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--legacy-state-mode", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--head-lr-mult", type=float, default=20.0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--max-docs-per-source", type=int, default=2500)
    ap.add_argument("--mix-weights-json", default="")
    ap.add_argument("--enable-metacog", action="store_true")
    ap.add_argument("--metacog-init", default="")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    run_stage4(args)


if __name__ == "__main__":
    main()
