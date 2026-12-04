"""Stage 2B Trainer for NeuralWorkspaceExtractor & ConceptJEPA (Natural JA/EN 50:50, Principle-7 Clean).

Trains lightweight 2-layer contextual extractor (~7M params total) + ConceptJEPA over cached hidden
states of our frozen 563M ProtoMindLM (100% local GPU, 0 Colab CU, $0 API, zero manual `-1` negation labels):
1. Self-bootstrap clauses (~4,800 train / ~800 disjoint-doc dev; JA 50% : EN 50%; 45% +1 / 35% -1 / 20% Q+social)
   mined purely from natural JA/EN prose & dialogues via Stage 2A's frozen unsupervised `WorkspaceExtractor`
   using `lang_stats_v7_2.json`, plus positive causal/IS_A examples from disjoint `_is_clean_text`-filtered domains.
2. Natural contrastive polarity pairs (`contrastive_polarity_loss`) mined from opposite-polarity clauses.
3. Natural ConceptJEPA positives (same-doc entity-sharing sentences) + hard negatives (`hard_negative_margin_loss`:
   distinct IS_A taxonomic categories & opposite-polarity natural predicates).
4. Strict zero-leakage verification (`leak_hits == 0`) across all train, dev, JEPA, and audit pairs.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.concept_jepa import ConceptJEPA  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.neural_extractor import (  # noqa: E402
    N_SPAN_TAGS,
    POL_VAL_TO_IDX,
    REL_TYPE_ATTR,
    REL_TYPE_CAUSAL_POS,
    REL_TYPE_IS_A,
    NeuralWorkspaceExtractor,
    align_substrings_to_bio_tags,
)
from models.protomind_core import (  # noqa: E402
    ACT_ASK_WH,
    ACT_ASK_YN,
    ACT_ASSERT,
    ACT_SOCIAL,
    REL_IS_A,
    ConceptRegistry,
)
from models.thought_lm import ProtoMindLM  # noqa: E402
from models.unified_agent import (  # noqa: E402
    UnifiedProtoMindChat,
    UnsupervisedLanguageStats,
    WorkspaceExtractor,
    _split_sentences_keep_punct,
)
from scripts.refit_lang_stats_v72 import (  # noqa: E402
    ACTIVE_FORBIDDEN_TERMS,
    _clean_special,
    _is_clean_text,
    _load_bin_lines,
)
from scripts.train_neural_extractor import (  # noqa: E402
    DEV_DOMAINS,
    HOLDOUT_FORBIDDEN,
    TRAIN_DOMAINS,
    _build_domain_examples,
)

# Disjoint neutral semantic audit pairs (zero holdout/practice/diverse_prose overlap)
NEUTRAL_SYN_PAIRS: list[tuple[str, str]] = [
    ("冷たい海で泳ぐ", "寒冷な海洋を泳ぐ"),
    ("空を高く飛ぶ", "大空を飛翔する"),
    ("夜に活動する", "夜間に動き回る"),
    ("鋭い歯を持つ", "尖った歯が生えている"),
    ("lives in cold oceans", "inhabits icy seas"),
    ("flies high in air", "soars through sky"),
    ("active during night", "hunts in darkness"),
    ("has sharp teeth", "possesses pointed teeth"),
]

NEUTRAL_EXCL_PAIRS: list[tuple[str, str]] = [
    ("哺乳類", "爬虫類"),
    ("魚類", "鳥類"),
    ("金属", "木材"),
    ("砂漠", "深海"),
    ("草食", "肉食"),
    ("mammals", "reptiles"),
    ("birds", "fish"),
    ("metals", "wood"),
    ("desert", "ocean"),
    ("day", "night"),
]


def _check_all_clean(
    clauses: list[dict[str, Any]],
    contrast_pairs: list[tuple[str, str]],
    jepa_pos: list[tuple[str, str]],
    jepa_hn: list[tuple[str, str]],
) -> int:
    """Count forbidden holdout/practice/diverse_prose leaks across all datasets (must be 0)."""
    leaks = 0
    for ex in clauses:
        if not _is_clean_text(str(ex.get("text", ""))):
            leaks += 1
    for pairs in (contrast_pairs, jepa_pos, jepa_hn):
        for a, b in pairs:
            if not _is_clean_text(a) or not _is_clean_text(b):
                leaks += 1
    return leaks


def _load_split_corpora(
    tok: MinimalSubstitutionTokenizer,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Load natural JA & EN documents/lines and deterministically split into disjoint train vs dev."""
    data_dir = ROOT / "data_jpn_v2"
    open_dir = ROOT / "data_open_v1"

    ja_tr_docs: list[list[str]] = []
    ja_dv_docs: list[list[str]] = []
    en_tr_docs: list[list[str]] = []
    en_dv_docs: list[list[str]] = []

    # 1. Open educational prose bins (already doc-separated across train vs val files)
    from models.char_lm import DOC_SEP  # noqa: E402

    def _load_bin_docs_sep(path: Path, count: int, max_docs: int) -> list[list[str]]:
        if not path.exists():
            return []
        ids = np.fromfile(path, dtype=np.uint16, count=count).tolist()
        decoded = tok.decode(ids)
        docs_out: list[list[str]] = []
        for raw_doc in decoded.split(DOC_SEP):
            lines = [_clean_special(ln) for ln in raw_doc.splitlines()]
            lines = [ln for ln in lines if 8 <= len(ln) <= 320 and _is_clean_text(ln)]
            if lines:
                docs_out.append(lines)
                if len(docs_out) >= max_docs:
                    break
        return docs_out

    ja_tr_docs.extend(_load_bin_docs_sep(open_dir / "fw2_edu_ja_train.bin", count=2000000, max_docs=4500))
    ja_dv_docs.extend(_load_bin_docs_sep(open_dir / "fw2_edu_ja_val.bin", count=600000, max_docs=1000))
    en_tr_docs.extend(_load_bin_docs_sep(open_dir / "fw_edu_en_train.bin", count=2000000, max_docs=4500))
    en_dv_docs.extend(_load_bin_docs_sep(open_dir / "fw_edu_en_val.bin", count=600000, max_docs=1000))

    # 2. Natural JA corpus.jsonl sources (split deterministically by doc_id mod 7 == 0 -> dev)
    ja_caps = {
        "jawiki": 14000,
        "natural_topic_chat": 8000,
        "real_persona_chat": 10000,
        "nucc": 10000,
        "jmultiwoz": 6000,
    }
    ja_src_rows: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    ja_src_cnt: dict[str, int] = defaultdict(int)
    corpus_p = data_dir / "corpus.jsonl"
    if corpus_p.exists():
        tags = tuple(f'"{s}"' for s in ja_caps)
        with corpus_p.open(encoding="utf-8") as fh:
            for ln in fh:
                if all(ja_src_cnt[s] >= cap for s, cap in ja_caps.items()):
                    break
                if not any(tag in ln for tag in tags):
                    continue
                r = json.loads(ln)
                src = str(r.get("source", ""))
                cap = ja_caps.get(src)
                if cap is None or ja_src_cnt[src] >= cap:
                    continue
                txt = str(r.get("text", "")).strip()
                if not (6 <= len(txt) <= 320 and _is_clean_text(txt)):
                    continue
                did = f"{src}:{r.get('doc_id', ja_src_cnt[src])}"
                ja_src_rows[src][did].append(txt)
                ja_src_cnt[src] += 1

    for fn, src_k, lim in (
        ("natural_topic_chat_train.jsonl", "natural_topic_chat", 6000),
        ("natural_everyday_train.jsonl", "natural_everyday", 6000),
    ):
        p = data_dir / fn
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as fh:
            for ln in fh:
                if ja_src_cnt[src_k] >= lim:
                    break
                if not ln.strip():
                    continue
                r = json.loads(ln)
                txt = str(r.get("text", "")).strip()
                if not (6 <= len(txt) <= 320 and _is_clean_text(txt)):
                    continue
                did = f"{src_k}:{r.get('doc_id', ja_src_cnt[src_k])}"
                ja_src_rows[src_k][did].append(txt)
                ja_src_cnt[src_k] += 1

    for src, docs_map in ja_src_rows.items():
        dids = sorted(docs_map.keys())
        for idx, did in enumerate(dids):
            if idx % 7 == 0:
                ja_dv_docs.append(docs_map[did])
            else:
                ja_tr_docs.append(docs_map[did])

    # 3. Natural EN dialogues (`soda_en_chat_train.jsonl` + `soda_en_chat_heldout.jsonl`) in <=12-line chunks, interleaved early
    soda_tr_docs_map: dict[str, list[str]] = defaultdict(list)
    soda_dv_docs_map: dict[str, list[str]] = defaultdict(list)
    for fn, target_map in (("soda_en_chat_train.jsonl", soda_tr_docs_map), ("soda_en_chat_heldout.jsonl", soda_dv_docs_map)):
        soda_p = data_dir / fn
        if not soda_p.exists():
            continue
        with soda_p.open(encoding="utf-8") as fh:
            for idx, ln in enumerate(fh):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                txt = str(r.get("text", "")).strip()
                if not (6 <= len(txt) <= 320 and _is_clean_text(txt)):
                    continue
                did = f"soda:{fn}:{r.get('doc_id', idx)}"
                target_map[did].append(txt)

    def _chunk_docs(dmap: dict[str, list[str]], chunk_sz: int = 12) -> list[list[str]]:
        out_c: list[list[str]] = []
        for did in sorted(dmap.keys()):
            turns = dmap[did]
            for st_i in range(0, len(turns), chunk_sz):
                chunk = turns[st_i : st_i + chunk_sz]
                if chunk:
                    out_c.append(chunk)
        return out_c

    soda_tr_chunks = _chunk_docs(soda_tr_docs_map, chunk_sz=12)
    soda_dv_chunks = _chunk_docs(soda_dv_docs_map, chunk_sz=12)
    if not soda_dv_chunks and soda_tr_chunks:
        kept_tr: list[list[str]] = []
        for idx, ch in enumerate(soda_tr_chunks):
            if idx % 7 == 0:
                soda_dv_chunks.append(ch)
            else:
                kept_tr.append(ch)
        soda_tr_chunks = kept_tr

    # Put SODA dialogue chunks ahead of prose and interleave so EN question mining never starves
    fw_en_tr = list(en_tr_docs)
    en_tr_docs = []
    for i_m in range(max(len(soda_tr_chunks), len(fw_en_tr))):
        if i_m < len(soda_tr_chunks):
            en_tr_docs.append(soda_tr_chunks[i_m])
        if i_m < len(fw_en_tr):
            en_tr_docs.append(fw_en_tr[i_m])
    en_dv_docs = soda_dv_chunks + en_dv_docs

    return {
        "ja": {"train": [{"lines": d} for d in ja_tr_docs], "dev": [{"lines": d} for d in ja_dv_docs]},
        "en": {"train": [{"lines": d} for d in en_tr_docs], "dev": [{"lines": d} for d in en_dv_docs]},
    }


def _mine_from_natural_docs(
    lang: str,
    docs: list[dict[str, Any]],
    stats: UnsupervisedLanguageStats,
    tree: GrowingUnitTree,
    tok: MinimalSubstitutionTokenizer,
    *,
    n_pos: int,
    n_neg: int,
    n_q: int,
    n_soc: int,
    n_contrast: int,
    n_jepa_pos: int,
    n_jepa_hn: int,
    n_sym_pos: int = 500,
    seed: int,
    max_docs_scan: int = 3500,
) -> tuple[
    list[dict[str, Any]],
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
]:
    """Mine balanced clauses, contrastive polarity pairs, and JEPA pos/sym/HN pairs purely via `WorkspaceExtractor`."""
    rng = random.Random(seed)
    shuffled_docs = list(docs)
    rng.shuffle(shuffled_docs)

    caps: dict[Any, int] = {1: n_pos, -1: n_neg, "q": n_q, "soc": n_soc}
    got: dict[Any, int] = {1: 0, -1: 0, "q": 0, "soc": 0}
    clauses_out: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    contrast_pairs: list[tuple[str, str]] = []
    seen_contrast: set[tuple[str, str]] = set()
    jepa_pos: list[tuple[str, str]] = []
    n_hn_pred = n_jepa_hn // 2
    jepa_hn_pred: list[tuple[str, str]] = []
    seen_hn: set[tuple[str, str]] = set()

    sym_clause_el: list[tuple[str, str]] = []
    sym_extra_el: list[tuple[str, str]] = []
    sym_cross_cl: list[tuple[str, str]] = []
    seen_sym: set[tuple[str, str]] = set()
    last_cl_by_el: dict[str, str] = {}

    isa_targets: list[str] = []
    uniq_ents_pool: list[str] = []
    pos_clauses_pool: list[str] = []
    neg_clauses_pool: list[str] = []
    neg_markers = tuple(n.lower() for n in stats.neg_units if n)
    q_markers = ("?", "？") + tuple(w.lower() for w in stats.wh_units[:24] if w and len(w) >= 2) + tuple(
        q.lower() for q in stats.question_endings if q
    )

    for doc_i, doc in enumerate(shuffled_docs[:max_docs_scan], 1):
        if doc_i % 400 == 0:
            print(
                f"  [Mine-{lang}] doc={doc_i}/{min(len(shuffled_docs), max_docs_scan)} "
                f"got={got} con={len(contrast_pairs)} jp={len(jepa_pos)} sym={len(sym_clause_el) + len(sym_cross_cl)} hn_p={len(jepa_hn_pred)}",
                flush=True,
            )
        if (
            all(got[k] >= caps[k] for k in caps)
            and len(contrast_pairs) >= n_contrast
            and len(jepa_pos) >= n_jepa_pos
            and len(jepa_hn_pred) >= n_hn_pred
            and len(sym_clause_el) + len(sym_cross_cl) >= n_sym_pos
        ):
            break
        reg = ConceptRegistry()
        ext = WorkspaceExtractor(stats, tree, reg, tokenizer=tok)
        lines: list[str] = doc["lines"][:12]

        doc_pos_el: list[tuple[str, str]] = []  # (ent_surf, el_surf)
        doc_neg_el: list[tuple[str, str]] = []
        doc_sents_by_ent: dict[str, list[str]] = defaultdict(list)

        prev_turn_q = False
        prev_turn_ent = ""

        # Compute per-doc need flags (`jepa_pos` is also harvested directly from adjacent sentences below)
        need_pos = got[1] < caps[1]
        need_qsoc = (got["q"] < caps["q"]) or (got["soc"] < caps["soc"])
        need_neg = got[-1] < caps[-1]
        doc_valid_sents: list[str] = []

        for raw_ln in lines:
            for sent in _split_sentences_keep_punct(raw_ln):
                if len(sent) > 120 or not _is_clean_text(sent):
                    continue
                doc_valid_sents.append(sent)
                sub_clauses = [c.strip() for c in ext.split_clauses(sent) if 4 <= len(c.strip()) <= 75]
                if not sub_clauses:
                    if 4 <= len(sent.strip()) <= 75:
                        sub_clauses = [sent.strip()]
                    else:
                        continue

                sent_pos_cls: list[str] = []
                sent_neg_cls: list[str] = []

                for cl in sub_clauses:
                    if not _is_clean_text(cl):
                        continue
                    cl_low = cl.lower()
                    if not need_pos:
                        has_neg_m = any(nm in cl_low for nm in neg_markers) if neg_markers else True
                        has_q_m = any(qm in cl_low for qm in q_markers)
                        if (not need_qsoc or not has_q_m) and (not need_neg or not has_neg_m):
                            if len(isa_targets) >= 2 * n_jepa_hn and len(sym_clause_el) + len(sym_cross_cl) >= n_sym_pos and len(jepa_hn_pred) >= n_hn_pred:
                                continue
                    ps = ext.extract_propositions(cl, speaker_id=0, turn_id=1, doc_id="mine")
                    ent_ids = {x.entity_id for x in ps if x.entity_id is not None}
                    if not (1 <= len(ps) <= 3) or len(ent_ids) > 1:
                        continue
                    isa_ps = [x for x in ps if x.element_id == REL_IS_A and x.target_entity_id is not None]
                    other_ps = [x for x in ps if x.element_id != REL_IS_A]
                    if len(ps) == 2 and len(isa_ps) == 1 and len(other_ps) == 1:
                        p = isa_ps[0]
                    else:
                        p = ps[0]
                    act_i = int(p.speech_act)
                    if act_i == ACT_SOCIAL:
                        slot_key: Any = "soc"
                        rec_ex = {
                            "text": cl, "act": ACT_SOCIAL, "pol": 0, "rel": REL_TYPE_ATTR,
                            "ent": "", "el": "", "tgt": "", "lang": lang,
                        }
                    elif p.entity_id is not None:
                        ent_s = reg.concept_name(p.entity_id).strip()
                        if not ent_s or ent_s == "?" or ent_s.lower() not in cl.lower():
                            continue
                        doc_sents_by_ent[ent_s.lower()].append(sent)
                        if 2 <= len(ent_s) <= 24 and _is_clean_text(ent_s):
                            uniq_ents_pool.append(ent_s)
                        if act_i in (ACT_ASK_YN, ACT_ASK_WH):
                            slot_key = "q"
                        elif act_i == ACT_ASSERT and int(p.polarity) in (1, -1):
                            slot_key = int(p.polarity)
                        else:
                            continue

                        if p.element_id == REL_IS_A:
                            if p.target_entity_id is None:
                                continue
                            tgt_s = reg.concept_name(p.target_entity_id).strip()
                            if not tgt_s or tgt_s == "?" or tgt_s.lower() not in cl.lower() or tgt_s.lower() == ent_s.lower():
                                continue
                            rec_ex = {
                                "text": cl, "act": act_i, "pol": int(p.polarity), "rel": REL_TYPE_IS_A,
                                "ent": ent_s, "el": "", "tgt": tgt_s, "lang": lang,
                            }
                            if act_i == ACT_ASSERT and int(p.polarity) == 1 and 2 <= len(tgt_s) <= 28:
                                isa_targets.append(tgt_s)
                        else:
                            el_s = (p.surface_element or reg.element_surface(p.element_id) or "").strip()
                            if not el_s or el_s.lower() not in cl.lower() or len(el_s) < 2:
                                continue
                            rec_ex = {
                                "text": cl, "act": act_i, "pol": int(p.polarity), "rel": REL_TYPE_ATTR,
                                "ent": ent_s, "el": el_s, "tgt": "", "lang": lang,
                            }
                            if act_i == ACT_ASSERT:
                                if int(p.polarity) == 1:
                                    doc_pos_el.append((ent_s, el_s))
                                    sent_pos_cls.append(cl)
                                    if el_s != cl and _is_clean_text(cl) and _is_clean_text(el_s):
                                        pair_ce = (cl, el_s)
                                        if pair_ce not in seen_sym:
                                            seen_sym.add(pair_ce)
                                            if len(sym_clause_el) < (n_sym_pos // 2):
                                                sym_clause_el.append(pair_ce)
                                            else:
                                                sym_extra_el.append(pair_ce)
                                        el_key = el_s.lower()
                                        if el_key in last_cl_by_el and last_cl_by_el[el_key] != cl:
                                            pair_cc = (last_cl_by_el[el_key], cl)
                                            if pair_cc not in seen_sym and len(sym_cross_cl) < n_sym_pos:
                                                seen_sym.add(pair_cc)
                                                sym_cross_cl.append(pair_cc)
                                        last_cl_by_el[el_key] = cl
                                elif int(p.polarity) == -1:
                                    doc_neg_el.append((ent_s, el_s))
                                    sent_neg_cls.append(cl)
                    else:
                        continue

                    if cl not in seen_texts and got[slot_key] < caps[slot_key]:
                        seen_texts.add(cl)
                        clauses_out.append(rec_ex)
                        got[slot_key] += 1
                        if rec_ex["act"] == ACT_ASSERT:
                            if slot_key == 1:
                                pos_clauses_pool.append(cl)
                            elif slot_key == -1:
                                neg_clauses_pool.append(cl)

                    if prev_turn_q and prev_turn_ent and act_i == ACT_ASSERT and int(p.polarity) == -1 and len(pos_clauses_pool) > 0:
                        if len(contrast_pairs) < n_contrast:
                            # Cross-pair negative answer with a +1 assertion from pool
                            c_pos = pos_clauses_pool[-1]
                            pair = (c_pos, cl)
                            if pair not in seen_contrast:
                                seen_contrast.add(pair)
                                contrast_pairs.append(pair)
                    prev_turn_q = act_i in (ACT_ASK_YN, ACT_ASK_WH)
                    if p.entity_id is not None:
                        prev_turn_ent = reg.concept_name(p.entity_id).strip()

                # Intra-sentence contrast (`sent_pos_cls` vs `sent_neg_cls`)
                if sent_pos_cls and sent_neg_cls and len(contrast_pairs) < n_contrast:
                    pair = (sent_pos_cls[0], sent_neg_cls[0])
                    if pair not in seen_contrast:
                        seen_contrast.add(pair)
                        contrast_pairs.append(pair)

        # Document-level JEPA positive pairs (entity-sharing or adjacent coherent doc sentences)
        if len(jepa_pos) < n_jepa_pos:
            added_doc_jp = False
            for _ek, s_list in doc_sents_by_ent.items():
                if len(s_list) >= 2:
                    a, b = s_list[0], s_list[1]
                    if a != b and _is_clean_text(a) and _is_clean_text(b):
                        jepa_pos.append((a, b))
                        added_doc_jp = True
                        break
            if (not added_doc_jp) and len(doc_valid_sents) >= 2:
                a, b = doc_valid_sents[0], doc_valid_sents[1]
                if a != b and 10 <= len(a) <= 100 and 10 <= len(b) <= 100:
                    jepa_pos.append((a, b))

        # Document-level JEPA hard negative predicates (`doc_pos_el` vs `doc_neg_el`), capped at half of `n_jepa_hn`
        if doc_pos_el and doc_neg_el and len(jepa_hn_pred) < n_hn_pred:
            for e1, el1 in doc_pos_el[:3]:
                for e2, el2 in doc_neg_el[:3]:
                    if el1.lower() != el2.lower() and el1.lower() not in el2.lower() and el2.lower() not in el1.lower():
                        hp = (el1, el2)
                        if hp not in seen_hn and _is_clean_text(el1) and _is_clean_text(el2):
                            seen_hn.add(hp)
                            jepa_hn_pred.append(hp)
                            break
                if len(jepa_hn_pred) >= n_hn_pred:
                    break

    # Top up contrastive polarity pairs from balanced natural +1/-1 clause pools if needed
    rng.shuffle(pos_clauses_pool)
    rng.shuffle(neg_clauses_pool)
    for cp, cn in zip(pos_clauses_pool, neg_clauses_pool):
        if len(contrast_pairs) >= n_contrast:
            break
        pair = (cp, cn)
        if pair not in seen_contrast:
            seen_contrast.add(pair)
            contrast_pairs.append(pair)

    # Build taxonomic/entity noun hard negatives (`>= n_jepa_hn - n_hn_pred`, i.e. 50%+ of HN budget)
    n_hn_tax = n_jepa_hn - len(jepa_hn_pred)
    jepa_hn_tax: list[tuple[str, str]] = []
    uniq_isa = list(dict.fromkeys(isa_targets))
    rng.shuffle(uniq_isa)
    idx_i = 0
    while len(jepa_hn_tax) < n_hn_tax and idx_i + 1 < len(uniq_isa):
        a, b = uniq_isa[idx_i], uniq_isa[idx_i + 1]
        idx_i += 2
        al, bl = a.lower(), b.lower()
        if al != bl and al not in bl and bl not in al and _is_clean_text(a) and _is_clean_text(b):
            hp = (a, b)
            if hp not in seen_hn:
                seen_hn.add(hp)
                jepa_hn_tax.append(hp)
    if len(jepa_hn_tax) < n_hn_tax:
        uniq_ents = list(dict.fromkeys(uniq_ents_pool))
        rng.shuffle(uniq_ents)
        idx_e = 0
        while len(jepa_hn_tax) < n_hn_tax and idx_e + 1 < len(uniq_ents):
            a, b = uniq_ents[idx_e], uniq_ents[idx_e + 1]
            idx_e += 2
            al, bl = a.lower(), b.lower()
            if al != bl and al not in bl and bl not in al and _is_clean_text(a) and _is_clean_text(b):
                hp = (a, b)
                if hp not in seen_hn:
                    seen_hn.add(hp)
                    jepa_hn_tax.append(hp)

    sym_pos = list(sym_clause_el) + list(sym_cross_cl)
    if len(sym_pos) < n_sym_pos:
        sym_pos.extend(sym_extra_el[: max(0, n_sym_pos - len(sym_pos))])

    return (
        clauses_out,
        contrast_pairs[:n_contrast],
        jepa_pos[:n_jepa_pos],
        jepa_hn_pred[:n_hn_pred],
        jepa_hn_tax[:n_hn_tax],
        sym_pos[:n_sym_pos],
    )


@torch.no_grad()
def _cache_unpadded_hidden(
    texts: list[str],
    vocab: MinimalSubstitutionTokenizer,
    lm: ProtoMindLM,
    dev: torch.device,
    *,
    max_len: int = 64,
    batch_size: int = 32,
) -> tuple[list[list[int]], list[torch.Tensor]]:
    """Encode `texts` once with frozen fp32 `lm.encode_hidden` and keep compact CPU fp16 unpadded tensors."""
    pad_id = int(getattr(vocab, "stoi", {}).get("<pad>", 0))
    id_lists = [vocab.encode(t)[:max_len] or [pad_id] for t in texts]
    h_list: list[torch.Tensor] = [torch.empty(0) for _ in id_lists]
    for start in range(0, len(id_lists), batch_size):
        chunk = id_lists[start : start + batch_size]
        b_len = max(len(c) for c in chunk)
        x = torch.full((len(chunk), b_len), pad_id, dtype=torch.long, device=dev)
        for bi, ids in enumerate(chunk):
            x[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
        h = lm.encode_hidden(x).detach().to(device="cpu", dtype=torch.float16)
        for bi, ids in enumerate(chunk):
            h_list[start + bi] = h[bi, : len(ids), :].clone()
    return id_lists, h_list


def _collate_hidden_batch(
    h_items: list[torch.Tensor],
    dev: torch.device,
    *,
    lbl_spans: list[list[int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    max_l = max(int(t.size(0)) for t in h_items)
    d_model = int(h_items[0].size(1))
    bsz = len(h_items)
    hb = torch.zeros((bsz, max_l, d_model), dtype=torch.float32)
    mb = torch.zeros((bsz, max_l), dtype=torch.bool)
    sb = torch.full((bsz, max_l), -100, dtype=torch.long) if lbl_spans is not None else None
    for bi, ht in enumerate(h_items):
        ln = int(ht.size(0))
        hb[bi, :ln, :] = ht.float()
        mb[bi, :ln] = True
        if sb is not None and lbl_spans is not None:
            tags = lbl_spans[bi][:ln]
            sb[bi, : len(tags)] = torch.tensor(tags, dtype=torch.long)
    return hb.to(dev), mb.to(dev), (sb.to(dev) if sb is not None else None)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2B: Train 2-layer Viterbi NeuralWorkspaceExtractor + hard-negative ConceptJEPA.")
    ap.add_argument("--init-from", default="runs/stage8_pm_v7_2_s2a")
    ap.add_argument("--out", default="runs/stage8_pm_v7_2_s2b")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--hidden-dim", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--d-jepa", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_dir = ROOT / args.init_from
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: CPU-only natural mining BEFORE loading 563M LM (minimizes peak RAM)
    tok = MinimalSubstitutionTokenizer.load(init_dir / "dynamic_unit_tokenizer.json")
    stats = UnsupervisedLanguageStats.load(init_dir / "lang_stats.json")
    tree = GrowingUnitTree.load(init_dir / "branching_tree.json") if (init_dir / "branching_tree.json").exists() else GrowingUnitTree()

    corpora = _load_split_corpora(tok)
    print(
        f"[Stage2B] loaded split docs: JA(tr={len(corpora['ja']['train'])}, dv={len(corpora['ja']['dev'])}), "
        f"EN(tr={len(corpora['en']['train'])}, dv={len(corpora['en']['dev'])})",
        flush=True,
    )

    ja_tr_ex, ja_tr_con, ja_tr_jp, ja_tr_hn_p, ja_tr_hn_t, ja_tr_sym = _mine_from_natural_docs(
        "ja", corpora["ja"]["train"], stats, tree, tok,
        n_pos=960, n_neg=840, n_q=480, n_soc=120, n_contrast=200, n_jepa_pos=750, n_jepa_hn=600, n_sym_pos=500, seed=args.seed, max_docs_scan=5000,
    )
    en_tr_ex, en_tr_con, en_tr_jp, en_tr_hn_p, en_tr_hn_t, en_tr_sym = _mine_from_natural_docs(
        "en", corpora["en"]["train"], stats, tree, tok,
        n_pos=960, n_neg=840, n_q=480, n_soc=120, n_contrast=200, n_jepa_pos=750, n_jepa_hn=600, n_sym_pos=500, seed=args.seed + 1, max_docs_scan=6500,
    )
    ja_dv_ex, ja_dv_con, ja_dv_jp, ja_dv_hn_p, ja_dv_hn_t, ja_dv_sym = _mine_from_natural_docs(
        "ja", corpora["ja"]["dev"], stats, tree, tok,
        n_pos=160, n_neg=140, n_q=80, n_soc=20, n_contrast=40, n_jepa_pos=125, n_jepa_hn=100, n_sym_pos=80, seed=args.seed + 2,
    )
    en_dv_ex, en_dv_con, en_dv_jp, en_dv_hn_p, en_dv_hn_t, en_dv_sym = _mine_from_natural_docs(
        "en", corpora["en"]["dev"], stats, tree, tok,
        n_pos=160, n_neg=140, n_q=80, n_soc=20, n_contrast=40, n_jepa_pos=125, n_jepa_hn=100, n_sym_pos=80, seed=args.seed + 3,
    )
    del corpora
    gc.collect()

    # Add filtered positive-only causal (3x upsampled in train) & question syntax from clean domains (zero -1 labels)
    clean_tr_doms = [d for d in TRAIN_DOMAINS if _is_clean_text(" ".join(str(v) for v in d.values()))]
    clean_dv_doms = [d for d in DEV_DOMAINS if _is_clean_text(" ".join(str(v) for v in d.values()))]
    dom_tr_raw, dom_tr_jp = _build_domain_examples(clean_tr_doms)
    dom_dv_raw, dom_dv_jp = _build_domain_examples(clean_dv_doms)
    causal_tr_cnt = 0
    for ex in dom_tr_raw:
        if not _is_clean_text(ex["text"]):
            continue
        is_ja_d = ("。" in ex["text"]) or ("？" in ex["text"])
        if ex["rel"] == REL_TYPE_CAUSAL_POS:
            for _rep_i in range(3):
                ex_c = dict(ex)
                ex_c["lang"] = "ja" if is_ja_d else "en"
                (ja_tr_ex if ex_c["lang"] == "ja" else en_tr_ex).append(ex_c)
                causal_tr_cnt += 1
        elif ex["act"] in (ACT_ASK_YN, ACT_ASK_WH):
            ex_c = dict(ex)
            ex_c["lang"] = "ja" if is_ja_d else "en"
            (ja_tr_ex if ex_c["lang"] == "ja" else en_tr_ex).append(ex_c)
    for ex in dom_dv_raw:
        if not _is_clean_text(ex["text"]):
            continue
        is_ja_d = ("。" in ex["text"]) or ("？" in ex["text"])
        if ex["rel"] == REL_TYPE_CAUSAL_POS or ex["act"] in (ACT_ASK_YN, ACT_ASK_WH):
            ex_c = dict(ex)
            ex_c["lang"] = "ja" if is_ja_d else "en"
            (ja_dv_ex if ex_c["lang"] == "ja" else en_dv_ex).append(ex_c)

    train_ex = ja_tr_ex + en_tr_ex
    dev_ex = ja_dv_ex + en_dv_ex
    contrast_tr = ja_tr_con + en_tr_con
    contrast_dv = ja_dv_con + en_dv_con
    jepa_pos_tr = ja_tr_jp + en_tr_jp
    jepa_pos_dv = ja_dv_jp + en_dv_jp
    sym_pos_tr = ja_tr_sym + en_tr_sym + [p for p in dom_tr_jp if _is_clean_text(p[0]) and _is_clean_text(p[1])]
    sym_pos_dv = ja_dv_sym + en_dv_sym + [p for p in dom_dv_jp if _is_clean_text(p[0]) and _is_clean_text(p[1])]
    jepa_hn_pred_tr = len(ja_tr_hn_p) + len(en_tr_hn_p)
    jepa_hn_tax_tr = len(ja_tr_hn_t) + len(en_tr_hn_t)
    jepa_hn_tr = ja_tr_hn_p + ja_tr_hn_t + en_tr_hn_p + en_tr_hn_t
    jepa_hn_dv = ja_dv_hn_p + ja_dv_hn_t + en_dv_hn_p + en_dv_hn_t

    # Explicit Principle 7 & balanced bucket assertions
    assert all(int(e["pol"]) != -1 or e.get("rel") != REL_TYPE_CAUSAL_POS for e in train_ex)
    ja_neg_cnt = sum(1 for e in ja_tr_ex if int(e["pol"]) == -1)
    en_neg_cnt = sum(1 for e in en_tr_ex if int(e["pol"]) == -1)
    ja_q_cnt = sum(1 for e in ja_tr_ex if int(e["act"]) in (ACT_ASK_YN, ACT_ASK_WH))
    en_q_cnt = sum(1 for e in en_tr_ex if int(e["act"]) in (ACT_ASK_YN, ACT_ASK_WH))
    assert ja_neg_cnt >= 500 and en_neg_cnt >= 500, f"Insufficient negative buckets: JA={ja_neg_cnt}, EN={en_neg_cnt}"
    assert ja_q_cnt >= 300 and en_q_cnt >= 300, f"Insufficient question buckets: JA={ja_q_cnt}, EN={en_q_cnt}"

    leak_hits = _check_all_clean(
        train_ex + dev_ex,
        contrast_tr + contrast_dv,
        jepa_pos_tr + jepa_pos_dv + sym_pos_tr + sym_pos_dv,
        jepa_hn_tr + jepa_hn_dv,
    )
    assert leak_hits == 0, f"Forbidden holdout/practice/diverse domain leakage: {leak_hits}"
    for a, b in NEUTRAL_SYN_PAIRS + NEUTRAL_EXCL_PAIRS:
        assert _is_clean_text(a) and _is_clean_text(b), f"Audit pair leaked forbidden term: {(a, b)}"

    print(
        f"[Stage2B-Data] train={len(train_ex)} (JA={len(ja_tr_ex)} neg={ja_neg_cnt} q={ja_q_cnt}, EN={len(en_tr_ex)} neg={en_neg_cnt} q={en_q_cnt}, causal={causal_tr_cnt}), "
        f"dev={len(dev_ex)} (JA={len(ja_dv_ex)}, EN={len(en_dv_ex)}), contrast=({len(contrast_tr)}, {len(contrast_dv)}), "
        f"jepa_pos=({len(jepa_pos_tr)}, {len(jepa_pos_dv)}), sym_pos=({len(sym_pos_tr)}, {len(sym_pos_dv)}), "
        f"jepa_hn=({len(jepa_hn_tr)} pred={jepa_hn_pred_tr} tax={jepa_hn_tax_tr}, {len(jepa_hn_dv)}), leak_hits={leak_hits}",
        flush=True,
    )

    # Phase 2: Encode unique texts once using frozen 563M LM (fp32 on CUDA, compact CPU fp16 cache)
    agent = UnifiedProtoMindChat.load(init_dir, device=dev)
    d_model = int(agent.lm.d_model)
    unique_texts = list(
        dict.fromkeys(
            [e["text"] for e in (train_ex + dev_ex)]
            + [
                t
                for pair in (
                    contrast_tr + contrast_dv + jepa_pos_tr + jepa_pos_dv
                    + sym_pos_tr + sym_pos_dv + jepa_hn_tr + jepa_hn_dv
                    + NEUTRAL_SYN_PAIRS + NEUTRAL_EXCL_PAIRS
                )
                for t in pair
            ]
        )
    )
    print(f"[Stage2B] encoding {len(unique_texts):,} unique sequences with frozen LM...", flush=True)
    u_ids, u_h = _cache_unpadded_hidden(unique_texts, tok, agent.lm, dev, max_len=64, batch_size=32)
    text_to_idx = {t: idx for idx, t in enumerate(unique_texts)}

    for item in init_dir.iterdir():
        if item.name in ("neural_extractor.pt", "neural_extractor_config.json", "concept_jepa.pt", "concept_jepa_config.json"):
            continue
        dst = out_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    del agent
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    def _prep_clause_tensors(exs: list[dict[str, Any]]) -> dict[str, Any]:
        idxs = [text_to_idx[e["text"]] for e in exs]
        spans = [
            align_substrings_to_bio_tags(u_ids[ti], tok, e["text"], ent_text=e["ent"], el_text=e["el"], tgt_text=e["tgt"])
            for ti, e in zip(idxs, exs)
        ]
        return {
            "tidx": idxs,
            "act": torch.tensor([int(e["act"]) for e in exs], dtype=torch.long),
            "pol": torch.tensor([POL_VAL_TO_IDX.get(int(e["pol"]), 1) for e in exs], dtype=torch.long),
            "rel": torch.tensor([int(e["rel"]) for e in exs], dtype=torch.long),
            "spans": spans,
            "is_ja": torch.tensor([e["lang"] == "ja" for e in exs], dtype=torch.bool),
        }

    tr_data = _prep_clause_tensors(train_ex)
    dv_data = _prep_clause_tensors(dev_ex)
    con_tr_idx = [(text_to_idx[a], text_to_idx[b]) for a, b in contrast_tr]
    con_dv_idx = [(text_to_idx[a], text_to_idx[b]) for a, b in contrast_dv]
    jp_tr_idx = [(text_to_idx[a], text_to_idx[b]) for a, b in jepa_pos_tr]
    jp_dv_idx = [(text_to_idx[a], text_to_idx[b]) for a, b in jepa_pos_dv]
    sp_tr_idx = [(text_to_idx[a], text_to_idx[b]) for a, b in sym_pos_tr]
    sp_dv_idx = [(text_to_idx[a], text_to_idx[b]) for a, b in sym_pos_dv]
    hn_tr_idx = [(text_to_idx[a], text_to_idx[b]) for a, b in jepa_hn_tr]
    hn_dv_idx = [(text_to_idx[a], text_to_idx[b]) for a, b in jepa_hn_dv]

    # Phase 3: Train 2-layer NeuralWorkspaceExtractor + hard-negative ConceptJEPA
    extractor = NeuralWorkspaceExtractor(
        d_model=d_model, hidden_dim=args.hidden_dim, d_jepa=args.d_jepa, n_layers=args.n_layers
    ).to(dev)
    jepa = ConceptJEPA(d_model=d_model, d_jepa=args.d_jepa).to(dev)
    opt = torch.optim.AdamW(
        list(extractor.parameters()) + [p for p in jepa.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    N_tr = len(train_ex)
    best_score = -1.0
    best_ne_state: dict[str, torch.Tensor] | None = None
    best_cj_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] = {}

    for ep in range(1, args.epochs + 1):
        extractor.train()
        jepa.train()
        perm = torch.randperm(N_tr).tolist()
        c_perm = torch.randperm(max(1, len(con_tr_idx))).tolist()
        jp_perm = torch.randperm(max(1, len(jp_tr_idx))).tolist()
        sp_perm = torch.randperm(max(1, len(sp_tr_idx))).tolist()
        hn_perm = torch.randperm(max(1, len(hn_tr_idx))).tolist()
        tot_loss = 0.0
        n_steps = 0

        for step_i, start in enumerate(range(0, N_tr, args.batch_size)):
            b_idx = perm[start : start + args.batch_size]
            hb, mb, yb_span = _collate_hidden_batch(
                [u_h[tr_data["tidx"][i]] for i in b_idx],
                dev,
                lbl_spans=[tr_data["spans"][i] for i in b_idx],
            )
            assert yb_span is not None
            b_t = torch.tensor(b_idx, dtype=torch.long)
            yb_act = tr_data["act"][b_t].to(dev)
            yb_pol = tr_data["pol"][b_t].to(dev)
            yb_rel = tr_data["rel"][b_t].to(dev)

            out = extractor(hb, mb)
            l_act = F.cross_entropy(out["act_logits"], yb_act)
            l_pol = F.cross_entropy(out["pol_logits"], yb_pol)
            l_rel = F.cross_entropy(out["rel_logits"], yb_rel)
            l_span = F.cross_entropy(out["span_logits"].view(-1, N_SPAN_TAGS), yb_span.view(-1), ignore_index=-100)
            l_cf, _ = NeuralWorkspaceExtractor.counterfactual_flip_loss(out, yb_pol)
            with torch.no_grad():
                tgt_lat = jepa.encode_target(hb, mb)
            l_recon = (1.0 - (out["recon_latent"] * tgt_lat).sum(dim=-1)).mean()

            # Contrastive polarity pairs batch
            c_bsz = min(24, len(con_tr_idx))
            c_off = (step_i * c_bsz) % max(1, len(con_tr_idx))
            c_sel = [con_tr_idx[c_perm[(c_off + k) % len(con_tr_idx)]] for k in range(c_bsz)]
            hc_p, mc_p, _ = _collate_hidden_batch([u_h[a] for a, _ in c_sel], dev)
            hc_n, mc_n, _ = _collate_hidden_batch([u_h[b] for _, b in c_sel], dev)
            l_con = NeuralWorkspaceExtractor.contrastive_polarity_loss(
                extractor(hc_p, mc_p)["pol_logits"],
                extractor(hc_n, mc_n)["pol_logits"],
                margin=0.5,
            )

            # JEPA positive, symmetric online alignment, & hard-negative batches
            jp_bsz = min(32, len(jp_tr_idx))
            jp_off = (step_i * jp_bsz) % max(1, len(jp_tr_idx))
            jp_sel = [jp_tr_idx[jp_perm[(jp_off + k) % len(jp_tr_idx)]] for k in range(jp_bsz)]
            hja, mja, _ = _collate_hidden_batch([u_h[a] for a, _ in jp_sel], dev)
            hjb, mjb, _ = _collate_hidden_batch([u_h[b] for _, b in jp_sel], dev)
            l_jepa, _ = jepa.jepa_loss(hja, mja, hjb, mjb)

            sp_bsz = min(32, len(sp_tr_idx))
            sp_off = (step_i * sp_bsz) % max(1, len(sp_tr_idx))
            sp_sel = [sp_tr_idx[sp_perm[(sp_off + k) % len(sp_tr_idx)]] for k in range(sp_bsz)]
            hsa, msa, _ = _collate_hidden_batch([u_h[a] for a, _ in sp_sel], dev)
            hsb, msb, _ = _collate_hidden_batch([u_h[b] for _, b in sp_sel], dev)
            l_sym_pos, _ = jepa.symmetric_contrastive_loss(hsa, msa, hsb, msb)

            hn_bsz = min(32, len(hn_tr_idx))
            hn_off = (step_i * hn_bsz) % max(1, len(hn_tr_idx))
            hn_sel = [hn_tr_idx[hn_perm[(hn_off + k) % len(hn_tr_idx)]] for k in range(hn_bsz)]
            hna, mna, _ = _collate_hidden_batch([u_h[a] for a, _ in hn_sel], dev)
            hnb, mnb, _ = _collate_hidden_batch([u_h[b] for _, b in hn_sel], dev)
            l_hn, _ = jepa.hard_negative_margin_loss(hna, mna, hnb, mnb, margin=0.40)

            loss = (
                l_act + 1.5 * l_pol + 1.5 * l_rel + 2.0 * l_span
                + 0.6 * l_cf + 0.5 * l_con + 0.4 * l_recon
                + 0.30 * l_jepa + 0.55 * l_sym_pos + 0.45 * l_hn
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(extractor.parameters()) + [p for p in jepa.parameters() if p.requires_grad], 1.0)
            opt.step()
            jepa.update_ema(0.99)
            tot_loss += float(loss.item())
            n_steps += 1
        sched.step()

        # Disjoint-document dev evaluation
        extractor.eval()
        jepa.eval()
        with torch.no_grad():
            act_preds: list[torch.Tensor] = []
            pol_preds: list[torch.Tensor] = []
            rel_preds: list[torch.Tensor] = []
            span_ok = 0
            span_tot = 0
            cf_ok = 0
            cf_tot = 0
            for d_s in range(0, len(dev_ex), 64):
                d_sub = list(range(d_s, min(len(dev_ex), d_s + 64)))
                dh, dm, ds = _collate_hidden_batch(
                    [u_h[dv_data["tidx"][i]] for i in d_sub],
                    dev,
                    lbl_spans=[dv_data["spans"][i] for i in d_sub],
                )
                assert ds is not None
                dout = extractor(dh, dm)
                act_preds.append(dout["act_logits"].argmax(-1).cpu())
                pol_preds.append(dout["pol_logits"].argmax(-1).cpu())
                rel_preds.append(dout["rel_logits"].argmax(-1).cpu())
                smask = ds != -100
                span_ok += int((dout["span_logits"].argmax(-1)[smask] == ds[smask]).sum().item())
                span_tot += int(smask.sum().item())
                bt = torch.tensor(d_sub, dtype=torch.long)
                yp = dv_data["pol"][bt].to(dev)
                non_neut = yp != 1
                if bool(non_neut.any().item()):
                    flipped = 2 - yp[non_neut]
                    cf_ok += int((dout["cf_pol_logits_flipped"][non_neut].argmax(-1) == flipped).sum().item())
                    cf_tot += int(non_neut.sum().item())

            p_act = torch.cat(act_preds)
            p_pol = torch.cat(pol_preds)
            p_rel = torch.cat(rel_preds)
            ja_m = dv_data["is_ja"]
            en_m = ~ja_m
            d_act = float((p_act == dv_data["act"]).float().mean().item())
            d_pol = float((p_pol == dv_data["pol"]).float().mean().item())
            d_pol_ja = float((p_pol[ja_m] == dv_data["pol"][ja_m]).float().mean().item())
            d_pol_en = float((p_pol[en_m] == dv_data["pol"][en_m]).float().mean().item())
            d_rel = float((p_rel == dv_data["rel"]).float().mean().item())
            d_span = span_ok / max(1, span_tot)
            cf_rate = cf_ok / max(1, cf_tot)

            hjda, mjda, _ = _collate_hidden_batch([u_h[a] for a, _ in jp_dv_idx[:128]], dev)
            hjdb, mjdb, _ = _collate_hidden_batch([u_h[b] for _, b in jp_dv_idx[:128]], dev)
            _, j_m = jepa.jepa_loss(hjda, mjda, hjdb, mjdb)
            hsda, msda, _ = _collate_hidden_batch([u_h[a] for a, _ in sp_dv_idx[:128]], dev)
            hsdb, msdb, _ = _collate_hidden_batch([u_h[b] for _, b in sp_dv_idx[:128]], dev)
            _, sym_dv_m = jepa.symmetric_contrastive_loss(hsda, msda, hsdb, msdb)
            hnda, mnda, _ = _collate_hidden_batch([u_h[a] for a, _ in hn_dv_idx[:128]], dev)
            hndb, mndb, _ = _collate_hidden_batch([u_h[b] for _, b in hn_dv_idx[:128]], dev)
            _, hn_m = jepa.hard_negative_margin_loss(hnda, mnda, hndb, mndb, margin=0.40)

            # Audit neutral unseen synonym vs exclusive cosine separation (blind audit only, never used in comp)
            s_a, s_ma, _ = _collate_hidden_batch([u_h[text_to_idx[a]] for a, _ in NEUTRAL_SYN_PAIRS], dev)
            s_b, s_mb, _ = _collate_hidden_batch([u_h[text_to_idx[b]] for _, b in NEUTRAL_SYN_PAIRS], dev)
            syn_cos = float((jepa.encode_online(s_a, s_ma) * jepa.encode_online(s_b, s_mb)).sum(dim=-1).mean().item())
            e_a, e_ma, _ = _collate_hidden_batch([u_h[text_to_idx[a]] for a, _ in NEUTRAL_EXCL_PAIRS], dev)
            e_b, e_mb, _ = _collate_hidden_batch([u_h[text_to_idx[b]] for _, b in NEUTRAL_EXCL_PAIRS], dev)
            excl_cos_t = (jepa.encode_online(e_a, e_ma) * jepa.encode_online(e_b, e_mb)).sum(dim=-1)
            excl_cos = float(excl_cos_t.mean().item())
            excl_fpr_085 = float((excl_cos_t > 0.85).float().mean().item())

            jepa_dev_sep = max(0.0, min(1.0, sym_dv_m["sym_pos_cos"] - hn_m["hn_mean_cos"])) * (1.0 - hn_m["hn_viol_rate"])
            comp = 0.20 * d_act + 0.25 * min(d_pol_ja, d_pol_en) + 0.18 * d_rel + 0.20 * d_span + 0.17 * jepa_dev_sep
            if comp > best_score:
                best_score = comp
                best_ne_state = {k: v.detach().cpu().clone() for k, v in extractor.state_dict().items()}
                best_cj_state = {k: v.detach().cpu().clone() for k, v in jepa.state_dict().items()}
                best_metrics = {
                    "epoch": ep,
                    "dev_act_acc": round(d_act, 4),
                    "dev_pol_acc": round(d_pol, 4),
                    "dev_pol_acc_ja": round(d_pol_ja, 4),
                    "dev_pol_acc_en": round(d_pol_en, 4),
                    "dev_rel_acc": round(d_rel, 4),
                    "dev_span_tok_acc": round(d_span, 4),
                    "counterfactual_pol_flip_rate": round(cf_rate, 4),
                    "jepa_dev_top1": round(j_m["jepa_top1"], 4),
                    "jepa_dev_sym_pos_cos": round(sym_dv_m["sym_pos_cos"], 4),
                    "jepa_dev_hn_mean_cos": round(hn_m["hn_mean_cos"], 4),
                    "jepa_dev_hn_viol_rate": round(hn_m["hn_viol_rate"], 4),
                    "unseen_syn_cos": round(syn_cos, 4),
                    "unseen_excl_cos": round(excl_cos, 4),
                    "exclusive_unseen_fpr_at_085": round(excl_fpr_085, 4),
                }
        if ep in (1, 5, 10, 15, 20, 25, args.epochs):
            print(
                f"[Stage2B] ep={ep}/{args.epochs} loss={tot_loss / max(1, n_steps):.4f} "
                f"dev(act={d_act:.3f}, pol_ja={d_pol_ja:.3f}, pol_en={d_pol_en:.3f}, rel={d_rel:.3f}, "
                f"span={d_span:.3f}, dev_sym={sym_dv_m['sym_pos_cos']:.3f}, hn_viol={hn_m['hn_viol_rate']:.3f} | "
                f"audit_syn={syn_cos:.3f}, audit_excl={excl_cos:.3f}, fpr85={excl_fpr_085:.3f})",
                flush=True,
            )

    assert best_ne_state is not None and best_cj_state is not None
    torch.save(best_ne_state, out_dir / "neural_extractor.pt")
    (out_dir / "neural_extractor_config.json").write_text(json.dumps(extractor.config(), indent=1), encoding="utf-8")
    torch.save(best_cj_state, out_dir / "concept_jepa.pt")
    (out_dir / "concept_jepa_config.json").write_text(json.dumps(jepa.config(), indent=1), encoding="utf-8")

    metrics_out = {
        "stage": "v7.2_stage2b_natural_neural_jepa",
        "principle7_no_manual_negation_labels": True,
        "init_from": str(args.init_from),
        "out_dir": str(args.out),
        "leak_hits": leak_hits,
        "forbidden_term_count": len(ACTIVE_FORBIDDEN_TERMS),
        "train_counts": {
            "total": len(train_ex),
            "ja": len(ja_tr_ex),
            "en": len(en_tr_ex),
            "ja_neg": ja_neg_cnt,
            "en_neg": en_neg_cnt,
            "ja_q": ja_q_cnt,
            "en_q": en_q_cnt,
            "causal_tr": causal_tr_cnt,
            "contrast_pairs": len(contrast_tr),
            "jepa_pos": len(jepa_pos_tr),
            "jepa_sym_pos": len(sym_pos_tr),
            "jepa_hn": len(jepa_hn_tr),
            "jepa_hn_pred": jepa_hn_pred_tr,
            "jepa_hn_tax": jepa_hn_tax_tr,
        },
        "dev_counts": {
            "total": len(dev_ex),
            "ja": len(ja_dv_ex),
            "en": len(en_dv_ex),
            "contrast_pairs": len(contrast_dv),
            "jepa_pos": len(jepa_pos_dv),
            "jepa_sym_pos": len(sym_pos_dv),
            "jepa_hn": len(jepa_hn_dv),
        },
        "best_dev_metrics": best_metrics,
        "unified_agent_isascii": (ROOT / "models" / "unified_agent.py").read_text(encoding="utf-8").count("isascii()"),
        "protomind_core_isascii": (ROOT / "models" / "protomind_core.py").read_text(encoding="utf-8").count("isascii()"),
        "sec": round(time.time() - t0, 1),
    }
    (out_dir / "stage2b_train_metrics.json").write_text(
        json.dumps(metrics_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("DONE Stage 2B Training:", json.dumps(metrics_out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
