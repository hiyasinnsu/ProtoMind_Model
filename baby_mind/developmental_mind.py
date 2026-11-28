"""Self-Organizing Developmental Cognitive Mind (`baby_mind/developmental_mind.py`).

Unifies all 5 Phase 12 layers starting strictly from zero words, zero constructions, zero concepts,
zero blocks, and zero events with bidirectional top-down meaning/syntax feedback:
  1. `StatisticalSegmenter`  <-- top-down experiential IG & syntax slot/anchor feedback --
  2. `GrammarInducer`        ----------------------------------------------------------+
  3. `PartitionLattice`
  4. `DynamicLexicon`
  5. `UnifiedMemory`

Output is strictly generated from learned vocabulary/constructions and the 3 innate pre-linguistic
symbols `{..., ？, ×}` (§2.2.1), with Expected Information Gain (EIG) active questioning ONLY
when genuine candidate ambiguity exists, and full `save_brain` / `load_brain` JSON persistence.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable

from baby_mind.dynamic_lexicon import DynamicLexicon, LexiconConfig
from baby_mind.grammar import GrammarInducer, ParseMatch
from baby_mind.opposition_learner import OppositionLearner
from baby_mind.partition_lattice import LatticeConfig, PartitionLattice
from baby_mind.segmentation import SegmenterConfig, StatisticalSegmenter
from baby_mind.unified_memory import SituationEvent, UnifiedMemory, UnifiedMemoryConfig


@dataclass
class BabyMindConfig:
    segmenter: SegmenterConfig | None = None
    lattice: LatticeConfig | None = None
    lexicon: LexiconConfig | None = None
    memory: UnifiedMemoryConfig | None = None
    k_neighbors: int = 25
    max_slots: int = 4


@dataclass
class HearingTurnResult:
    turn: int
    tokens: list[str]
    parse: ParseMatch
    polarity: int
    contradictions: list[SituationEvent]
    eig_question: tuple[int, float, list[str]] | None
    utterance: str


class BabyMind:
    """Zero-domain-knowledge developmental cognitive agent with unified bidirectional grounding."""

    def __init__(self, config: BabyMindConfig | None = None) -> None:
        self.cfg = config if config is not None else BabyMindConfig()
        self.turn_count: int = 0
        self.segmenter = StatisticalSegmenter(config=self.cfg.segmenter)
        self.grammar = GrammarInducer(k_neighbors=self.cfg.k_neighbors, max_slots=self.cfg.max_slots)
        self.lattice = PartitionLattice(config=self.cfg.lattice)
        self.lexicon = DynamicLexicon(lattice=self.lattice, config=self.cfg.lexicon)
        self.memory = UnifiedMemory(lattice=self.lattice, lexicon=self.lexicon, config=self.cfg.memory)
        # Text-only opposition learner (2026-11-26): sentence polarity is never given from outside.
        self.opposition = OppositionLearner()
        self.memory.opposition = self.opposition

    def _rebuild_opposition_from_memory(self) -> None:
        """Rebuild the opposition learner by replaying stored utterances, then re-derive event polarity."""
        self.opposition = OppositionLearner()
        self.memory.opposition = self.opposition
        for ev in self.memory.events:
            self.opposition.observe(ev.raw_tokens)
        for ev in self.memory.events:
            ev.polarity = self.opposition.polarity(ev.raw_tokens)

    def select_eig_block(self, candidate_cids: Iterable[str]) -> tuple[int, float, list[str]] | None:
        """Select stable lattice block maximizing Expected Information Gain H(C) - E[H(C|block)]."""
        cids = [c for c in candidate_cids if c in self.lattice.concepts]
        if len(cids) < 2 or self.lattice.num_blocks() == 0:
            return None
        n = len(cids)
        h_prior = math.log2(n)
        best_bid = -1
        best_eig = 0.0
        for bid, elems in sorted(self.lattice.blocks.items()):
            pos_c = 0
            neg_c = 0
            unk_c = 0
            for c in cids:
                st = self.lattice._block_concept_state(elems, c)
                if st == 1:
                    pos_c += 1
                elif st == -1:
                    neg_c += 1
                else:
                    unk_c += 1
            if pos_c == 0 or neg_c == 0:
                continue
            cond_h = 0.0
            for cnt in (pos_c, neg_c, unk_c):
                if cnt > 0:
                    cond_h += (cnt / n) * math.log2(cnt)
            eig = h_prior - cond_h
            if eig > best_eig:
                best_eig = eig
                best_bid = bid
        if best_bid < 0 or best_eig <= 0.0:
            return None
        return best_bid, best_eig, sorted(self.lattice.blocks[best_bid])

    def _select_focus_token(self, tokens: list[str], parse: ParseMatch) -> str | None:
        """Select autonomous non-boundary focus token across utterance tokens and parsed slots."""
        seen: set[str] = set()
        pool: list[str] = []
        core_set = set(parse.core_tokens)
        for tk in tokens:
            if tk and tk not in seen:
                seen.add(tk)
                pool.append(tk)
        if not pool:
            return None
        best_tok: str | None = None
        best_score = -1e9
        for idx, tk in enumerate(pool):
            is_bound = self.segmenter._is_productive_boundary_char(tk)
            g_exp, g_syn = self.segmenter.meaning_scores(tk)
            in_lex = 1.0 if tk in self.lexicon.surface_to_concepts else 0.0
            in_words = 0.8 if tk in self.segmenter.words else 0.0
            in_core = 0.3 if tk in core_set else 0.0
            # Prefer grounded autonomous content tokens over boundary chars and ungrounded tails
            sc = (
                (2.0 * in_lex)
                + in_words
                + in_core
                + (1.5 * g_exp)
                + (0.3 * g_syn)
                + (0.4 if len(tk) >= 2 else 0.0)
                - (3.0 if is_bound else 0.0)
                - (0.05 * idx)
            )
            if sc > best_score:
                best_score = sc
                best_tok = tk
        return best_tok

    def _compose_developmental_output(
        self,
        *,
        tokens: list[str],
        parse: ParseMatch,
        contradictions: list[SituationEvent],
        candidate_cids: list[str],
    ) -> tuple[str, tuple[int, float, list[str]] | None]:
        """Express state solely using learned words/constructions and innate symbols {..., ？, ×}."""
        learned_vocab = self.segmenter.words | set(self.lexicon.surface_to_concepts.keys())
        known_toks = [tk for tk in (parse.core_tokens or tokens) if tk in learned_vocab]

        if contradictions:
            return ("× " + " ".join(known_toks[:3])).strip() if known_toks else "×", None

        eig_info = self.select_eig_block(candidate_cids) if len(candidate_cids) >= 2 else None
        if eig_info is not None:
            _, _, rep_elems = eig_info
            rep = next((e for e in rep_elems if e in learned_vocab), known_toks[0] if known_toks else "")
            return (f"{rep} ？".strip() if rep else "？"), eig_info

        if not learned_vocab:
            return "...", None

        if parse.construction_id is not None and parse.construction_id in self.grammar.constructions:
            c = self.grammar.constructions[parse.construction_id]
            out_parts: list[str] = []
            slot_i = 0
            for ptok in c.pattern:
                if ptok.startswith("<S") and ptok.endswith(">"):
                    vals = parse.slot_bindings.get(slot_i, [])
                    for v in vals:
                        if v in learned_vocab:
                            out_parts.append(v)
                    slot_i += 1
                elif ptok in learned_vocab:
                    out_parts.append(ptok)
            if out_parts:
                return " ".join(out_parts), None

        if known_toks:
            return " ".join(known_toks[:4]), None
        # Also check full utterance tokens if core tokens contained none of learned_vocab
        fallback_known = [tk for tk in tokens if tk in learned_vocab]
        if fallback_known:
            return " ".join(fallback_known[:4]), None
        return "？", None

    def hear(
        self,
        text: str,
        *,
        speaker_id: str = "caregiver",
        pos_events: Iterable[str] = (),
        neg_events: Iterable[str] = (),
        refresh_memory: bool = True,
    ) -> HearingTurnResult:
        """Process one utterance (+ optional Channel-2 events) via unified bidirectional grounding.

        Channel-2 `neg_events` mean "this thing lacks that experience" and only feed the lattice/lexicon.
        They never decide sentence polarity; polarity comes from the text-only opposition learner.
        """
        self.turn_count += 1
        pos_l = tuple(pos_events)
        neg_l = tuple(neg_events)

        # 1. Top-down experiential meaning grounding precedes lexical segmentation decisions
        if pos_l or neg_l:
            self.segmenter.observe_meaning_grounding(text, pos_l, neg_l)

        # 2. Segmenter + Grammar induction + bidirectional syntactic feedback
        tokens = self.segmenter.observe_utterance(text)
        parse = self.grammar.observe_utterance(tokens)
        if parse.construction_id is not None:
            self.segmenter.observe_syntax_feedback(parse.core_tokens, parse.anchors)

        self.opposition.observe(tokens)
        polarity = self.opposition.polarity(tokens)

        # 3. Single Bayesian grounding path for focus word (never bypasses DynamicLexicon)
        candidate_cids: list[str] = []
        if pos_l or neg_l:
            focus_tok = self._select_focus_token(tokens, parse)
            if focus_tok is not None:
                if focus_tok in self.lexicon.surface_to_concepts:
                    cids = sorted(self.lexicon.surface_to_concepts[focus_tok])
                    cid = cids[0]
                    self.lattice.observe_concept_turn(cid, pos_l, neg_l)
                    self.lexicon.register_observation(cid, focus_tok, speaker_id=speaker_id, context_tokens=tokens)
                    candidate_cids.extend(cids)
                else:
                    hyp = self.lexicon.observe_unknown_word_evidence(
                        focus_tok,
                        predicate_context="|".join(tokens[:2]),
                        pos_events=pos_l,
                        neg_events=neg_l,
                        speaker_id=speaker_id,
                    )
                    if hyp.assigned_concept:
                        candidate_cids.append(hyp.assigned_concept)
                    else:
                        candidate_cids.extend(
                            c
                            for c, p in sorted(hyp.last_probs.items(), key=lambda kv: -kv[1])
                            if c != "NEW" and p >= 0.15
                        )

        slots = parse.core_tokens if parse.core_tokens else tokens
        _, contras = self.memory.observe_event(
            turn=self.turn_count,
            construction_id=parse.construction_id,
            polarity=polarity,
            raw_tokens=tokens,
            slots=slots,
            speaker_id=speaker_id,
            refresh=refresh_memory,
        )

        utterance, eig_info = self._compose_developmental_output(
            tokens=tokens,
            parse=parse,
            contradictions=contras,
            candidate_cids=candidate_cids,
        )
        return HearingTurnResult(
            turn=self.turn_count,
            tokens=tokens,
            parse=parse,
            polarity=polarity,
            contradictions=contras,
            eig_question=eig_info,
            utterance=utterance,
        )

    def stats(self) -> dict[str, int]:
        return {
            "turns": self.turn_count,
            "words": len(self.segmenter.words),
            "candidates": len(self.segmenter.candidates),
            "constructions": len(self.grammar.constructions),
            "concepts": len(self.lattice.concepts),
            "blocks": self.lattice.num_blocks(),
            "lexicon_links": len(self.lexicon.links),
            "events": len(self.memory.events),
        }

    def export_state(self) -> dict:
        return {
            "turn_count": self.turn_count,
            "segmenter": self.segmenter.export_state(),
            "grammar": self.grammar.export_state(),
            "lattice": self.lattice.export_state(),
            "lexicon": self.lexicon.export_state(),
            "memory": self.memory.export_state(),
        }

    @classmethod
    def from_state(cls, state: dict, config: BabyMindConfig | None = None) -> BabyMind:
        mind = cls(config=config)
        mind.turn_count = int(state["turn_count"])
        mind.segmenter = StatisticalSegmenter.from_state(state["segmenter"], config=mind.cfg.segmenter)
        mind.grammar = GrammarInducer.from_state(state["grammar"])
        mind.lattice = PartitionLattice.from_state(state["lattice"], config=mind.cfg.lattice)
        mind.lexicon = DynamicLexicon.from_state(state["lexicon"], lattice=mind.lattice, config=mind.cfg.lexicon)
        mind.memory = UnifiedMemory.from_state(
            state["memory"], lattice=mind.lattice, lexicon=mind.lexicon, config=mind.cfg.memory,
        )
        mind._rebuild_opposition_from_memory()
        return mind

    def save_brain(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.export_state(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load_brain(cls, path: str | Path, config: BabyMindConfig | None = None) -> BabyMind:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_state(data, config=config)
