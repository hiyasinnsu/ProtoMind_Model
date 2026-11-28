"""Unified Contextual & Relational Memory (`baby_mind/unified_memory.py`).

Implements Design Doc v2.0 §3.5:
- Single `SituationEvent` data structure (zero `claim_type` branching).
- Zero hardcoded Japanese person/time word lists.
- Infers contextual vs core slot roles mathematically via CtxRole(C_k, j):
  `CtxRole = (H_slot / log2(max(2, N_use))) * (1 - BlockPredictability) + lambda_spk * MI(X_j; speaker_id)`
- Contradiction check is uniform across all events: identical `core_slots`, opposite `polarity`,
  and compatible `context_bindings` (shared keys must agree; missing keys denote general scope).
- (2026-11-26) When a text-only `OppositionLearner` is attached (BabyMind always attaches one), the
  check instead asks the learner whether the two utterances differ only by a learned opposite pair
  (re-evaluated every time, so earlier events are judged with what has been learned since).
  The polarity-given rule above remains only for callers that supply polarity themselves.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from typing import Iterable

from baby_mind.dynamic_lexicon import DynamicLexicon
from baby_mind.partition_lattice import PartitionLattice


@dataclass
class UnifiedMemoryConfig:
    theta_ctx: float = 0.28
    lambda_spk: float = 0.45
    min_uses_for_stats: int = 3


@dataclass
class SituationEvent:
    turn: int
    construction_id: str | None
    polarity: int  # +1 or -1
    raw_tokens: tuple[str, ...]
    slots: tuple[str, ...]
    speaker_id: str
    core_slots: tuple[str, ...] = ()
    context_bindings: dict[str, str] = field(default_factory=dict)


def _entropy_counter(cnt: Counter[str]) -> float:
    tot = sum(cnt.values())
    if tot <= 0:
        return 0.0
    h = 0.0
    for v in cnt.values():
        if v > 0:
            p = v / tot
            h -= p * math.log2(p)
    return h


def _mutual_information(pairs: Counter[tuple[str, str]]) -> float:
    tot = sum(pairs.values())
    if tot <= 0:
        return 0.0
    x_cnt: Counter[str] = Counter()
    y_cnt: Counter[str] = Counter()
    for (x, y), c in pairs.items():
        x_cnt[x] += c
        y_cnt[y] += c
    mi = 0.0
    for (x, y), c in pairs.items():
        if c <= 0:
            continue
        p_xy = c / tot
        p_x = x_cnt[x] / tot
        p_y = y_cnt[y] / tot
        if p_x > 0 and p_y > 0:
            mi += p_xy * math.log2(p_xy / (p_x * p_y))
    return max(0.0, mi)


class UnifiedMemory:
    """Single contextual relational event store without separate claim-type code paths."""

    def __init__(
        self,
        lattice: PartitionLattice | None = None,
        lexicon: DynamicLexicon | None = None,
        config: UnifiedMemoryConfig | None = None,
    ) -> None:
        self.lattice = lattice
        self.lexicon = lexicon
        self.cfg = config if config is not None else UnifiedMemoryConfig()
        self.events: list[SituationEvent] = []
        self.opposition = None  # optional OppositionLearner (text-only, attached by BabyMind)
        # Construction slot statistics: cid -> slot_idx -> Counter
        self.c_uses: Counter[str] = Counter()
        self.cid_speakers: dict[str, set[str]] = defaultdict(set)
        self.slot_vals: dict[str, dict[int, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        self.slot_spk: dict[str, dict[int, Counter[tuple[str, str]]]] = defaultdict(lambda: defaultdict(Counter))
        self.slot_polarity: dict[str, dict[int, Counter[tuple[str, int]]]] = defaultdict(lambda: defaultdict(Counter))

    def _block_predictability(self, cid: str, j: int) -> float:
        """Fraction of slot `j` occurrences anchored to known lattice concepts/properties or constant tokens."""
        cnts = self.slot_vals.get(cid, {}).get(j)
        if not cnts:
            return 0.0
        tot = sum(cnts.values())
        if len(cnts) <= 1:
            return 1.0  # Constant predicate/verb token has zero replacement variance
        if self.lattice is None and self.lexicon is None:
            return 0.0
        known_hits = 0
        for val, c in cnts.items():
            in_lat = (self.lattice is not None) and (
                val in self.lattice.concepts or val in self.lattice.elements
            )
            in_lex = (self.lexicon is not None) and (val in self.lexicon.surface_to_concepts)
            if in_lat or in_lex:
                known_hits += c
        return known_hits / max(1, tot)

    def slot_ctx_role_score(self, cid: str, j: int) -> float:
        """Compute §3.5 CtxRole(C_k, j) without hardcoded person/time word tables."""
        n_use = self.c_uses.get(cid, 0)
        if n_use < self.cfg.min_uses_for_stats:
            return 0.0
        cnts = self.slot_vals[cid].get(j)
        if not cnts:
            return 0.0
        h_slot = _entropy_counter(cnts)
        denom = math.log2(max(2, n_use))
        norm_h = h_slot / max(1e-9, denom)
        b_pred = self._block_predictability(cid, j)
        mi_spk = _mutual_information(self.slot_spk[cid].get(j, Counter()))
        return (norm_h * (1.0 - b_pred)) + (self.cfg.lambda_spk * mi_spk * (1.0 - 0.85 * b_pred))

    def _classify_event_slots(self, ev: SituationEvent) -> tuple[tuple[str, ...], dict[str, str]]:
        """Partition `ev.slots` into `(core_slots, context_bindings)` from learned construction distributions."""
        cid = ev.construction_id or f"__len_{len(ev.slots)}"
        core: list[str] = []
        ctx: dict[str, str] = {}
        scored: list[tuple[float, int, str]] = []
        for j, val in enumerate(ev.slots):
            sc = self.slot_ctx_role_score(cid, j)
            scored.append((sc, j, val))
            if sc >= self.cfg.theta_ctx:
                ctx[f"slot_{j}"] = val
            else:
                core.append(val)
        if not core and scored:
            # Never leave a non-empty statement with zero core slots (keep lowest CtxRole slot as core)
            _, min_j, min_val = min(scored, key=lambda x: x[0])
            ctx.pop(f"slot_{min_j}", None)
            core.append(min_val)

        # Attach external speaker meta-binding when speaker varies experientially and event isn't a pure universal concept assertion
        all_lattice_bound = (
            self.lattice is not None
            and len(ev.slots) > 0
            and all(
                (v in self.lattice.concepts or v in self.lattice.elements or (self.lexicon is not None and v in self.lexicon.surface_to_concepts))
                for v in ev.slots
            )
        )
        if ev.speaker_id and not ctx and not all_lattice_bound and len(self.cid_speakers.get(cid, set())) >= 2:
            ctx["__meta_speaker__"] = ev.speaker_id
        return tuple(core), ctx

    def refresh_classifications(self) -> None:
        """Re-evaluate `core_slots` and `context_bindings` cleanly as construction statistics mature."""
        for ev in self.events:
            core, ctx = self._classify_event_slots(ev)
            ev.core_slots = core
            ev.context_bindings = ctx

    def observe_event(
        self,
        *,
        turn: int,
        construction_id: str | None,
        polarity: int,
        raw_tokens: Iterable[str],
        slots: Iterable[str],
        speaker_id: str,
        refresh: bool = True,
    ) -> tuple[SituationEvent, list[SituationEvent]]:
        """Record a unified SituationEvent and return `(event, contradicting_prior_events)`."""
        toks_t = tuple(raw_tokens)
        slots_t = tuple(slots)
        cid = construction_id or f"__len_{len(slots_t)}"
        self.c_uses[cid] += 1
        if speaker_id:
            self.cid_speakers[cid].add(speaker_id)
        for j, val in enumerate(slots_t):
            self.slot_vals[cid][j][val] += 1
            self.slot_spk[cid][j][(val, speaker_id)] += 1
            self.slot_polarity[cid][j][(val, polarity)] += 1

        ev = SituationEvent(
            turn=turn,
            construction_id=cid,
            polarity=polarity,
            raw_tokens=toks_t,
            slots=slots_t,
            speaker_id=speaker_id,
        )
        self.events.append(ev)
        if refresh:
            self.refresh_classifications()
        else:
            ev.core_slots, ev.context_bindings = self._classify_event_slots(ev)

        contras = self.find_contradictions(ev)
        return ev, contras

    @staticmethod
    def scopes_compatible(ctx_a: dict[str, str], ctx_b: dict[str, str]) -> bool:
        """Shared context keys must agree; missing key means general scope compatible with specific."""
        for k in set(ctx_a.keys()) & set(ctx_b.keys()):
            if ctx_a[k] != ctx_b[k]:
                return False
        return True

    def find_contradictions(self, target: SituationEvent) -> list[SituationEvent]:
        """Uniform check across ALL events: matching core_slots + opposite polarity + compatible scope."""
        hits: list[SituationEvent] = []
        if self.opposition is not None:
            for prev in self.events:
                if prev is target or prev.turn == target.turn:
                    continue
                if self.opposition.contradicts(prev.raw_tokens, target.raw_tokens) is not None:
                    if self.scopes_compatible(prev.context_bindings, target.context_bindings):
                        hits.append(prev)
            return hits
        if not target.core_slots:
            return hits
        for prev in self.events:
            if prev is target or prev.turn == target.turn:
                continue
            if prev.core_slots == target.core_slots and prev.polarity == -target.polarity:
                if self.scopes_compatible(prev.context_bindings, target.context_bindings):
                    hits.append(prev)
        return hits

    def export_state(self) -> dict:
        return {
            "c_uses": dict(self.c_uses),
            "cid_speakers": {cid: sorted(spks) for cid, spks in self.cid_speakers.items()},
            "slot_vals": {cid: {str(j): dict(cnt) for j, cnt in slots.items()} for cid, slots in self.slot_vals.items()},
            "slot_spk": {
                cid: {str(j): {f"{v}|||{sp}": c for (v, sp), c in pairs.items()} for j, pairs in slots.items()}
                for cid, slots in self.slot_spk.items()
            },
            "events": [
                {
                    "turn": ev.turn,
                    "construction_id": ev.construction_id,
                    "polarity": ev.polarity,
                    "raw_tokens": list(ev.raw_tokens),
                    "slots": list(ev.slots),
                    "speaker_id": ev.speaker_id,
                    "core_slots": list(ev.core_slots),
                    "context_bindings": dict(ev.context_bindings),
                }
                for ev in self.events
            ],
        }

    @classmethod
    def from_state(
        cls,
        state: dict,
        lattice: PartitionLattice | None = None,
        lexicon: DynamicLexicon | None = None,
        config: UnifiedMemoryConfig | None = None,
    ) -> UnifiedMemory:
        mem = cls(lattice=lattice, lexicon=lexicon, config=config)
        mem.c_uses = Counter(state["c_uses"])
        for cid, spks in state.get("cid_speakers", {}).items():
            mem.cid_speakers[cid] = set(spks)
        for cid, slots in state["slot_vals"].items():
            for j, cnt in slots.items():
                mem.slot_vals[cid][int(j)] = Counter(cnt)
        for cid, slots in state["slot_spk"].items():
            for j, pairs in slots.items():
                for key, c in pairs.items():
                    v, sp = key.split("|||", 1)
                    mem.slot_spk[cid][int(j)][(v, sp)] = int(c)
        for raw in state["events"]:
            ev = SituationEvent(
                turn=int(raw["turn"]),
                construction_id=raw["construction_id"],
                polarity=int(raw["polarity"]),
                raw_tokens=tuple(raw["raw_tokens"]),
                slots=tuple(raw["slots"]),
                speaker_id=raw["speaker_id"],
                core_slots=tuple(raw["core_slots"]),
                context_bindings=dict(raw["context_bindings"]),
            )
            mem.events.append(ev)
            if ev.speaker_id and ev.construction_id:
                mem.cid_speakers[ev.construction_id].add(ev.speaker_id)
        return mem


class ExactStringMemoryBaseline:
    """Baseline for 12D contradiction: matches only exact full token tuples (ignoring speaker/time scopes)."""

    def __init__(self) -> None:
        self.pos_events: set[tuple[str, ...]] = set()
        self.neg_events: set[tuple[str, ...]] = set()

    def observe_and_check(self, tokens: Iterable[str], polarity: int) -> bool:
        tk = tuple(tokens)
        if polarity > 0:
            self.pos_events.add(tk)
            return tk in self.neg_events
        self.neg_events.add(tk)
        return tk in self.pos_events
