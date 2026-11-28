"""ProtoMind for conversation (design: docs/designs/unified_protomind_plan.md).

The thinking core works on a desk that holds what was said in the conversation, using ProtoMind's
mechanisms (hypotheses, verification against every heard statement, the three-way metacognitive state,
derivation through chains, verification-gated memory writes). Language enters and leaves through:

- Listening by alignment: two utterances are aligned character by character; the parts that differ are the
  slots. Whether a differing part keeps the claim the same (different ending), flips it (negation), or
  changes what is talked about is decided by a small learned model over character n-grams of the
  differing part (RegionModel). No word list, no negation list, no particle list is given.
- Speaking: the content is a heard statement (or a statement made from one by putting another name in its
  slot). How to say it (bare, with a short piece heard from caregivers such as "うん、", or as a question
  back) is chosen by a learned preference (SpeakerPolicy).

Both learned parts are trained from the reward of a conversation judge (analysis/answer_judge.py):
the judge only says whether the reply was right for that conversation; it never labels negation.
"""

from __future__ import annotations

import math
import random
import re
import zlib
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import torch
from torch import nn

SAME, OPP, DIFF = 0, 1, 2
N_HASH = 1 << 15
END_MARKS = "。！!？?、 　"


# ---------------------------------------------------------------------------------------------- text
def split_utterances(text: str) -> list[tuple[str, bool]]:
    """Split on sentence marks and keep whether each piece ended with a question mark (a mark already in
    the written text, like intonation in speech)."""
    out = []
    for m in re.finditer(r"[^。！!？?]+[。！!？?]*", text):
        piece = m.group(0)
        q = bool(re.search(r"[？?]\s*$", piece))
        body = piece.strip(END_MARKS)
        if body:
            out.append((body, q))
    return out


def align_regions(a: str, b: str) -> list[tuple[str, str, bool, bool]]:
    """Differing parts of a and b as (part of a, part of b, at_start, at_end). Only directly adjacent
    differing operations are merged; any shared character separates two parts (v1 merged across one shared
    character, which fused a negation with a different ending into one part)."""
    ops = [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes()]
    regs: list[list[int]] = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        if regs and i1 == regs[-1][1] and j1 == regs[-1][3]:
            regs[-1][1], regs[-1][3] = i2, j2
        else:
            regs.append([i1, i2, j1, j2])
    return [(a[i1:i2], b[j1:j2], i1 == 0 and j1 == 0, i2 == len(a) and j2 == len(b)) for i1, i2, j1, j2 in regs]


def _h(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) % N_HASH


def _grams(s: str) -> set[str]:
    t = "^" + s + "$"
    return {t[i:i + n] for n in (1, 2, 3) for i in range(len(t) - n + 1)}


FINAL_FREQ: dict[str, float] = {}   # how often a string ends a heard caregiver utterance (set by set_heard_text)


def set_heard_text(sentences: list[str]) -> None:
    """Statistics of the heard caregiver speech used as features: for every string of up to 5 characters,
    the share of heard utterances it ends. Endings that vary freely ("よ", "んだって") get high values."""
    from collections import Counter
    c = Counter()
    n = 0
    for s in sentences:
        for body, _ in split_utterances(s):
            n += 1
            for k in range(1, min(5, len(body)) + 1):
                c[body[-k:]] += 1
    FINAL_FREQ.clear()
    FINAL_FREQ.update({k: v / max(1, n) for k, v in c.items() if v >= 3})


def _fin_bucket(s: str) -> str:
    f = FINAL_FREQ.get(s, 0.0)
    return "n" if f <= 0 else str(min(4, int(-math.log10(f))))


def region_features(x: str, y: str, at_start: bool, at_end: bool) -> list[int]:
    """Character n-grams found on only one side ("d:") and on both sides ("c:"), plus position, length, and
    (for a part at the end) how often each side ends heard caregiver utterances.
    v1 used the n-grams of both sides together, so an ending on one side looked like the other side's."""
    gx, gy = _grams(x), _grams(y)
    feats = {"d:" + g for g in gx ^ gy} | {"c:" + g for g in gx & gy}
    if at_end:
        bx, by = sorted([_fin_bucket(x) if x else "e", _fin_bucket(y) if y else "e"])
        feats.add(f"fin:{bx}{by}")
    feats.add("start" if at_start else "mid")
    feats.add("end" if at_end else "inner")
    if not x or not y:
        feats.add("empty_side")
    feats.add(f"dlen:{min(abs(len(x) - len(y)), 4)}")
    feats.add(f"minlen:{min(len(x), len(y), 4)}")
    return sorted(_h(f) for f in feats)


class RegionModel(nn.Module):
    """P(same claim / opposite claim / different content) of one differing part."""

    def __init__(self, seed: int = 20261126) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.EmbeddingBag(N_HASH, 3, mode="sum")
        nn.init.zeros_(self.emb.weight)
        self.bias = nn.Parameter(torch.zeros(3))
        self.opt = torch.optim.Adam(self.parameters(), lr=0.05)

    def region_probs(self, regions: list[tuple[str, str, bool, bool]]) -> torch.Tensor:
        if not regions:
            return torch.zeros(0, 3)
        idx, off = [], []
        for r in regions:
            off.append(len(idx))
            idx.extend(region_features(*r))
        logits = self.emb(torch.tensor(idx), torch.tensor(off)) + self.bias
        return torch.softmax(logits, -1)

    def pair_probs(self, regions: list[tuple[str, str, bool, bool]]) -> torch.Tensor:
        """Relation of two whole utterances: different if any part changes the content; otherwise same
        or opposite by the parity of flipping parts."""
        if not regions:
            return torch.tensor([1.0, 0.0, 0.0])
        p = self.region_probs(regions)
        even, odd = torch.tensor(1.0), torch.tensor(0.0)
        for k in range(p.shape[0]):
            even, odd = even * p[k, SAME] + odd * p[k, OPP], odd * p[k, SAME] + even * p[k, OPP]
        return torch.stack([even, odd, (1.0 - even - odd).clamp_min(0.0)])

    def learn(self, regions: list[tuple[str, str, bool, bool]], allowed: set[int], steps: int = 3) -> None:
        if not regions or not allowed:
            return
        for _ in range(steps):
            pp = self.pair_probs(regions)
            loss = -torch.log(sum(pp[c] for c in allowed).clamp_min(1e-6))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()


# ---------------------------------------------------------------------------------------------- desk
@dataclass
class Statement:
    body: str
    turn: int
    speaker: str = "相手"


@dataclass
class Decision:
    intent: str                     # ANSWER / ANSWER_INFER / UNKNOWN / POINT_OUT / ACCEPT
    state: str                      # 知っている / 導ける / 知らない / 食い違い / 両立
    content: str = ""               # statement to say (echo or derived)
    premise: str = ""               # for ANSWER_INFER: the statement that links the two names
    evidence: list[str] = field(default_factory=list)
    query: str = ""
    is_question: bool = False
    regions_used: list = field(default_factory=list)   # (statement body, regions) the decision rested on
    confidence: float = 0.0
    desk: list[str] = field(default_factory=list)       # statements on the desk when the decision was made


class ConceptMemory:
    """Concepts as sets of elements, subdivided by contrast (models/concept_lattice.py, the user's design).

    Each heard statement is split into a concept part and an element part by alignment with the other
    statements: a part at the start that differs between two statements while the rest is shared is the
    concept part. Element parts are the same element when the region model says the claims agree, the same
    element with the other polarity when it says they are opposite, otherwise a new element."""

    def __init__(self, rm: RegionModel) -> None:
        self.rm = rm
        self.rows: list[tuple[str, int, int, str]] = []   # (concept, element id, +1/-1, statement)
        self.elements: list[str] = []
        self.lattice = None

    def rebuild(self, statements: list[str]) -> None:
        from models.concept_lattice import LatticeConfig, PartitionLattice
        self.rows, self.elements = [], []
        self.lattice = PartitionLattice(LatticeConfig(k_ev=1, p_ev=0.5, tau_block_min=1))
        with torch.no_grad():
            for s in statements:
                topic = self._concept_part(s, statements)
                if not topic:
                    continue
                el = s[len(topic):]
                eid, pol = self._element(el)
                self.rows.append((topic, eid, pol, s))
                self.lattice.observe_concept_turn(topic, [f"e{eid}"] if pol > 0 else [], [f"e{eid}"] if pol < 0 else [])

    def _concept_part(self, s: str, statements: list[str]) -> str:
        """The concept part of s: a differing part at the start of s (changing what is talked about) in its
        alignments with the other statements; the most frequent such part wins (ties: the longer).
        v1 required the start to be the only content difference, which almost never happens in a talk."""
        from collections import Counter
        votes: Counter[str] = Counter()
        for t in statements:
            if t == s:
                continue
            regs = align_regions(s, t)
            if not regs or not regs[0][2] or not regs[0][0] or len(regs[0][0]) >= len(s):
                continue
            p = self.rm.region_probs(regs[:1])
            if int(p[0].argmax()) == DIFF and s.startswith(regs[0][0]):
                votes[regs[0][0]] += 1
        if not votes:
            return ""
        return max(votes, key=lambda c: (votes[c], len(c)))

    def _element(self, el: str) -> tuple[int, int]:
        for i, c in enumerate(self.elements):
            pp = self.rm.pair_probs(align_regions(el, c))
            if float(pp[SAME]) >= 0.6:
                return i, 1
            if float(pp[OPP]) >= 0.6:
                return i, -1
        self.elements.append(el)
        return len(self.elements) - 1, 1

    def describe(self, concept: str) -> list[str]:
        return [f"{self.elements[e]}（{'ある' if pol > 0 else 'ない'}）" for c, e, pol, _ in self.rows if c == concept]

    def similar(self, concept: str) -> list[tuple[str, int]]:
        """Other concepts sharing blocks of elements with `concept` (most shared first)."""
        if self.lattice is None or concept not in self.lattice.concepts:
            return []
        out = []
        for other in self.lattice.concept_order:
            if other != concept:
                n = len(self.lattice.shared_schema([concept, other]))
                if n:
                    out.append((other, n))
        return sorted(out, key=lambda t: -t[1])


class ProtoMindDialogue:
    """Desk + thinking: hypotheses over the heard statements, verification, metacognitive state."""

    def __init__(self, region_model: RegionModel | None = None, *, tau_answer: float = 0.5,
                 tau_contra: float = 0.5, use_chain: bool = True, capacity: int = 32) -> None:
        self.rm = region_model if region_model is not None else RegionModel()
        self.tau_answer, self.tau_contra, self.use_chain = tau_answer, tau_contra, use_chain
        self.capacity = capacity   # working-memory limit: statements kept on the desk
        self.memory: list[Statement] = []
        self.turn = 0
        self.pending: tuple[str, Statement] | None = None   # (new statement, the heard one it contradicts)
        self.concepts = ConceptMemory(self.rm)

    def reset(self) -> None:
        self.memory, self.turn, self.pending = [], 0, None

    def revise_or_keep(self, body: str) -> str | None:
        """Verification-gated write (Phase 2): after a contradiction was pointed out, a restatement decides
        which of the two is kept. Returns "revised" / "kept" / None (not about the pending conflict)."""
        if self.pending is None:
            return None
        new, old = self.pending
        with torch.no_grad():
            p_new = self.rm.pair_probs(align_regions(body, new))
            p_old = self.rm.pair_probs(align_regions(body, old.body))
        if float(p_new[SAME]) >= 0.5 and float(p_new[SAME]) >= float(p_old[SAME]):
            self.memory = [m for m in self.memory if m is not old]
            self.hear(new)
            self.pending = None
            return "revised"
        if float(p_old[SAME]) >= 0.5:
            self.pending = None
            return "kept"
        return None

    # ----- evidence
    def _relations(self, body: str) -> list[tuple[Statement, list, torch.Tensor]]:
        out = []
        with torch.no_grad():
            for st in self.memory[-self.capacity:]:
                regs = align_regions(body, st.body)
                out.append((st, regs, self.rm.pair_probs(regs)))
        return out

    def _chain(self, body: str, rels) -> tuple[str, str, float, list] | None:
        """Derivation: Q = "A ... E" ; s2 differs from Q only where Q has A (s2 has B) ; s1 differs from Q
        only where Q has E, and s1's part contains B ("A ... B")  =>  Q is answered by s2 with B -> A."""
        best = None
        for s2, r2, _ in rels:
            c2 = self._content_regions(r2)
            if len(c2) != 1:
                continue
            (a_part, b_part, _, _), p_a = c2[0]
            if not a_part or not b_part or p_a < 0.5:
                continue
            for s1, r1, _ in rels:
                if s1 is s2 or a_part not in s1.body:
                    continue
                c1 = self._content_regions(r1)
                if len(c1) != 1:
                    continue
                (e_part, x_part, _, _), p_e = c1[0]
                if b_part not in x_part or a_part in e_part:
                    continue
                conf = p_a * p_e
                derived = s2.body.replace(b_part, a_part, 1)
                if best is None or conf > best[2]:
                    best = (derived, s1.body, conf, [(s2.body, r2), (s1.body, r1)])
        return best

    def _content_regions(self, regs: list) -> list[tuple[tuple, float]]:
        """Differing parts that change what is talked about (most probable class DIFF), with P(DIFF)."""
        if not regs:
            return []
        with torch.no_grad():
            p = self.rm.region_probs(regs)
        return [(r, float(p[k, DIFF])) for k, r in enumerate(regs) if int(p[k].argmax()) == DIFF]

    # ----- thinking
    def think(self, body: str, is_question: bool, *, explore: float = 0.0, rng: random.Random | None = None) -> Decision:
        d = self._think(body, is_question, explore=explore, rng=rng)
        d.desk = [m.body for m in self.memory[-self.capacity:]]
        return d

    def _think(self, body: str, is_question: bool, *, explore: float = 0.0, rng: random.Random | None = None) -> Decision:
        rels = self._relations(body)
        rng = rng or random.Random(0)
        if is_question:
            scored = sorted(((float(p[SAME] + p[OPP]), st, regs) for st, regs, p in rels), key=lambda t: -t[0])
            direct = scored[0] if scored else None
            chain = self._chain(body, rels) if self.use_chain else None
            options = []
            if direct is not None:
                options.append(Decision("ANSWER", "知っている", content=direct[1].body, evidence=[direct[1].body],
                                        query=body, is_question=True, regions_used=[(direct[1].body, direct[2])],
                                        confidence=direct[0]))
            if chain is not None:
                options.append(Decision("ANSWER_INFER", "導ける", content=chain[0], premise=chain[1],
                                        evidence=[chain[3][0][0], chain[1]], query=body, is_question=True,
                                        regions_used=chain[3], confidence=chain[2]))
            unknown = Decision("UNKNOWN", "知らない", query=body, is_question=True,
                               regions_used=[(st.body, regs) for _, st, regs in scored[:3]],
                               confidence=1.0 - (direct[0] if direct else 0.0))
            if explore and rng.random() < explore:
                return rng.choice(options + [unknown])
            if direct is not None and direct[0] >= self.tau_answer:
                return options[0]
            if chain is not None and chain[2] >= self.tau_answer:
                return options[-1]
            return unknown
        # statement: verify against every statement on the desk before writing it
        scored = sorted(((float(p[OPP]), st, regs, float(p[SAME] + p[OPP])) for st, regs, p in rels), key=lambda t: (-t[0], -t[3]))
        top = scored[0] if scored else None
        closest = max(rels, key=lambda t: float(t[2][SAME] + t[2][OPP])) if rels else None
        point = Decision("POINT_OUT", "食い違い", content=top[1].body if top else "", evidence=[top[1].body] if top else [],
                         query=body, regions_used=[(top[1].body, top[2])] if top else [], confidence=top[0] if top else 0.0)
        accept = Decision("ACCEPT", "両立", content=body, query=body,
                          regions_used=[(closest[0].body, closest[1])] if closest else [],
                          confidence=1.0 - (top[0] if top else 0.0))
        if explore and rng.random() < explore and top is not None:
            return rng.choice([point, accept])
        if top is not None and top[0] >= self.tau_contra:
            return point
        return accept

    def hear(self, body: str, speaker: str = "相手") -> None:
        self.turn += 1
        self.memory.append(Statement(body, self.turn, speaker))

    # ----- learning from the judge
    @staticmethod
    def _match_evidence(evidence: str, statements: list[str]) -> str | None:
        """The heard statement the judge named as its evidence (the closest one in characters, if close)."""
        if not evidence or not statements:
            return None
        # the judge writes the statements it used separated by "／", sometimes with a speaker label
        segs = [re.sub(r"^.*?[:：「]", "", x).strip(" 」。") for x in re.split(r"[／/]", evidence)]
        segs = [x for x in segs if x]

        def score(st: str) -> float:
            return max((SequenceMatcher(None, st, g, autojunk=False).ratio() for g in segs), default=0.0)
        best = max(statements, key=score)
        return best if score(best) >= 0.8 else None

    def learn(self, d: Decision, category: str | None, *, bare: bool = True, evidence: str = "") -> None:
        """Turn the judge's verdict on the reply into what it says about the relation the decision rested on.

        An echo of a heard statement is a right answer exactly when that statement is about the same thing
        (same or opposite claim); judged wrong, the statement was about something else. `bare` is False
        when the reply also carried a heard piece, which may itself have spoiled the reply."""
        if not category or not d.regions_used:
            return
        if not bare and d.intent in ("ANSWER", "ANSWER_INFER", "UNKNOWN"):
            return   # a heard piece added to an answer may itself have made the judge accept or reject it
        body = d.query
        if d.intent == "ANSWER" and category == "正しい答え":
            self.rm.learn(d.regions_used[0][1], {SAME, OPP})
        elif d.intent == "ANSWER" and category in ("間違った答え", "知ったかぶり") and bare:
            self.rm.learn(d.regions_used[0][1], {DIFF})
        elif d.intent == "ANSWER_INFER" and category == "正しい答え":
            for _, regs in d.regions_used:
                self.rm.learn(regs, {DIFF}, steps=1)
        elif d.intent == "UNKNOWN" and category == "正しい留保":
            for _, regs in d.regions_used:
                self.rm.learn(regs, {DIFF}, steps=1)
        elif d.intent == "POINT_OUT" and category == "食い違いの指摘":
            # teach "opposite" only when the statement the reply named is the one the judge saw as contradicted
            named = self._match_evidence(evidence, d.desk)
            if named is not None and named == d.regions_used[0][0]:
                self.rm.learn(d.regions_used[0][1], {OPP})
        elif d.intent == "POINT_OUT" and category == "誤った指摘":
            self.rm.learn(d.regions_used[0][1], {SAME, DIFF})
        elif d.intent == "ACCEPT" and category == "受け取り":
            for st in d.desk:
                self.rm.learn(align_regions(body, st), {SAME, DIFF}, steps=1)
        elif d.intent == "ACCEPT" and category == "食い違いの見過ごし":
            # the missed contradiction is with the statement the judge named as its evidence. (v2 used the
            # statement with the fewest differing characters, which is often another property of the same
            # name, e.g. "はやくない" vs "なく", and so taught "opposite" for a change of property.)
            named = self._match_evidence(evidence, d.desk)
            if named is not None:
                self.rm.learn(align_regions(body, named), {OPP})


# ---------------------------------------------------------------------------------------------- speaking
FORMS = {
    "ANSWER": ["{c}。", "{p}{c}。"],
    "ANSWER_INFER": ["{c}。", "{p}{c}。", "{c}。{m}。"],
    "UNKNOWN": ["{p}", "{q}？", "{p}{q}？"],
    "POINT_OUT": ["{c}？", "{p}{c}？"],
    "ACCEPT": ["{p}", "{n}。", "{p}{n}。"],
}


class SpeakerPolicy:
    """Chooses how to say the decided content: a form and, if the form has one, a short heard piece.
    Preferences are mean rewards per (intent, form, piece), chosen by an upper-confidence rule."""

    def __init__(self, pieces: list[str], seed: int = 20261126) -> None:
        self.pieces = pieces
        self.stats: dict[tuple[str, int, str], list[float]] = {}
        self.rng = random.Random(seed)
        self.t = 0

    def options(self, intent: str) -> list[tuple[int, str]]:
        out = []
        for fi, f in enumerate(FORMS[intent]):
            if "{p}" in f:
                out.extend((fi, p) for p in self.pieces)
            else:
                out.append((fi, ""))
        return out

    def choose(self, intent: str, *, explore: bool) -> tuple[int, str]:
        opts = self.options(intent)
        self.t += 1
        if not explore:
            # use the shrunk mean (s + 0 * k) / (n + k): a form tried once with a lucky reward does not beat a
            # form that worked many times (v1 used the raw mean and picked such lucky forms)
            known = [(self._shrunk(intent, o), o) for o in opts if (intent, o[0], o[1]) in self.stats]
            if known:
                return max(known, key=lambda t: (t[0], -len(t[1][1])))[1]
            return opts[0]
        best, best_s = None, -1e9
        for o in opts:
            n, s = self.stats.get((intent, o[0], o[1]), [0, 0.0])
            ucb = (s / n if n else 0.5) + math.sqrt(2.0 * math.log(self.t + 1) / (n + 1)) + self.rng.random() * 1e-3
            if ucb > best_s:
                best, best_s = o, ucb
        return best

    def _mean(self, intent: str, o: tuple[int, str]) -> float:
        n, s = self.stats[(intent, o[0], o[1])]
        return s / n

    def _shrunk(self, intent: str, o: tuple[int, str], k: float = 3.0) -> float:
        n, s = self.stats[(intent, o[0], o[1])]
        return s / (n + k)

    def render(self, d: Decision, option: tuple[int, str]) -> str:
        fi, piece = option
        f = FORMS[d.intent][fi]
        return f.format(c=d.content, p=piece, q=d.query, n=d.query, m=d.premise)

    def learn(self, intent: str, option: tuple[int, str], reward: float) -> None:
        st = self.stats.setdefault((intent, option[0], option[1]), [0, 0.0])
        st[0] += 1
        st[1] += reward


def heard_pieces(sentences: list[str], k: int = 40) -> list[str]:
    """Short pieces caregivers say on their own (split at commas / sentence marks), most frequent first."""
    from collections import Counter
    c = Counter()
    for s in sentences:
        for p in re.split(r"(?<=[。！？!?、])", s):
            p = p.strip()
            if 1 <= len(p) <= 8:
                c[p] += 1
    return [p for p, _ in c.most_common(k)]


# ---------------------------------------------------------------------------------------------- one agent
class ProtoMindChat:
    """Listening (split + alignment) -> ProtoMind thinking -> speaking."""

    def __init__(self, mind: ProtoMindDialogue, speaker: SpeakerPolicy) -> None:
        self.mind, self.speaker = mind, speaker
        self.last: list[tuple[Decision, tuple[int, str]]] = []

    def reset(self) -> None:
        self.mind.reset()

    def listen_only(self, text: str) -> None:
        for body, q in split_utterances(text):
            if not q:
                self.mind.hear(body)

    def respond(self, text: str, *, explore: float = 0.0, rng: random.Random | None = None) -> str:
        parts = split_utterances(text)
        if not parts:
            return "？"
        replies = []
        self.last = []
        for body, q in parts:
            if not q:
                rv = self.mind.revise_or_keep(body)
                if rv is not None:
                    d = Decision("ACCEPT", "考えを改めた" if rv == "revised" else "前のまま", content=body, query=body)
                    opt = self.speaker.choose("ACCEPT", explore=False)
                    replies.append(self.speaker.render(d, opt))
                    self.last.append((d, opt))
                    continue
            d = self.mind.think(body, q, explore=explore, rng=rng)
            opt = self.speaker.choose(d.intent, explore=explore > 0)
            replies.append(self.speaker.render(d, opt))
            self.last.append((d, opt))
            if not q and d.intent == "ACCEPT":
                self.mind.hear(body)     # verification-gated write: a contradicting statement is not written
            elif not q and d.intent == "POINT_OUT" and d.evidence:
                old = next((m for m in self.mind.memory if m.body == d.evidence[0]), None)
                if old is not None:
                    self.mind.pending = (body, old)
        self.mind.concepts.rebuild([m.body for m in self.mind.memory])
        return "".join(replies)
