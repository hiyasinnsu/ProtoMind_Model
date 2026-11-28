"""Two-layer dialogue (`baby_mind/dialogue_v3.py`, Phase 12 v3 stage 6).

Layer 1 - WHAT to say, decided by the cognitive state (TextConceptMind.judge), never by a language model:
    question, heard as true            -> answer  (yes)        "うん" side
    question, heard as false           -> answer  (no)
    question, inferred from similar    -> hedge   (yes / no, low confidence)
    question, nothing known            -> ask_back
    a part never heard in any sentence -> ask_back about that part (no answer built on a partial reading)
    statement contradicting memory     -> point_out
    statement matching memory          -> agree
    statement with nothing known       -> accept   (learned when `learn=True`)
    no known word at all               -> ask_back about the unknown part
  Innate symbols only: "？" marks a question (input) / a question back or a hedge (output),
  "×" marks "this does not match what I heard". Everything else in a reply is a sentence the mind
  heard and remembered (6a) or, with a mouth model, a rephrasing that the mind checked (6b).
Layer 2 - HOW to say it: 6a returns the remembered evidence sentence; 6b (lm_mouth.CharMouth) proposes
  rephrasings and keeps only those the mind judges to carry the same content.
The mind's own utterances are kept in `self.own` (speaker = self) and never learned as facts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from baby_mind.char_alternation import clean_text
from baby_mind.text_concepts import TextConceptMind

QMARK = "？"
CROSS = "×"


@dataclass
class Reply:
    intent: str
    answer: str | None
    text: str
    content: str | None = None
    judge: dict = field(default_factory=dict)


class DialogueMind:
    def __init__(self, mind: TextConceptMind, mouth=None) -> None:
        self.mind = mind
        self.mouth = mouth
        self.own: list[str] = []
        self.last: Reply | None = None
        # how often answers from each source were contradicted by the caregiver afterwards
        self.source_tries: dict[str, int] = {"heard": 0, "inferred": 0}
        self.source_fails: dict[str, int] = {"heard": 0, "inferred": 0}

    def _source_reliable(self, source: str) -> bool:
        """Learned weight: stop answering from a source that the caregiver keeps correcting."""
        t, f = self.source_tries[source], self.source_fails[source]
        return t < 5 or f / t < 0.5

    def best_question(self, word: str) -> str | None:
        """Expected-information question: the property on which the most similar words DISAGREE most.

        For each frame heard about a similar word, the similar words' verdicts (consistent /
        contradiction / nothing) are collected; the frame with the highest entropy of verdicts is
        the one whose answer would tell the most about `word`.
        """
        import math
        nbs = self.mind.neighbors(word)
        if not nbs:
            return None
        cands = {}
        for nb, _ in nbs:
            for fr in list(self.mind.frames.get(nb, {}))[:20]:
                cands.setdefault(fr, None)
        best, best_h = None, -1.0
        for fr in sorted(cands):
            votes = {"consistent": 0, "contradiction": 0, "none": 0}
            for nb, _ in nbs:
                v = self.mind._against(self.mind.frames.get(nb, {}), fr)
                votes[v or "none"] += 1
            tot = sum(votes.values())
            h = -sum((c / tot) * math.log(c / tot) for c in votes.values() if c)
            if h > best_h:
                best, best_h = fr, h
        return best.replace("＿", word) if best else None

    def learn_from_reply(self, reply_text: str) -> dict:
        """Hear the caregiver's reply; if a sentence of it contradicts my last claim, remember that I was wrong.

        No label is given: the contradiction is found by the same comparison used everywhere else.
        """
        from baby_mind.char_alternation import split_sentences
        out = {"corrected": False}
        last = self.last
        for part in split_sentences(reply_text):
            if last is not None and last.content and last.judge.get("word"):
                own = clean_text(last.content)
                if self.mind.alt.compare(own, part)["verdict"] == "contradiction":
                    w = last.judge["word"]
                    self.mind.refuted[w].add(self.mind.frame_of(own, w))
                    src = "inferred" if last.judge.get("confidence", 0.0) < 0.9 else "heard"
                    self.source_fails[src] += 1
                    out["corrected"] = True
            self.mind.hear(part)
        return out

    def _unknown_span(self, s: str) -> str:
        covered = [False] * len(s)
        for w in self.mind.topic_words(s):
            i = s.find(w)
            while i >= 0:
                for k in range(i, i + len(w)):
                    covered[k] = True
                i = s.find(w, i + 1)
        best, cur = "", ""
        for ch, cv in zip(s, covered):
            if cv:
                best = max(best, cur, key=len)
                cur = ""
            else:
                cur += ch
        best = max(best, cur, key=len)
        return best if len(best) >= 2 else s

    def _ever_heard(self, piece: str) -> bool:
        """Was this string part of any sentence the mind has heard?"""
        return any(piece in s for s in self.mind.sentences)

    def _say(self, content: str | None, fallback: str) -> str:
        if content is None:
            return fallback
        if self.mouth is not None:
            return self.mouth.rephrase(content, self.mind)
        return content

    def respond(self, text: str, *, learn: bool = False) -> Reply:
        raw = text.strip()
        is_q = raw.endswith(QMARK) or raw.endswith("?")
        core = clean_text(raw)
        span = self._unknown_span(core)
        unknown_part = len(span) >= 2 and span != core and not self._ever_heard(span)
        if not self.mind.topic_words(core) or unknown_part:
            # something in the sentence is not known at all: ask about it before judging the rest
            rep = Reply("ask_back", None, span + QMARK, None, {"verdict": "unknown", "reason": "no known word"})
        else:
            j = self.mind.judge(core)
            if is_q and (j["verdict"] == "unknown" or j.get("confidence", 0.0) < 0.9):
                # a question drops the sentence ending; try the endings most often heard at sentence end
                for e in self.mind.alt.frequent_endings():
                    jj = self.mind.judge(core + e)
                    if jj["verdict"] != "unknown" and jj.get("confidence", 0.0) > j.get("confidence", 0.0):
                        j = jj
                        if j.get("confidence", 0.0) >= 0.9:
                            break
            v, conf, ev = j["verdict"], j.get("confidence", 0.0), j.get("evidence")
            if is_q:
                if v == "unknown":
                    q = self.best_question(j["word"]) if j.get("word") else None
                    rep = Reply("ask_back", None, (q or core) + QMARK, None, j)
                elif conf < 0.9 and not self._source_reliable("inferred"):
                    q = self.best_question(j.get("word", "")) if j.get("word") else None
                    rep = Reply("ask_back", None, (q or core) + QMARK, None, j)
                elif conf >= 0.9:
                    ans = "yes" if v == "consistent" else "no"
                    # "yes": state the asked content itself; "no": the remembered sentence that it contradicts
                    content = core if ans == "yes" else ev
                    rep = Reply("answer", ans, self._say(content, core), content, j)
                else:
                    ans = "yes" if v == "consistent" else "no"
                    rep = Reply("hedge", ans, self._say(ev, core) + QMARK, ev, j)
            else:
                if v == "contradiction":
                    rep = Reply("point_out", None, CROSS + " " + self._say(ev, core), ev, j)
                elif v == "consistent" and conf >= 0.9:
                    rep = Reply("agree", None, self._say(ev, core), ev, j)
                else:
                    rep = Reply("accept", None, core, None, j)
                    if learn:
                        self.mind.hear(core)
        if learn and not is_q and rep.intent in ("ask_back", "accept") and self.mind.n_heard >= 0:
            # an explanation that could not be judged is still heard (kept as an unconfirmed statement)
            if rep.intent == "ask_back":
                self.mind.hear(core)
        if rep.answer is not None:
            self.source_tries["inferred" if rep.judge.get("confidence", 0.0) < 0.9 else "heard"] += 1
        self.own.append(rep.text)
        self.last = rep
        return rep
