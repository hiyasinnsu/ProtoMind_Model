"""Speech realizer: ProtoMindLM + detachable LoRA that verbalizes a finalized ThoughtBox concisely."""

from __future__ import annotations

import re
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.atomic_matcher import LoRAAdapter
from models.protomind_core import (
    REL_IS_A,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_REVISED,
    STATE_UNKNOWN,
    ThoughtBox,
)

STATE_TO_CODE = {
    STATE_KNOWN: "KNOWN",
    STATE_DERIVED: "DERIVED",
    STATE_UNKNOWN: "UNKNOWN",
    STATE_CONTRADICTORY: "CONFLICT",
    STATE_REVISED: "REVISED",
}
POL_TO_CODE = {1: "+", -1: "-", 0: "0"}


def _clean_field(text: str | None) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return "" if s in ("?", "IS_A") else s


def thoughtbox_to_speech_fields(
    user_text: str,
    tb: ThoughtBox,
    registry: Any = None,
    *,
    version: int = 1,
) -> dict[str, Any]:
    """Extract language-independent symbolic fields for SpeechRealizer from a finalized ThoughtBox."""
    ent = ""
    ans_ent = ""
    trait = _clean_field(tb.surface_element)
    if registry is not None:
        if tb.entity_id is not None:
            ent = _clean_field(registry.concept_name(tb.entity_id))
        ans_cid = tb.answer_entity_id
        if ans_cid is None:
            ans_cid = tb.inquiry_entity_id
        if ans_cid is None:
            ans_cid = tb.candidate_concept_id
        if ans_cid is not None:
            ans_ent = _clean_field(registry.concept_name(ans_cid))
        if not trait and tb.element_id is not None and tb.element_id != REL_IS_A:
            trait = _clean_field(registry.element_surface(tb.element_id))

    if (
        int(version) >= 3
        and registry is not None
        and int(tb.epistemic_state) in (STATE_KNOWN, STATE_DERIVED)
        and getattr(tb, "query_entity_id", None) is not None
    ):
        # An answer is spoken about the participant that was asked about; the memory subject it was settled on
        # stays in the evidence field.
        q_ent = _clean_field(registry.concept_name(tb.query_entity_id))
        if q_ent and q_ent != "?":
            ent = q_ent
    uk = _clean_field(tb.unknown_kind) or "none"
    if int(version) >= 2 and int(tb.epistemic_state) == STATE_UNKNOWN and uk in (
        "none",
        "missing_property",
        "invalid_inference",
    ):
        # Never leak raw affirmative note text into EV when the property/inference is missing.
        ev = _clean_field(tb.inquiry_text)
    else:
        ev = _clean_field(tb.inquiry_text or tb.evidence_text)
    if int(version) >= 3 and int(tb.epistemic_state) == STATE_UNKNOWN and uk == "unresolved_difference":
        if tb.inquiry_entity_id is not None and ans_ent and ev:
            uk = "subtype_inquiry"
        elif int(tb.polarity) == -1 and ans_ent:
            uk = "distinct_identity"
    if not ev and registry is not None and tb.evidence_turns:
        ev = ""
    return {
        "question": _clean_field(user_text),
        "state": STATE_TO_CODE.get(int(tb.epistemic_state), "UNKNOWN"),
        "polarity": int(tb.polarity),
        "unknown_kind": uk,
        "source_frame": _clean_field(tb.evidence_source_frame) or "direct",
        "entity": ent,
        "answer_entity": ans_ent,
        "trait": trait,
        "evidence": ev,
    }


class SpeechInput:
    """`[TURN_A] Q: ... \\n S=... P=... UK=... SF=... \\n E=... | A=... | T=... | EV=... [TURN_B]` -> reply `[DOC_SEP]`."""

    def __init__(
        self,
        vocab: Any,
        max_q: int = 96,
        max_field: int = 48,
        max_ev: int = 80,
        max_out: int = 40,
        version: int = 1,
    ) -> None:
        self.vocab = vocab
        self.version = int(version)
        from models.char_lm import DOC_SEP, TURN_A, TURN_B

        sp = getattr(vocab, "special_to_id", None)
        if sp:
            self.turn_a, self.turn_b, self.end = sp[TURN_A], sp[TURN_B], sp[DOC_SEP]
        else:
            self.turn_a, self.turn_b, self.end = (vocab.encode(t)[0] for t in (TURN_A, TURN_B, DOC_SEP))

        self.stop_ids: set[int] = {self.end}
        nl = vocab.encode("\n")
        self.nl = nl[-1:] if nl else []
        self.stop_ids.update(nl)
        token_bytes = getattr(vocab, "token_bytes", None)
        n_special = int(getattr(vocab, "n_special", 0))
        if token_bytes is not None:
            self.stop_ids.update(i for i, b in enumerate(token_bytes) if i >= n_special and b == b"\n")
        stoi = getattr(vocab, "stoi", {}) or {}
        for tok in (TURN_A, TURN_B, DOC_SEP, "\n", "\\n"):
            if tok in stoi:
                self.stop_ids.add(stoi[tok])

        self.max_q = int(max_q)
        self.max_field = int(max_field)
        self.max_ev = int(max_ev)
        self.max_out = int(max_out)

    def _enc_field(self, val: str, limit: int) -> list[int]:
        s = _clean_field(val)
        return self.vocab.encode(s if s else "-")[:limit]

    def prompt_from_fields(
        self,
        *,
        question: str,
        state: str,
        polarity: int,
        unknown_kind: str = "none",
        source_frame: str = "direct",
        entity: str = "",
        answer_entity: str = "",
        trait: str = "",
        evidence: str = "",
    ) -> list[int]:
        q_ids = self.vocab.encode(f"Q: {_clean_field(question)}")[-self.max_q:]
        pol_s = POL_TO_CODE.get(int(polarity), "0")
        uk_s = _clean_field(unknown_kind) or "none"
        sf_s = _clean_field(source_frame) or "direct"
        st_s = str(state or "UNKNOWN").strip().upper()
        meta_ids = self.vocab.encode(f"S={st_s} P={pol_s} UK={uk_s} SF={sf_s}")

        sep = self.vocab.encode(" | ")
        f_ids = (
            self.vocab.encode("E=") + self._enc_field(entity, self.max_field)
            + sep + self.vocab.encode("A=") + self._enc_field(answer_entity, self.max_field)
            + sep + self.vocab.encode("T=") + self._enc_field(trait, self.max_field)
            + sep + self.vocab.encode("EV=") + self._enc_field(evidence, self.max_ev)
        )
        return [self.turn_a] + q_ids + self.nl + meta_ids + self.nl + f_ids + [self.turn_b]

    def prompt(self, user_text: str, tb: ThoughtBox, registry: Any = None) -> list[int]:
        fields = thoughtbox_to_speech_fields(user_text, tb, registry=registry, version=self.version)
        return self.prompt_from_fields(**fields)

    def target(self, reply: str) -> list[int]:
        clean = str(reply or "").split("\n", 1)[0].strip()
        body = self.vocab.encode(clean)[: self.max_out - 1] if clean else []
        return body + [self.end]


class SpeechRealizer:
    """Runtime wrapper: greedy single-turn verbalization with the speech LoRA active."""

    def __init__(
        self,
        lm: nn.Module,
        vocab: Any,
        adapter: LoRAAdapter,
        device: torch.device,
        *,
        max_new: int | None = None,
        version: int = 1,
    ) -> None:
        self.lm = lm
        self.vocab = vocab
        self.adapter = adapter.to(device).eval()
        self.version = int(version)
        self.max_new = int(max_new) if max_new is not None else (40 if self.version <= 1 else 56)
        self.inp = SpeechInput(vocab, max_out=self.max_new, version=self.version)
        self.device = device

    @torch.no_grad()
    def _decode_raw(self, prompt_ids: list[int]) -> list[int]:
        out: list[int] = []
        ctx = int(getattr(self.lm, "ctx", 512))
        use_kv = getattr(self.lm, "arch", "") == "modern" and hasattr(self.lm, "forward_with_cache")
        with self.adapter.active(self.lm):
            if use_kv:
                logits, kvs, pos = self.lm.forward_with_cache(
                    torch.tensor([prompt_ids[-ctx:]], dtype=torch.long, device=self.device)
                )
                for _ in range(self.max_new):
                    nxt = int(logits.reshape(-1, logits.shape[-1])[-1].float().argmax().item())
                    if nxt in self.inp.stop_ids or pos >= ctx:
                        break
                    out.append(nxt)
                    logits, kvs, pos = self.lm.forward_with_cache(
                        torch.tensor([[nxt]], dtype=torch.long, device=self.device),
                        past_kvs=kvs,
                        pos_offset=pos,
                    )
            else:
                for _ in range(self.max_new):
                    x = torch.tensor([(prompt_ids + out)[-ctx:]], dtype=torch.long, device=self.device)
                    nxt = int(self.lm(x)[0, -1].float().argmax().item())
                    if nxt in self.inp.stop_ids:
                        break
                    out.append(nxt)
        return out

    @torch.no_grad()
    def generate_from_fields(self, **fields: Any) -> str:
        ids = self.inp.prompt_from_fields(**fields)
        out = self._decode_raw(ids)
        return self.vocab.decode(out).split("\n", 1)[0].strip() if out else ""

    @torch.no_grad()
    def generate(self, user_text: str, tb: ThoughtBox, registry: Any = None) -> str:
        ids = self.inp.prompt(user_text, tb, registry=registry)
        out = self._decode_raw(ids)
        return self.vocab.decode(out).split("\n", 1)[0].strip() if out else ""


def speech_lm_loss(
    lm: nn.Module,
    adapter: LoRAAdapter,
    seqs: Sequence[tuple[list[int], list[int]]],
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    *,
    reduction: str = "mean",
) -> torch.Tensor | tuple[torch.Tensor, int]:
    """Teacher-forced loss on target tokens only. `seqs` = [(prompt_ids, target_ids)]."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Unsupported reduction: {reduction!r}")
    full = [p + t for p, t in seqs]
    T = max(len(s) for s in full)
    x = torch.zeros((len(full), T), dtype=torch.long, device=device)
    m = torch.zeros((len(full), T), dtype=torch.bool, device=device)
    for i, ((p, _t), s) in enumerate(zip(seqs, full)):
        x[i, : len(s)] = torch.tensor(s, device=device)
        m[i, len(p) : len(s)] = True
    with adapter.active(lm), torch.autocast(
        device.type, dtype=amp_dtype, enabled=amp_dtype is not None and device.type == "cuda"
    ):
        logits = lm(x[:, :-1])
    tgt = x[:, 1:]
    mask = m[:, 1:]
    if reduction == "sum":
        return F.cross_entropy(logits.float()[mask], tgt[mask], reduction="sum"), int(mask.sum().item())
    return F.cross_entropy(logits.float()[mask], tgt[mask])


def save_speech_realizer(path: Any, adapter: LoRAAdapter, extra: dict[str, Any] | None = None) -> None:
    torch.save(
        {
            "kind": "speech_realizer_lora",
            "adapter_config": adapter.config(),
            "adapter_state": adapter.state_dict(),
            "extra": extra or {},
        },
        path,
    )


def load_speech_realizer(path: Any, lm: nn.Module, vocab: Any, device: torch.device) -> SpeechRealizer:
    blob = torch.load(path, map_location=device, weights_only=True)
    ac = blob["adapter_config"]
    extra = blob.get("extra") or {}
    ver = int(extra.get("version", 1))
    default_max = 40 if ver <= 1 else 56
    adapter = LoRAAdapter(
        lm, ac["layers"], r=ac["r"], alpha=ac["alpha"], dropout=ac["dropout"], targets=ac["targets"]
    )
    adapter.load_state_dict(blob["adapter_state"])
    return SpeechRealizer(
        lm,
        vocab,
        adapter,
        device,
        max_new=int(extra.get("max_new", default_max)),
        version=ver,
    )
