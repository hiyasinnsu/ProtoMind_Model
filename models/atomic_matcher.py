"""1-to-1 atomic proposition matcher (Principles #4 / #7, 2026-12-04 revision).

Compares ONE remembered atomic proposition `(subject, predicate)` with ONE natural-language
clause the user just said (question or statement) and returns how the clause's content relates
to the remembered content:

- `MATCH_SAME`      : the clause states / asks the same content (paraphrase allowed)
- `MATCH_NEGATED`   : the clause states / asks the negation of that content
- `MATCH_EXCLUSIVE` : the clause states / asks an incompatible alternative value
- `MATCH_UNRELATED` : the remembered content does not settle the clause (other property, other subject)
- `MATCH_ENTAILED`  : the remembered content is more specific and implies the clause content (asymmetric; the
                      reverse direction, a clause adding a detail the memory lacks, is UNRELATED). 5-way heads only.

A head carries its own number of relations (`n_match`): 4-way checkpoints (cross_matcher_v1..v3) keep reading as
4-way (never answering ENTAILED), 5-way checkpoints as 5-way. A config without `n_match` is a 4-way checkpoint.

The matcher is polarity-free on the memory side: combining the relation with the stored claim
polarity, inheritance (`is_a` BFS), exception precedence and provenance stay in ProtoMind
(`KnowledgeEngine`). No multi-step reasoning is delegated here.

Input features are hidden states of our own frozen `ProtoMindLM` only (no external encoder,
no borrowed tokenizer). Subject, predicate and clause are encoded separately and told apart by
learned segment embeddings, so no language-specific rendering template is needed.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.protomind_core import (
    MATCH_ENTAILED,
    MATCH_EXCLUSIVE,
    MATCH_NEGATED,
    MATCH_SAME,
    MATCH_UNRELATED,
    N_MATCH,
    verdict_from_probs,
)

SEG_SUBJECT = 0
SEG_PREDICATE = 1
SEG_CLAUSE = 2

MATCH_NAMES = {
    MATCH_SAME: "same",
    MATCH_NEGATED: "negated",
    MATCH_EXCLUSIVE: "exclusive",
    MATCH_UNRELATED: "unrelated",
    MATCH_ENTAILED: "entailed",
}
MATCH_IDS = {v: k for k, v in MATCH_NAMES.items()}
# Number of relations of the checkpoints written before the 5th relation existed (and of a config without `n_match`).
LEGACY_N_MATCH = 4


def _masked_mean_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """`x` (B, T, D), `mask` (B, T) bool -> (B, 2D) masked mean ++ masked max."""
    m = mask.unsqueeze(-1).to(x.dtype)
    denom = m.sum(dim=1).clamp_min(1.0)
    mean = (x * m).sum(dim=1) / denom
    neg = torch.finfo(x.dtype).min
    mx = x.masked_fill(~mask.unsqueeze(-1), neg).max(dim=1).values
    mx = torch.where(mask.any(dim=1, keepdim=True), mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=-1)


class AtomicMatcherHead(nn.Module):
    """Directional cross-attention comparator over frozen LM token states."""

    def __init__(
        self,
        d_model: int = 2048,
        d_hid: int = 256,
        n_heads: int = 4,
        dropout: float = 0.1,
        n_self_layers: int = 0,
        max_pos: int = 256,
        n_match: int = LEGACY_N_MATCH,
    ) -> None:
        super().__init__()
        if n_match not in (LEGACY_N_MATCH, N_MATCH):
            raise ValueError(f"n_match must be {LEGACY_N_MATCH} or {N_MATCH}, got {n_match}")
        self.n_match = int(n_match)
        self.d_model = int(d_model)
        self.d_hid = int(d_hid)
        self.n_heads = int(n_heads)
        self.dropout_p = float(dropout)
        self.n_self_layers = int(n_self_layers)
        self.max_pos = int(max_pos)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_hid)
        self.seg = nn.Embedding(3, self.d_hid)
        # Bidirectional context over each side (the frozen LM states are left-to-right only, so a negation or a
        # question scope at the end of a clause never reaches the words before it without this).
        if self.n_self_layers > 0:
            self.pos = nn.Embedding(self.max_pos, self.d_hid)
            self.mem_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(self.d_hid, self.n_heads, 2 * self.d_hid, dropout, batch_first=True, norm_first=True),
                num_layers=self.n_self_layers,
            )
            self.cl_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(self.d_hid, self.n_heads, 2 * self.d_hid, dropout, batch_first=True, norm_first=True),
                num_layers=self.n_self_layers,
            )
        self.clause_to_memory = nn.MultiheadAttention(self.d_hid, self.n_heads, dropout=dropout, batch_first=True)
        self.memory_to_clause = nn.MultiheadAttention(self.d_hid, self.n_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(16 * self.d_hid, 2 * self.d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * self.d_hid, self.d_hid),
            nn.GELU(),
            nn.Linear(self.d_hid, self.n_match),
        )

    def config(self) -> dict[str, Any]:
        return {"d_model": self.d_model, "d_hid": self.d_hid, "n_heads": self.n_heads, "dropout": self.dropout_p,
                "n_self_layers": self.n_self_layers, "max_pos": self.max_pos, "n_match": self.n_match}

    def _contextualize(self, x: torch.Tensor, mask: torch.Tensor, encoder: nn.Module) -> torch.Tensor:
        t = min(x.shape[1], self.max_pos)
        x = x[:, :t]
        idx = torch.arange(t, device=x.device)
        return encoder(x + self.pos(idx).unsqueeze(0), src_key_padding_mask=~mask[:, :t])

    def forward(
        self,
        mem_h: torch.Tensor,
        mem_seg: torch.Tensor,
        mem_mask: torch.Tensor,
        cl_h: torch.Tensor,
        cl_mask: torch.Tensor,
    ) -> torch.Tensor:
        """`mem_h` (B, Tm, D) subject++predicate states, `cl_h` (B, Tc, D) clause states -> logits (B, n_match)."""
        m = self.drop(self.proj(self.in_norm(mem_h.float()))) + self.seg(mem_seg)
        seg_cl = torch.full(cl_h.shape[:2], SEG_CLAUSE, dtype=torch.long, device=cl_h.device)
        c = self.drop(self.proj(self.in_norm(cl_h.float()))) + self.seg(seg_cl)
        if self.n_self_layers > 0:
            m = self._contextualize(m, mem_mask, self.mem_encoder)
            c = self._contextualize(c, cl_mask, self.cl_encoder)
            mem_mask = mem_mask[:, : m.shape[1]]
            cl_mask = cl_mask[:, : c.shape[1]]
        c_att, _ = self.clause_to_memory(c, m, m, key_padding_mask=~mem_mask, need_weights=False)
        m_att, _ = self.memory_to_clause(m, c, c, key_padding_mask=~cl_mask, need_weights=False)
        c_cmp = torch.cat([c, c_att, c - c_att, c * c_att], dim=-1)
        m_cmp = torch.cat([m, m_att, m - m_att, m * m_att], dim=-1)
        feat = torch.cat([_masked_mean_max(c_cmp, cl_mask), _masked_mean_max(m_cmp, mem_mask)], dim=-1)
        return self.mlp(feat)


def pad_states(seqs: Sequence[torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """List of (T_i, D) -> padded (B, T, D) and bool mask (B, T). Empty sequences get one zero slot."""
    d = int(seqs[0].shape[-1]) if seqs else 1
    t_max = max(1, max((int(s.shape[0]) for s in seqs), default=1))
    out = torch.zeros(len(seqs), t_max, d, device=device, dtype=torch.float32)
    mask = torch.zeros(len(seqs), t_max, dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        n = int(s.shape[0])
        if n:
            out[i, :n] = s.to(device=device, dtype=torch.float32)
            mask[i, :n] = True
        else:
            mask[i, 0] = True
    return out, mask


def build_memory_side(
    subj_states: Sequence[torch.Tensor],
    pred_states: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate subject and predicate token states with segment ids."""
    seqs: list[torch.Tensor] = []
    segs: list[torch.Tensor] = []
    for s, p in zip(subj_states, pred_states):
        seqs.append(torch.cat([s, p], dim=0))
        segs.append(
            torch.cat(
                [
                    torch.full((int(s.shape[0]),), SEG_SUBJECT, dtype=torch.long),
                    torch.full((int(p.shape[0]),), SEG_PREDICATE, dtype=torch.long),
                ]
            )
        )
    h, mask = pad_states(seqs, device)
    seg = torch.zeros(mask.shape, dtype=torch.long, device=device)
    for i, sg in enumerate(segs):
        if sg.numel():
            seg[i, : sg.numel()] = sg.to(device)
    return h, seg, mask


class LMStateCache:
    """Frozen-LM token states per text, LRU-cached (texts are encoded in isolation)."""

    def __init__(self, lm: nn.Module, vocab: Any, device: torch.device, max_items: int = 8192) -> None:
        self.lm = lm
        self.vocab = vocab
        self.device = device
        self.max_items = int(max_items)
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()

    @torch.no_grad()
    def states(self, text: str) -> torch.Tensor:
        key = text or ""
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        stripped = key.strip()
        ids = self.vocab.encode(stripped) if stripped else []
        d_model = int(getattr(self.lm, "d_model", 1))
        if not ids:
            st = torch.zeros(0, d_model, dtype=torch.float16)
        else:
            ctx_lim = int(getattr(self.lm, "ctx", 512))
            x = torch.tensor(ids[:ctx_lim], dtype=torch.long, device=self.device).unsqueeze(0)
            st = self.lm.encode_hidden(x).squeeze(0).to(dtype=torch.float16, device="cpu")
        self._cache[key] = st
        if len(self._cache) > self.max_items:
            self._cache.popitem(last=False)
        return st


def floor_settling(probs: torch.Tensor, min_confidence: float) -> list[tuple[int, float]]:
    """argmax relation per row; a SETTLING relation (same / negated / exclusive / entailed) whose probability is below
    `min_confidence` is read as `MATCH_UNRELATED` (returned with the unrelated probability). Language-independent:
    it only looks at the matcher's own probabilities. `min_confidence` <= 0 keeps the plain argmax. Works for any
    head width (4-way rows never contain ENTAILED)."""
    p_max, idx = probs.max(dim=-1)
    out: list[tuple[int, float]] = []
    for row, r, pm in zip(probs.tolist(), idx.tolist(), p_max.tolist()):
        ri, pf = int(r), float(pm)
        if min_confidence > 0.0 and ri != MATCH_UNRELATED and pf < min_confidence:
            out.append((MATCH_UNRELATED, float(row[MATCH_UNRELATED])))
        else:
            out.append((ri, pf))
    return out


class NeuralAtomicMatcher:
    """Runtime matcher used by `KnowledgeEngine.atomic_matcher` (`relate_many` protocol)."""

    def __init__(self, head: AtomicMatcherHead, lm: nn.Module, vocab: Any, device: torch.device, *, batch_size: int = 128,
                 min_confidence: float = 0.0) -> None:
        self.head = head.to(device).eval()
        self.device = device
        self.cache = LMStateCache(lm, vocab, device)
        self.batch_size = int(batch_size)
        self.min_confidence = float(min_confidence)

    @torch.no_grad()
    def relate_many_probs(self, atoms: Sequence[tuple[str, str]], clause: str) -> list[list[float]]:
        """`atoms` = [(subject_surface, predicate_surface)], `clause` = raw user clause -> softmax probability rows."""
        if not atoms:
            return []
        cl = self.cache.states(clause)
        out: list[list[float]] = []
        for i in range(0, len(atoms), self.batch_size):
            chunk = atoms[i : i + self.batch_size]
            subj = [self.cache.states(s) for s, _ in chunk]
            pred = [self.cache.states(p) for _, p in chunk]
            mem_h, mem_seg, mem_mask = build_memory_side(subj, pred, self.device)
            cl_h, cl_mask = pad_states([cl] * len(chunk), self.device)
            probs = F.softmax(self.head(mem_h, mem_seg, mem_mask, cl_h, cl_mask), dim=-1)
            out.extend(probs.tolist())
        return out

    @torch.no_grad()
    def relate_many(self, atoms: Sequence[tuple[str, str]], clause: str) -> list[tuple[int, float]]:
        """`atoms` = [(subject_surface, predicate_surface)], `clause` = raw user clause -> [(relation, prob)]."""
        prob_rows = self.relate_many_probs(atoms, clause)
        if not prob_rows:
            return []
        return floor_settling(torch.tensor(prob_rows, dtype=torch.float32), self.min_confidence)


def load_atomic_matcher(path: Any, lm: nn.Module, vocab: Any, device: torch.device, *,
                        min_confidence: float | None = None) -> Any:
    """`min_confidence` None -> the value stored in the checkpoint's `extra` (selected on dev), else 0.0."""
    blob = torch.load(path, map_location=device, weights_only=True)
    if blob.get("kind") == "cross_encoder_lora":
        return load_cross_encoder(blob, lm, vocab, device, min_confidence=min_confidence)
    floor = float((blob.get("extra") or {}).get("min_confidence", 0.0)) if min_confidence is None else float(min_confidence)
    cfg = dict(blob["config"])
    cfg.setdefault("n_match", int(blob["state_dict"][_head_out_key(blob["state_dict"])].shape[0]))
    head = AtomicMatcherHead(**cfg)
    head.load_state_dict(blob["state_dict"])
    return NeuralAtomicMatcher(head, lm, vocab, device, min_confidence=floor)


def _head_out_key(state: dict) -> str:
    """Key of the final (relation) layer weight of an `AtomicMatcherHead` state dict."""
    keys = [k for k in state if k.startswith("mlp.") and k.endswith(".weight")]
    return max(keys, key=lambda k: int(k.split(".")[1]))


def save_atomic_matcher(path: Any, head: AtomicMatcherHead, extra: dict | None = None) -> None:
    torch.save({"config": head.config(), "state_dict": head.state_dict(), "extra": extra or {}}, path)


def iter_relation_names(ids: Iterable[int]) -> list[str]:
    return [MATCH_NAMES.get(int(i), "?") for i in ids]


# ---------------------------------------------------------------------------------------------------------------
# Cross-encoder matcher on our own ProtoMindLM with a DETACHABLE LoRA adapter (2026-12-04, goal "cross-encoder").
#
# The remembered atom and the user's clause are read as ONE sequence by the LM itself
#   clause  SEP  subject  SEP  predicate          (SEP = the newline unit, language-neutral)
# so every clause token can attend to the atom and the last position sees both. Matching-only LoRA deltas are
# patched onto the upper blocks' linear layers ONLY inside `LoRAAdapter.active(...)`; outside that context the
# base LM modules are untouched, so speech generation is bit-for-bit the base model (tested).
# ---------------------------------------------------------------------------------------------------------------

import contextlib
import math as _math

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
N_NLI = 3  # entailment / neutral / contradiction (NLI order used by the training data builder)
NLI_NAMES = ("entailment", "neutral", "contradiction")


class LoRADelta(nn.Module):
    def __init__(self, d_in: int, d_out: int, r: int, alpha: float, dropout: float) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.empty(r, d_in))
        self.B = nn.Parameter(torch.zeros(d_out, r))
        nn.init.kaiming_uniform_(self.A, a=_math.sqrt(5))
        self.scale = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.drop(x) @ self.A.t().to(x.dtype)) @ self.B.t().to(x.dtype) * self.scale


class LoRAAdapter(nn.Module):
    """LoRA deltas for the linear layers of the upper `layers` of `lm.blocks`, applied only while active."""

    def __init__(self, lm: nn.Module, layers: Sequence[int], r: int = 16, alpha: float = 32.0, dropout: float = 0.05,
                 targets: Sequence[str] = LORA_TARGETS) -> None:
        super().__init__()
        self.layers = [int(i) for i in layers]
        self.r, self.alpha, self.dropout_p = int(r), float(alpha), float(dropout)
        self.targets = tuple(targets)
        self.deltas = nn.ModuleDict()
        for li in self.layers:
            blk = lm.blocks[li]
            for t in self.targets:
                lin = getattr(blk, t)
                self.deltas[f"{li}__{t}"] = LoRADelta(lin.in_features, lin.out_features, self.r, self.alpha, self.dropout_p)

    def config(self) -> dict[str, Any]:
        return {"layers": self.layers, "r": self.r, "alpha": self.alpha, "dropout": self.dropout_p, "targets": list(self.targets)}

    @contextlib.contextmanager
    def active(self, lm: nn.Module):
        # (module, instance-level forward that was there before) -- restored in reverse order on exit, so another
        # adapter that is already active on the same module (e.g. the reading extractor's LoRA) keeps its patch when
        # this context ends, and the class method is back once every context has ended.
        patched: list[tuple[nn.Module, Any]] = []
        try:
            for key, delta in self.deltas.items():
                li, t = key.split("__")
                mod = getattr(lm.blocks[int(li)], t)
                prev = mod.__dict__.get("forward")
                base_forward = mod.forward

                def _fwd(x, _base=base_forward, _d=delta):
                    return _base(x) + _d(x)

                mod.forward = _fwd  # instance attribute shadows the class method only inside this context
                patched.append((mod, prev))
            yield
        finally:
            for mod, prev in reversed(patched):
                if prev is None:
                    mod.__dict__.pop("forward", None)
                else:
                    mod.__dict__["forward"] = prev


class CrossEncoderHeads(nn.Module):
    def __init__(self, d_model: int, d_hid: int = 512, dropout: float = 0.1, n_match: int = LEGACY_N_MATCH) -> None:
        super().__init__()
        if n_match not in (LEGACY_N_MATCH, N_MATCH):
            raise ValueError(f"n_match must be {LEGACY_N_MATCH} or {N_MATCH}, got {n_match}")
        self.d_model, self.d_hid, self.dropout_p, self.n_match = int(d_model), int(d_hid), float(dropout), int(n_match)
        self.norm = nn.LayerNorm(2 * self.d_model)
        self.trunk = nn.Sequential(nn.Linear(2 * self.d_model, self.d_hid), nn.GELU(), nn.Dropout(dropout))
        self.atomic = nn.Linear(self.d_hid, self.n_match)
        self.nli = nn.Linear(self.d_hid, N_NLI)

    def config(self) -> dict[str, Any]:
        return {"d_model": self.d_model, "d_hid": self.d_hid, "dropout": self.dropout_p, "n_match": self.n_match}

    def forward(self, h: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`h` (B, T, D) final LM states (right padded), `lengths` (B,) -> (atomic logits, nli logits)."""
        idx = (lengths - 1).clamp_min(0)
        last = h[torch.arange(h.shape[0], device=h.device), idx]
        mask = (torch.arange(h.shape[1], device=h.device).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(-1).to(h.dtype)
        mean = (h * mask).sum(dim=1) / lengths.clamp_min(1).unsqueeze(1).to(h.dtype)
        z = self.trunk(self.norm(torch.cat([last, mean], dim=-1).float()))
        return self.atomic(z), self.nli(z)


class CrossEncoderInput:
    """Builds `clause SEP subject SEP predicate` (or `hypothesis SEP premise`) id sequences."""

    def __init__(self, vocab: Any, sep_text: str = "\n", max_clause: int = 96, max_subject: int = 24,
                 max_predicate: int = 48, max_premise: int = 96) -> None:
        self.vocab = vocab
        self.sep = list(vocab.encode(sep_text))
        self.max_clause, self.max_subject, self.max_predicate, self.max_premise = max_clause, max_subject, max_predicate, max_premise
        self._cache: dict[str, list[int]] = {}

    def _ids(self, text: str, cap: int) -> list[int]:
        key = f"{cap}\x00{text}"
        hit = self._cache.get(key)
        if hit is None:
            t = " ".join((text or "").split("\n")).strip()
            hit = list(self.vocab.encode(t))[:cap] if t else []
            if len(self._cache) < 200000:
                self._cache[key] = hit
        return hit

    def atomic(self, clause: str, subject: str, predicate: str) -> list[int]:
        return self._ids(clause, self.max_clause) + self.sep + self._ids(subject, self.max_subject) + self.sep + self._ids(predicate, self.max_predicate)

    def nli(self, premise: str, hypothesis: str) -> list[int]:
        return self._ids(hypothesis, self.max_clause) + self.sep + self._ids(premise, self.max_premise)


# Mixed precision for the cross-encoder: None = fp32 (default; fp16 was ~6x slower on the local GTX 1660 Super).
# A training run on a bf16-capable GPU sets this to torch.bfloat16.
CROSS_AMP_DTYPE: Any = None


def run_cross_encoder(lm: nn.Module, adapter: LoRAAdapter, heads: CrossEncoderHeads, seqs: Sequence[list[int]],
                      device: torch.device, *, amp: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    # fp32 by default: on the local GTX 1660 Super the fp16 path measured ~6x SLOWER than fp32 (1.14 s vs 6.7 s for
    # 120 x 30 units), so mixed precision is opt-in only.
    lengths = torch.tensor([max(1, len(s)) for s in seqs], dtype=torch.long, device=device)
    x = torch.zeros(len(seqs), int(lengths.max().item()), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        if s:
            x[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    amp_dtype = CROSS_AMP_DTYPE if CROSS_AMP_DTYPE is not None else (torch.float16 if amp else None)
    with adapter.active(lm), torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                                            enabled=amp_dtype is not None and device.type == "cuda"):
        h = lm.encode_hidden(x)
    return heads(h, lengths)


class CrossEncoderAtomicMatcher:
    """Runtime matcher (`relate_many` protocol) backed by the LM + detachable LoRA + heads."""

    def __init__(self, lm: nn.Module, vocab: Any, adapter: LoRAAdapter, heads: CrossEncoderHeads, device: torch.device,
                 *, batch_size: int = 48, min_confidence: float = 0.0) -> None:
        self.lm = lm
        self.adapter = adapter.to(device).eval()
        self.heads = heads.to(device).eval()
        self.inp = CrossEncoderInput(vocab)
        self.device = device
        self.batch_size = int(batch_size)
        self.min_confidence = float(min_confidence)

    @torch.no_grad()
    def relate_many_probs(self, atoms: Sequence[tuple[str, str]], clause: str) -> list[list[float]]:
        if not atoms:
            return []
        out: list[list[float]] = []
        for i in range(0, len(atoms), self.batch_size):
            chunk = atoms[i : i + self.batch_size]
            seqs = [self.inp.atomic(clause, s, p) for s, p in chunk]
            logits, _ = run_cross_encoder(self.lm, self.adapter, self.heads, seqs, self.device)
            probs = F.softmax(logits.float(), dim=-1)
            out.extend(probs.tolist())
        return out

    @torch.no_grad()
    def relate_many(self, atoms: Sequence[tuple[str, str]], clause: str) -> list[tuple[int, float]]:
        prob_rows = self.relate_many_probs(atoms, clause)
        if not prob_rows:
            return []
        return floor_settling(torch.tensor(prob_rows, dtype=torch.float32), self.min_confidence)


def save_cross_encoder(path: Any, adapter: LoRAAdapter, heads: CrossEncoderHeads, extra: dict | None = None) -> None:
    torch.save({"kind": "cross_encoder_lora", "adapter_config": adapter.config(), "adapter_state": adapter.state_dict(),
                "heads_config": heads.config(), "heads_state": heads.state_dict(), "extra": extra or {}}, path)


def cross_heads_config(blob: dict) -> dict[str, Any]:
    """Heads config of a saved cross-encoder; a config written before `n_match` existed gets it from the weights."""
    cfg = dict(blob["heads_config"])
    cfg.setdefault("n_match", int(blob["heads_state"]["atomic.weight"].shape[0]))
    return cfg


def load_cross_encoder(blob: dict, lm: nn.Module, vocab: Any, device: torch.device, *,
                       min_confidence: float | None = None) -> CrossEncoderAtomicMatcher:
    if min_confidence is None:
        min_confidence = (blob.get("extra") or {}).get("min_confidence", 0.0)
    ac = blob["adapter_config"]
    adapter = LoRAAdapter(lm, ac["layers"], r=ac["r"], alpha=ac["alpha"], dropout=ac["dropout"], targets=ac["targets"])
    adapter.load_state_dict(blob["adapter_state"])
    heads = CrossEncoderHeads(**cross_heads_config(blob))
    heads.load_state_dict(blob["heads_state"])
    return CrossEncoderAtomicMatcher(lm, vocab, adapter, heads, device, min_confidence=min_confidence)


def init_cross_encoder_from(blob: dict, adapter: LoRAAdapter, heads: CrossEncoderHeads) -> dict[str, Any]:
    """Continue training from a saved cross-encoder (`--init-from`).

    The adapter must have the same layers and rank (ValueError otherwise). The relation head may be WIDER than the
    saved one (4-way v3 -> 5-way): the saved rows 0..n_old-1 are copied unchanged and the new rows (ENTAILED) keep the
    fresh initialisation of `heads`. A narrower head than the saved one is refused (relations would be dropped)."""
    ac = blob["adapter_config"]
    if list(ac["layers"]) != list(adapter.layers) or int(ac["r"]) != int(adapter.r):
        raise ValueError(f"--init-from has layers={ac['layers']} r={ac['r']}, run asks layers={adapter.layers} r={adapter.r}")
    adapter.load_state_dict(blob["adapter_state"])
    state = dict(blob["heads_state"])
    n_old = int(state["atomic.weight"].shape[0])
    n_new = int(heads.n_match)
    if n_old > n_new:
        raise ValueError(f"--init-from has a {n_old}-way relation head, run asks a narrower {n_new}-way head")
    if n_old < n_new:
        w = heads.atomic.weight.detach().clone()
        b = heads.atomic.bias.detach().clone()
        w[:n_old] = state["atomic.weight"].to(w.dtype)
        b[:n_old] = state["atomic.bias"].to(b.dtype)
        state["atomic.weight"], state["atomic.bias"] = w, b
    heads.load_state_dict(state)
    return {"n_match_from": n_old, "n_match_to": n_new, "expanded": n_old < n_new}
