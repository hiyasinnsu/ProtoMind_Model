"""A small character-level language model trained from scratch as the "mouth" (Phase 12 v3 stage 6b).

No external weights. Trained only on the parents' speech / descriptions the mind heard.
The mouth never decides WHAT to say: `rephrase(content, mind)` samples alternative endings for a
sentence chosen by the cognitive layer and keeps only candidates that the mind's own alternation
learner judges to carry the same content ("same" / "paraphrase"); among those the most fluent one
(lowest per-character negative log-likelihood) is returned. If none survives, the content is
returned unchanged.
"""

from __future__ import annotations

import math
import random
import time

import torch
from torch import nn

from baby_mind.char_alternation import clean_text

BOS, EOS, PAD = "\x02", "\x03", "\x00"


class _GRULM(nn.Module):
    def __init__(self, vocab: int, emb: int = 64, hid: int = 256) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.rnn = nn.GRU(emb, hid, batch_first=True)
        self.out = nn.Linear(hid, vocab)

    def forward(self, x, h=None):
        y, h = self.rnn(self.emb(x), h)
        return self.out(y), h


class CharMouth:
    def __init__(self, seed: int = 20261126) -> None:
        self.seed = seed
        self.itos: list[str] = [PAD, BOS, EOS]
        self.stoi: dict[str, int] = {c: i for i, c in enumerate(self.itos)}
        self.model: _GRULM | None = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.train_info: dict = {}

    def _enc(self, s: str) -> list[int]:
        return [self.stoi.get(c, 0) for c in s]

    def train(self, sentences: list[str], *, epochs: int = 4, max_sec: float = 240.0, batch: int = 64) -> dict:
        torch.manual_seed(self.seed)
        rng = random.Random(self.seed)
        sents = [clean_text(s) for s in sentences if clean_text(s)]
        for s in sents:
            for c in s:
                if c not in self.stoi:
                    self.stoi[c] = len(self.itos)
                    self.itos.append(c)
        self.model = _GRULM(len(self.itos)).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=2e-3)
        lossf = nn.CrossEntropyLoss(ignore_index=0)
        t0, steps, last = time.time(), 0, float("nan")
        for ep in range(epochs):
            rng.shuffle(sents)
            for i in range(0, len(sents), batch):
                chunk = sents[i:i + batch]
                seqs = [[1] + self._enc(s) + [2] for s in chunk]
                L = max(len(q) for q in seqs)
                x = torch.tensor([q + [0] * (L - len(q)) for q in seqs], device=self.device)
                logits, _ = self.model(x[:, :-1])
                loss = lossf(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
                opt.zero_grad(); loss.backward(); opt.step()
                steps += 1; last = float(loss.item())
                if time.time() - t0 > max_sec:
                    break
            if time.time() - t0 > max_sec:
                break
        self.train_info = {"sentences": len(sents), "vocab": len(self.itos), "steps": steps, "last_loss": last,
                           "sec": round(time.time() - t0, 1), "device": self.device, "epochs_done": ep + 1}
        return self.train_info

    @torch.no_grad()
    def nll(self, s: str) -> float:
        s = clean_text(s)
        if not s or self.model is None:
            return float("inf")
        x = torch.tensor([[1] + self._enc(s) + [2]], device=self.device)
        logits, _ = self.model(x[:, :-1])
        lp = torch.log_softmax(logits, -1)[0, torch.arange(x.size(1) - 1), x[0, 1:]]
        return float(-lp.mean().item())

    @torch.no_grad()
    def sample_continuations(self, prefix: str, n: int = 8, max_len: int = 10, temp: float = 0.8) -> list[str]:
        g = torch.Generator(device="cpu").manual_seed(self.seed + len(prefix))
        out = []
        for _ in range(n):
            x = torch.tensor([[1] + self._enc(prefix)], device=self.device)
            logits, h = self.model(x)
            s = prefix
            for _ in range(max_len):
                p = torch.softmax(logits[0, -1] / temp, -1).cpu()
                k = int(torch.multinomial(p, 1, generator=g).item())
                if k == 2 or k == 0:
                    break
                s += self.itos[k]
                logits, h = self.model(torch.tensor([[k]], device=self.device), h)
            out.append(s)
        return out

    def rephrase(self, content: str, mind) -> str:
        content = clean_text(content)
        if self.model is None or len(content) < 3:
            return content
        cands = {content}
        for k in range(1, min(4, len(content) - 1) + 1):
            cands.update(self.sample_continuations(content[:-k]))
        ok = [c for c in cands if c == content or mind.alt.compare(content, c)["verdict"] in ("same", "paraphrase")]
        return min(ok, key=lambda c: (self.nll(c), c)) if ok else content
