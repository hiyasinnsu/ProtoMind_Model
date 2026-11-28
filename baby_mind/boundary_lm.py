"""Plan v3.1 fallback R1: boundary evidence from character prediction (`baby_mind/boundary_lm.py`).

A small character-level GRU is trained from scratch on the raw text heard so far (no segmentation,
no labels, no external weights). At each position j of a sentence, the entropy of its predicted
next-character distribution is computed: inside a word the next character is predictable, at a word
boundary many continuations are possible. Entropies are turned into boundary probabilities with the
corpus's own mean and spread (logistic of the standardized entropy), and the Bayesian word model
(`segmentation_bayes.BayesSegmenter`) multiplies them in as a second expert:
    log P(segmentation) += sum_{boundaries j} log p_j + sum_{inside positions m} log (1 - p_m)
"""

from __future__ import annotations

import math
import random
import time

import torch
from torch import nn


class _GRU(nn.Module):
    def __init__(self, vocab: int, emb: int = 48, hid: int = 192) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.rnn = nn.GRU(emb, hid, batch_first=True)
        self.out = nn.Linear(hid, vocab)

    def forward(self, x):
        y, _ = self.rnn(self.emb(x))
        return self.out(y)


class CharBoundary:
    """Next-character entropy -> boundary probability, trained only on the heard text."""

    def __init__(self, seed: int = 20261126, steps: int = 600, batch: int = 64) -> None:
        self.seed, self.steps, self.batch = seed, steps, batch
        self.itos = ["\x00", "\x02"]
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.model: _GRU | None = None
        self.mu, self.sd = 0.0, 1.0
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.info: dict = {}

    def train(self, sentences: list[str]) -> dict:
        torch.manual_seed(self.seed)
        rng = random.Random(self.seed)
        sents = [s for s in sentences if len(s) >= 2]
        for s in sents:
            for c in s:
                if c not in self.stoi:
                    self.stoi[c] = len(self.itos)
                    self.itos.append(c)
        self.model = _GRU(len(self.itos)).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=3e-3)
        lossf = nn.CrossEntropyLoss(ignore_index=0)
        t0 = time.time()
        last = float("nan")
        for step in range(self.steps):  # fixed number of steps (machine speed does not change training)
            chunk = [sents[rng.randrange(len(sents))] for _ in range(self.batch)]
            seqs = [[1] + [self.stoi[c] for c in s] for s in chunk]
            L = max(len(q) for q in seqs)
            x = torch.tensor([q + [0] * (L - len(q)) for q in seqs], device=self.device)
            logits = self.model(x[:, :-1])
            loss = lossf(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            last = float(loss.item())
        ents = []
        for s in sents[:2000]:
            ents.extend(self.entropies(s))
        if ents:
            self.mu = sum(ents) / len(ents)
            self.sd = math.sqrt(sum((e - self.mu) ** 2 for e in ents) / len(ents)) or 1.0
        self.info = {"sentences": len(sents), "steps": self.steps, "last_loss": last, "sec": round(time.time() - t0, 1),
                     "device": self.device, "entropy_mean": self.mu, "entropy_sd": self.sd}
        return self.info

    @torch.no_grad()
    def entropies(self, s: str) -> list[float]:
        """Entropy of the next-character prediction after s[:j], for j = 1 .. len(s) - 1."""
        if self.model is None or len(s) < 2:
            return []
        x = torch.tensor([[1] + [self.stoi.get(c, 0) for c in s]], device=self.device)
        lp = torch.log_softmax(self.model(x), -1)[0]  # position t predicts s[t]
        h = (-(lp.exp() * lp).sum(-1)).tolist()
        return h[1:len(s)]  # after s[:1] ... after s[:len-1]

    def boundary_probs(self, s: str) -> list[float]:
        """p_j for a boundary between s[j-1] and s[j], j = 1 .. len(s) - 1."""
        return [1.0 / (1.0 + math.exp(-(h - self.mu) / self.sd)) for h in self.entropies(s)]
