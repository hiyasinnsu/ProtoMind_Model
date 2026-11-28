"""Plan v3.1 fallback R3: word vectors learned by prediction, from own data only (`baby_mind/word_vectors.py`).

Skip-gram with negative sampling over the concept words found in each heard sentence (the
substitutable strings of `TextConceptMind.words_in`): a word's vector is trained to predict the other
words said in the same sentence. No external weights; fixed number of steps so that machine speed
does not change the result. `similarity(a, b)` is the cosine of the learned vectors.
"""

from __future__ import annotations

import random

import torch
from torch import nn


class WordVectors:
    def __init__(self, dim: int = 48, steps: int = 3000, batch: int = 512, neg: int = 5, seed: int = 20261126) -> None:
        self.dim, self.steps, self.batch, self.neg, self.seed = dim, steps, batch, neg, seed
        self.itos: list[str] = []
        self.stoi: dict[str, int] = {}
        self.emb: torch.Tensor | None = None
        self.info: dict = {}

    def train(self, sentences_words: list[list[str]]) -> dict:
        torch.manual_seed(self.seed)
        rng = random.Random(self.seed)
        pairs = []
        counts: dict[str, int] = {}
        for ws in sentences_words:
            ws = sorted(set(ws))
            for w in ws:
                counts[w] = counts.get(w, 0) + 1
            for a in ws:
                for b in ws:
                    if a != b:
                        pairs.append((a, b))
        self.itos = sorted(counts)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        if not pairs:
            return {"pairs": 0}
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        V = len(self.itos)
        inp = nn.Embedding(V, self.dim).to(dev)
        out = nn.Embedding(V, self.dim).to(dev)
        nn.init.uniform_(inp.weight, -0.5 / self.dim, 0.5 / self.dim)
        nn.init.zeros_(out.weight)
        opt = torch.optim.Adam(list(inp.parameters()) + list(out.parameters()), lr=0.01)
        # negative samples drawn by unigram^0.75
        freq = torch.tensor([counts[w] ** 0.75 for w in self.itos], dtype=torch.float)
        freq = freq / freq.sum()
        P = torch.tensor([[self.stoi[a], self.stoi[b]] for a, b in pairs])
        last = float("nan")
        for _ in range(self.steps):
            idx = torch.tensor([rng.randrange(len(P)) for _ in range(self.batch)])
            a, b = P[idx, 0].to(dev), P[idx, 1].to(dev)
            nb = torch.multinomial(freq, self.batch * self.neg, replacement=True).view(self.batch, self.neg).to(dev)
            va = inp(a)
            pos = (va * out(b)).sum(-1)
            negs = torch.bmm(out(nb), va.unsqueeze(-1)).squeeze(-1)
            loss = -(torch.nn.functional.logsigmoid(pos).mean() + torch.nn.functional.logsigmoid(-negs).mean())
            opt.zero_grad(); loss.backward(); opt.step()
            last = float(loss.item())
        e = inp.weight.detach().cpu()
        self.emb = e / e.norm(dim=1, keepdim=True).clamp_min(1e-9)
        self.info = {"words": V, "pairs": len(pairs), "steps": self.steps, "last_loss": last, "device": dev}
        return self.info

    def similarity(self, a: str, b: str) -> float:
        if self.emb is None or a not in self.stoi or b not in self.stoi:
            return 0.0
        return float((self.emb[self.stoi[a]] * self.emb[self.stoi[b]]).sum())
