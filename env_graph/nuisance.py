"""Phase 2.5: 無視すべき変化（雑音）を、生成済みのエピソードに後から加える。

既存の生成器（`generator.py`）と `full` データは変更しない。雑音は例（support の出力側 `support_y`）にだけ加え、
クエリの正解（`query_y`）と確認用の問題（clarify）には加えない（完全一致の上限を 1 に保つため）。

雑音の種類（Phase 3 で言葉を対応づけられる単位）:
- "jitter"（揺らぎ）: ルールで変化しない物体の ENERGY を ±1 だけずらす（0〜3 の範囲内）。
- "misread"（読み違い）: ルールで変化しない物体の TAG を、別の値に置き換える。

どちらも「ルールで変化しない物体」（入力と出力が全属性で一致する物体）にだけ加える。ルールが変える物体には加えない。
雑音を入れた位置は `support_noise`（K, N, 属性）に記録する。これは読み取り検査などの分析専用で、学習の損失には使わない。
"""
from __future__ import annotations

import numpy as np
import torch

from env_graph.concept_world import ATTR_CARD, ATTR_ENERGY, ATTR_TAG
from env_graph.rules import NUM_KNOWN_RULES, apply_all_known_rules_vec

NOISE_KINDS = ("jitter", "misread")


def add_support_nuisance(
    split: dict[str, torch.Tensor],
    rng: np.random.Generator,
    n_noisy_pairs: int = 1,
    kinds: tuple[str, ...] = NOISE_KINDS,
    meta_labels: tuple[int, ...] | None = None,
) -> dict[str, torch.Tensor]:
    """各エピソードで、例のうち `n_noisy_pairs` 組を選び、それぞれ 1 か所に雑音を加えた新しい split を返す。

    meta_labels を指定すると、そのメタラベルのエピソードにだけ加える（None ならすべて）。
    変化しない物体が 1 つもない例には加えない（その場合は記録上も雑音なし）。
    """
    sx = split["support_x"].numpy()
    sy = split["support_y"].numpy().copy()
    sm = split["support_mask"].numpy()
    meta = split["meta_label"].numpy()
    B, K, N, A = sy.shape
    noise = np.zeros((B, K, N, A), dtype=np.bool_)
    for b in range(B):
        if meta_labels is not None and int(meta[b]) not in meta_labels:
            continue
        pairs = rng.permutation(K)[:n_noisy_pairs]
        for k in pairs:
            active = sm[b, k].astype(bool)
            unchanged = np.where(active & (sx[b, k] == sy[b, k]).all(-1))[0]
            if len(unchanged) == 0:
                continue
            v = int(unchanged[rng.integers(0, len(unchanged))])
            kind = kinds[int(rng.integers(0, len(kinds)))]
            if kind == "jitter":
                e = int(sy[b, k, v, ATTR_ENERGY])
                cands = [x for x in (e - 1, e + 1) if 0 <= x < ATTR_CARD]
                sy[b, k, v, ATTR_ENERGY] = cands[int(rng.integers(0, len(cands)))]
                noise[b, k, v, ATTR_ENERGY] = True
            else:
                t = int(sy[b, k, v, ATTR_TAG])
                cands = [x for x in range(ATTR_CARD) if x != t]
                sy[b, k, v, ATTR_TAG] = cands[int(rng.integers(0, len(cands)))]
                noise[b, k, v, ATTR_TAG] = True
    out = dict(split)
    out["support_y"] = torch.from_numpy(sy).to(split["support_y"].dtype)
    out["support_noise"] = torch.from_numpy(noise)
    return out


def find_tolerant_rules(
    support_x: np.ndarray,
    support_y: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
    max_noisy_pairs: int = 1,
) -> list[int]:
    """雑音を許す全探索: 各ルールについて、例の出力とのずれが「雑音として説明できる」範囲に収まるかを調べる。

    ずれが雑音として説明できる = その例でずれているのは 1 物体の 1 属性だけで、その物体はルールでは変化しない物体であり、
    ずれが ENERGY の ±1 か TAG の置き換えである。ずれのある例は全体で `max_noisy_pairs` 組まで。
    """
    K = support_x.shape[0]
    ok = np.ones((NUM_KNOWN_RULES,), dtype=bool)
    n_dev = np.zeros((NUM_KNOWN_RULES,), dtype=np.int64)
    for k in range(K):
        preds = apply_all_known_rules_vec(support_x[k], edges[k], node_mask[k])   # (R, N, A)
        act = node_mask[k].astype(bool)[None, :, None]
        diff = (preds != support_y[k][None]) & act                               # (R, N, A)
        n_diff = diff.sum(axis=(1, 2))
        exact = n_diff == 0
        one = n_diff == 1
        tol = np.zeros_like(exact)
        for r in np.flatnonzero(one & ok):
            v, a = (int(i) for i in np.argwhere(diff[r])[0])
            unchanged_by_rule = bool((preds[r, v] == support_x[k, v]).all())
            if not unchanged_by_rule:
                continue
            if a == ATTR_ENERGY and abs(int(preds[r, v, a]) - int(support_y[k, v, a])) == 1:
                tol[r] = True
            elif a == ATTR_TAG:
                tol[r] = True
        ok &= exact | tol
        n_dev += (~exact) & tol
        if not ok.any():
            return []
    ok &= n_dev <= max_noisy_pairs
    return [int(r) for r in np.flatnonzero(ok)]
