"""Phase 9 (Task 9-1) tests: Disjoint memory bank partitions, non-degenerate causal chains, and absent rules."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from env_graph.assoc_world import ABSENT_RULE_IDS, BASE_ATOMIC_IDS, OOD_DYNAMIC_ATOMIC_IDS
from env_graph.rules import apply_known_rule, find_consistent_single_rules


def test_phase9_rule_partitions_strictly_disjoint() -> None:
    base_s = set(BASE_ATOMIC_IDS)
    ood_s = set(OOD_DYNAMIC_ATOMIC_IDS)
    abs_s = set(ABSENT_RULE_IDS)
    assert len(base_s) == 120
    assert len(ood_s) == 24
    assert len(abs_s) == 28
    assert not (base_s & ood_s)
    assert not (base_s & abs_s)
    assert not (ood_s & abs_s)


def test_phase9_datasets_and_non_degeneracy() -> None:
    d = Path("data_graph/phase9")
    spec = torch.load(d / "memory_bank_spec.pt", weights_only=True)
    n_base = int((spec["origin"] == 0).sum().item())
    n_dyn = int((spec["origin"] == 1).sum().item())
    assert n_base == 148 and n_dyn == 44

    ct = torch.load(d / "coord_train.pt", weights_only=True)
    tr_uids = set(ct["rule_uid"].tolist())
    # Dynamic OOD entries (`rule_uid >= 3000`) NEVER appear in `coord_train`
    assert all(u < 3000 for u in tr_uids)

    # Verify chain_assoc_test episodes are genuine 2-hop chains (non-single, y != A(x), y != B(x))
    ch = torch.load(d / "chain_assoc_test.pt", weights_only=True)
    for i in range(min(30, len(ch["support_x"]))):
        enc = int(ch["target_mem_idx"][i].item())
        ia, ib = enc // 1000, enc % 1000
        ra, rb = BASE_ATOMIC_IDS[ia], BASE_ATOMIC_IDS[ib]
        assert not find_consistent_single_rules(
            ch["support_x"][i].numpy(), ch["support_y"][i].numpy(), ch["support_edges"][i].numpy(), ch["support_mask"][i].numpy()
        )
        for q in range(4):
            qx = ch["query_x"][i, q].numpy()
            qy = ch["query_y"][i, q].numpy()
            qe = ch["query_edges"][i, q].numpy()
            qm = ch["query_mask"][i, q].numpy()
            ya = apply_known_rule(ra, qx, qe, qm)
            yb = apply_known_rule(rb, qx, qe, qm)
            yab = apply_known_rule(rb, ya, qe, qm)
            assert np.array_equal(qy, yab) and np.any(qy != ya) and np.any(qy != yb)
