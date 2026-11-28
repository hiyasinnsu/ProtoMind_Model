"""Phase 7 (Task 7-4) tests: OOD vocab isolation, zero truncations, PUA/Greek invariance, and control-flow execution."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from config import ModelConfigV2
from env_graph.algo_language import (
    CTRL_IF_ELSE,
    CTRL_NO_BODY,
    CTRL_WHILE,
    algo_vocab_dict,
    build_algo_char_vocab,
    encode_algo_text,
    sample_algo_lang_example,
)
from env_graph.algo_world import (
    GUARD_EXISTS,
    GUARD_NOT_FIXED_POINT,
    _build_chain_loop_board,
    _force_graph_for_guard,
    apply_if_branch_gt,
)
from env_graph.compound_language import HELDOUT_GREEK_NAMES, TRAIN_CHUNK_NAMES
from env_graph.concept_world import sample_random_graph
from env_graph.rules import COMP_OOD_RULE_IDS, ID_RULE_IDS, apply_known_rule
from models.algo_language import AlgoSentenceToProgram, decode_to_algo_program
from models.algo_program import execute_algo_program
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.program_language import collate_memory_and_body
from models.protomind_v2 import ProtoMindV2


def test_algo_vocab_isolation_and_zero_truncation() -> None:
    tr_vocab = set(build_algo_char_vocab(split="train"))
    for gc in HELDOUT_GREEK_NAMES:
        assert gc not in tr_vocab, f"Greek char {gc} leaked into train vocab"

    vd = algo_vocab_dict(split="train")
    rng = np.random.default_rng(7401)
    for ct in (CTRL_IF_ELSE, CTRL_WHILE, CTRL_NO_BODY):
        for _ in range(30):
            ex = sample_algo_lang_example(rng, ct, split="heldout", chunk_names_pool=HELDOUT_GREEK_NAMES)
            ids, trunc = encode_algo_text(ex.text, vd, max_len=512)
            assert trunc == 0 and len(ids) <= 250


def test_pua_greek_exact_invariance() -> None:
    vd = algo_vocab_dict(split="train")
    model = AlgoSentenceToProgram(vocab_size=len(vd), d_model=128, d_text=160).eval()
    t1 = "もし種類が0の物体が1つ以上あるなら、『α』を実行する。そうでなければ、『β』を実行する。"
    t2 = "もし種類が0の物体が1つ以上あるなら、『\uE001』を実行する。そうでなければ、『\uE002』を実行する。"
    ids1, rc1, sg1, ag1, sc1, mv1, tr1 = collate_memory_and_body([(["β", "α", "手順A"], t1)], vd, 512, torch.device("cpu"))
    ids2, rc2, sg2, ag2, sc2, mv2, tr2 = collate_memory_and_body([(["\uE002", "\uE001", "手順A"], t2)], vd, 512, torch.device("cpu"))
    assert tr1 == 0 and tr2 == 0
    with torch.no_grad():
        o1 = model(ids1, rc1, sg1, ag1, sc1, mv1)
        o2 = model(ids2, rc2, sg2, ag2, sc2, mv2)
    for k in o1:
        assert torch.allclose(o1[k], o2[k], atol=1e-6), f"Script invariance failed on {k}"


def test_trained_lang_ctrl_swap_redef_and_exec() -> None:
    ck_p = Path("runs/p7_lang_s42/best.pt")
    if not ck_p.exists():
        pytest.skip("runs/p7_lang_s42/best.pt not trained yet")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck2 = torch.load("runs/p2_full_protomind_sess_g15_s42/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(device).eval()
    pm.load_state_dict(ck2["model_state"])

    ck7 = torch.load(ck_p, map_location="cpu", weights_only=False)
    vocab = ck7["vocab"]
    c_bank = ck7["c_bank"].to(device)
    a_bank = ck7["a_bank"].to(device)
    model = AlgoSentenceToProgram(vocab_size=len(vocab), d_model=128, d_text=160).to(device).eval()
    model.load_state_dict(ck7["model_state"])

    # Populate DynamicChunkMemory with two unseen Greek slots α, β
    mem = DynamicChunkMemory(d_model=128)
    r_a = 1 * 14 + 0  # kind=0 -> set_state:0
    r_b = 1 * 14 + 2  # kind=0 -> set_state:2
    r_c = 1 * 14 + 6  # kind=0 -> set_tag:2
    mem.register_chunk("α", [ProgramItem(kind="leaf", z=torch.cat([c_bank[1], a_bank[0]]).cpu())], verify_err=0.0)
    mem.register_chunk("β", [ProgramItem(kind="leaf", z=torch.cat([c_bank[1], a_bank[2]]).cpu())], verify_err=0.0)

    rng = np.random.default_rng(7402)
    x_t, e_t, m_t = _force_graph_for_guard(rng, 2, GUARD_EXISTS, True)
    sent_ab = "もし種類が1の物体が1つ以上あるなら、『α』を実行する。そうでなければ、『β』を実行する。"
    ids, rc, sg, ag, sc, mv, tr = collate_memory_and_body([(mem.slot_names(), sent_ab)], vocab, 512, device)
    assert tr == 0
    with torch.no_grad():
        out = model(ids, rc, sg, ag, sc, mv)
    prog, meta = decode_to_algo_program(out, 0, chunk_mem=mem, c_bank=c_bank, a_bank=a_bank)
    assert meta["ctrl_type"] == CTRL_IF_ELSE and prog is not None
    y_pred, _, st = execute_algo_program(
        pm,
        torch.from_numpy(x_t).long().unsqueeze(0).to(device),
        torch.from_numpy(e_t).long().unsqueeze(0).to(device),
        torch.from_numpy(m_t).bool().unsqueeze(0).to(device),
        prog,
        chunk_mem=mem,
    )
    assert st == "OK" and np.array_equal(y_pred[0].cpu().numpy(), apply_known_rule(r_a, x_t, e_t, m_t))

    # Overwrite α -> r_c and confirm immediate semantic update
    mem.register_chunk("α", [ProgramItem(kind="leaf", z=torch.cat([c_bank[1], a_bank[6]]).cpu())], verify_err=0.0)
    y_over, _, st2 = execute_algo_program(
        pm,
        torch.from_numpy(x_t).long().unsqueeze(0).to(device),
        torch.from_numpy(e_t).long().unsqueeze(0).to(device),
        torch.from_numpy(m_t).bool().unsqueeze(0).to(device),
        prog,
        chunk_mem=mem,
    )
    assert st2 == "OK" and np.array_equal(y_over[0].cpu().numpy(), apply_known_rule(r_c, x_t, e_t, m_t))
