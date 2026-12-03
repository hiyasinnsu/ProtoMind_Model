"""CPU unit tests for scripts/chat_online_rl.py (OnlinePerturbationRLSession)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from models.branching_units import GrowingUnitTree
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer
from models.protomind_core import ProtoMindCore, ThoughtBox, STATE_KNOWN
from models.thought_lm import ProtoMindLM, ThoughtBoxEmbedder, WorkspaceProjector
from models.unified_agent import UnifiedProtoMindChat, UnsupervisedLanguageStats
from scripts.chat_online_rl import OnlinePerturbationRLSession

ROOT = Path(__file__).resolve().parent.parent


def _make_tiny_agent(tmp_path: Path) -> tuple[UnifiedProtoMindChat, Path]:
    ckpt = ROOT / "runs" / "stage5_pm_v6_0_rl2"
    if not ckpt.exists():
        ckpt = ROOT / "runs" / "stage4_pm_v5_6"
    tok = MinimalSubstitutionTokenizer.load(ckpt / "dynamic_unit_tokenizer.json")
    stats = UnsupervisedLanguageStats.load(ckpt / "lang_stats.json")
    lm = ProtoMindLM(len(tok), d_model=64, n_layers=1, n_heads=2, ctx=128, dropout=0.0)
    emb = ThoughtBoxEmbedder(d_model=64, n_prefix=4, desk_mode=True)
    proj = WorkspaceProjector(d_model=64)
    init_dir = tmp_path / "init_ckpt"
    agent = UnifiedProtoMindChat(tok, lm, emb, proj, ProtoMindCore(), GrowingUnitTree(), stats, device=torch.device("cpu"))
    agent.save(init_dir)
    return agent, init_dir


def test_online_rl_updates_saves_and_separates_statuses_bilingual(tmp_path: Path) -> None:
    agent, init_dir = _make_tiny_agent(tmp_path)
    save_dir = tmp_path / "online_rl_save"

    # Keep track of whether epsilon was positive or negative on agent.metacog.calibration_scale
    base_cal = float(agent.metacog.calibration_scale.item())

    def _fake_respond(user_text: str, **kw) -> tuple[str, ThoughtBox]:
        agent.turn_seq += 1
        agent.history_turns.append((0, user_text.strip()))
        cur_cal = float(agent.metacog.calibration_scale.item())
        is_pos = cur_cal >= base_cal
        if any(ord(c) > 127 for c in user_text):
            rep = "はい、仮説として考えられます。" if is_pos else "分かりません。"
        else:
            rep = "As a hypothesis, that follows cleanly." if is_pos else "I am not sure."
        agent.history_turns.append((1, rep))
        tb = ThoughtBox(speech_act=0, epistemic_state=STATE_KNOWN, meta_class=0, polarity=1)
        return rep, tb

    agent.respond = _fake_respond  # type: ignore[method-assign]

    verdicts: list[dict] = [
        # Turn 1 (JA): candidate matching +sigma reply wins 8.5 vs 5.0 -> update
        {"prefer": "pos", "win": 8.5, "lose": 5.0, "reason": "ja_pos_better"},
        # Turn 2 (EN): candidate matching -sigma reply wins 9.0 vs 5.5 -> update
        {"prefer": "neg", "win": 9.0, "lose": 5.5, "reason": "en_neg_better"},
        # Turn 3: unjudged parse error -> no update
        {"force_raw": {"score_1": 5.0, "score_2": 5.0, "winner": "tie", "reason": "parse_fallback"}},
        # Turn 4: budget cap -> no update
        {"force_raw": {"score_1": 5.0, "score_2": 5.0, "winner": "tie", "reason": "cap_reached"}},
        # Turn 5: tie -> no update
        {"force_raw": {"score_1": 7.5, "score_2": 7.5, "winner": "tie", "reason": "even"}},
    ]
    call_idx = {"i": 0}

    def _mock_judge(scenario, c1, c2, usage, cap_usd):
        v = verdicts[call_idx["i"]]
        call_idx["i"] += 1
        usage["calls"] += 1
        usage["cost_usd"] += 0.0002
        if "force_raw" in v:
            return dict(v["force_raw"])
        want_pos = v["prefer"] == "pos"
        c1_is_pos = ("仮説" in c1["reply"]) or ("hypothesis" in c1["reply"].lower())
        if (want_pos and c1_is_pos) or ((not want_pos) and (not c1_is_pos)):
            return {"score_1": v["win"], "score_2": v["lose"], "winner": "1", "reason": v["reason"]}
        return {"score_1": v["lose"], "score_2": v["win"], "winner": "2", "reason": v["reason"]}

    session = OnlinePerturbationRLSession(
        agent,
        init_dir=init_dir,
        save_dir=save_dir,
        sft_cache=None,
        min_winner_score=6.5,
        min_score_gap=0.5,
        judge_fn=_mock_judge,
        auto_save=True,
    )
    init_mc = {k: v.detach().clone() for k, v in agent.metacog.state_dict().items()}

    # Teach persistent bilingual facts via /teach equivalent before conversing
    session.teach_text("クジラは哺乳類です。Whales are mammals.", doc_id="user_teach")
    assert sum(len(v) for v in agent.core.ltm.claims.values()) >= 2

    r1 = session.step_turn("ペンギンについて推測できますか？")
    assert r1["status"] == "updated" and r1["winner"] == "pos"
    assert r1["updates_applied"] == 1
    assert "仮説" in r1["reply"]
    assert agent.history_turns[-1][1] == r1["reply"]

    # Update base_cal anchor to reflect updated weights for Turn 2
    base_cal = float(agent.metacog.calibration_scale.item())
    r2 = session.step_turn("What can we hypothesize about whales?")
    assert r2["status"] == "updated" and r2["winner"] == "neg"
    assert r2["updates_applied"] == 2
    assert r2["reply"] == "I am not sure."
    assert any(
        (agent.metacog.state_dict()[k] - init_mc[k]).abs().max().item() > 1e-6
        for k in init_mc
    )

    snap_mc = {k: v.detach().clone() for k, v in agent.metacog.state_dict().items()}
    r3 = session.step_turn("異常系テスト")
    assert r3["status"] == "unjudged_error"
    r4 = session.step_turn("上限テスト")
    assert r4["status"] == "cap_reached"
    r5 = session.step_turn("Tie test")
    assert r5["status"] == "tie"
    assert session.updates_applied == 2
    for k in snap_mc:
        assert torch.equal(agent.metacog.state_dict()[k], snap_mc[k])

    # Reset conversation keeping LTM (/new equivalent) and verify save + resume reload
    agent.reset_conversation(clear_memory=False)
    assert len(agent.history_turns) == 0
    assert sum(len(v) for v in agent.core.ltm.claims.values()) >= 2
    session.save()

    assert (save_dir / "model.pt").exists()
    assert (save_dir / "embedder.pt").exists()
    assert (save_dir / "metacog.pt").exists()
    assert (save_dir / "core" / "ltm.json").exists()
    log_lines = (save_dir / "online_rl_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 5
    assert json.loads(log_lines[0])["status"] == "updated"

    reloaded = UnifiedProtoMindChat.load(save_dir, device=torch.device("cpu"))
    assert sum(len(v) for v in reloaded.core.ltm.claims.values()) >= 2
    assert torch.allclose(reloaded.metacog.calibration_scale, agent.metacog.calibration_scale)
