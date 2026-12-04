"""ProtoMind の思考を外側から記録する仕組み（本体のファイルは一切変更しない）。

読み込んだ `UnifiedProtoMindChat` の関数を、実行時に包み直して呼び出しを記録する。
記録するのは次の段階:

1. 聞き取り: 統計・ニューラルの抜き出し結果（命題）
2. 判断: 思考の中心 `KnowledgeEngine.process` が返す ThoughtBox
3. 記憶の検索: `LongTermMemory` の公開関数の呼び出しと結果
4. 思考ループ: `IterativeConceptualEngine.run` の結果、`ReflectiveVerifier.verify` の判定
5. 発話: 作業机に載せた ThoughtBox、生成した候補文

`detach()` で包みを外せば、本体は元どおりに動く。記録はメモリ上だけに持ち、ファイルには書かない。
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import threading
import time
from collections import Counter, deque
from typing import Any

import torch
import torch.nn.functional as F

import models.unified_agent as ua_mod
from models.conceptual_loop import (
    ConceptualLoopResult,
    IterativeConceptualEngine,
    ScratchpadItem,
)
from models.protomind_core import (
    ACT_ASK_WH,
    ACT_ASK_YN,
    ACT_ASSERT,
    ACT_INVITE,
    ACT_REVISE,
    ACT_SOCIAL,
    REL_IS_A,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_REVISED,
    STATE_SOCIAL,
    STATE_UNKNOWN,
    ClaimRecord,
    Proposition,
    ThoughtBox,
)
from models.reflective_logic import InducedRule, ReflectiveVerifier

STATE_NAMES = {
    STATE_KNOWN: "既知",
    STATE_DERIVED: "導出",
    STATE_UNKNOWN: "不明",
    STATE_CONTRADICTORY: "矛盾",
    STATE_ACCEPT: "受け入れ",
    STATE_REVISED: "修正",
    STATE_SOCIAL: "社交",
}
ACT_NAMES = {
    ACT_ASSERT: "主張",
    ACT_ASK_YN: "はい/いいえの問い",
    ACT_ASK_WH: "疑問詞の問い",
    ACT_SOCIAL: "社交",
    ACT_REVISE: "訂正",
    ACT_INVITE: "誘い",
}

# 引数名から「概念」「要素」を見分けて、番号を名前に直す（表示専用）
CONCEPT_PARAMS = {
    "entity_id",
    "ent_id",
    "cid",
    "concept_id",
    "target_entity_id",
    "target_id",
    "src_entity",
    "entity",
    "goal_entity_id",
}
ELEMENT_PARAMS = {
    "element_id",
    "el_id",
    "eid",
    "element",
    "goal_element_id",
    "src_el",
    "dst_el",
    "exclude_element",
}

CONCEPT_LIST_PARAMS = {"candidate_entities", "self_entity_ids"}

# 引数名の日本語（表示専用。載っていない名前はそのまま出す）
PARAM_JA = {
    "entity_id": "対象",
    "ent_id": "対象",
    "cid": "概念",
    "concept_id": "概念",
    "target_entity_id": "相手",
    "target_id": "相手",
    "element_id": "性質",
    "el_id": "性質",
    "eid": "性質",
    "element": "性質",
    "polarity": "極性",
    "expected_pol": "期待する極性",
    "prop": "命題",
    "rec": "記憶",
    "text": "文",
    "user_text": "発話",
    "doc_id": "文書",
    "speaker_id": "話者",
    "turn_id": "ターン",
    "silent": "黙読",
    "goal_entity_id": "目標の対象",
    "goal_element_id": "目標の性質",
    "goal_polarity": "目標の極性",
    "layer": "記憶の層",
    "active_only": "有効なものだけ",
    "tokens": "語のかけら",
    "surface": "表記",
    "candidate_entities": "候補の概念",
    "self_entity_ids": "自分を指す概念",
    "exclude_element": "除く性質",
    "min_confirmations": "必要な確認の回数",
    "min_surprise": "必要な驚きの強さ",
    "pending_conflict": "保留中の食い違い",
    "max_depth": "たどる深さの上限",
    "old": "古い記憶",
    "replacement": "新しい記憶",
    "require_uncontested": "反論がないことを求める",
    "target_layer": "移す先の層",
    "rel_id": "関係",
    "constraint": "検証の制約",
}

# 記憶（LongTermMemory）のうち、記録しない関数（保存・内部の補助）
LTM_SKIP = {"to_dict", "from_dict", "layer_counts", "claims_by_layer"}

MAX_EVENTS_PER_TURN = 4000
NAME_POOL_MAX = 300  # 同義語の表で近さを計算する名前の上限（種類ごと）
MAX_LIST = 16
MAX_STR = 240


class ThoughtTracer:
    """`UnifiedProtoMindChat` の思考の流れを、呼び出しの木として記録する。"""

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self._lock = threading.RLock()
        self._patches: list[tuple[Any, str, Any, bool]] = []
        self._stack: list[dict] = []
        self._turn: dict | None = None
        self._seq = 0
        self._sig_cache: dict[int, inspect.Signature] = {}
        self._vec_cache: dict[str, torch.Tensor] = {}
        self.turns: deque[dict] = deque(maxlen=50)
        self.attach()

    # ------------------------------------------------------------------ 名前の解決
    @property
    def registry(self) -> Any:
        return self.agent.core.registry

    def concept(self, cid: Any) -> str | None:
        if cid is None or not isinstance(cid, int):
            return None
        try:
            nm = self.registry.concept_name(cid)
        except (IndexError, KeyError, TypeError):
            return f"#{cid}"
        if self._turn is not None and nm:
            self._turn["touched_concepts"].add(nm)
        return nm

    def element(self, eid: Any) -> str | None:
        if eid is None or not isinstance(eid, int):
            return None
        if eid == REL_IS_A:
            return "IS_A（～の一種）"
        try:
            nm = self.registry.element_surface(eid) or self.registry.element_name(eid)
        except (IndexError, KeyError, TypeError):
            return f"#{eid}"
        if self._turn is not None and nm:
            self._turn["touched_elements"].add(nm)
        return nm

    # ------------------------------------------------------------------ 値の要約
    def describe(self, v: Any, depth: int = 0) -> Any:
        if depth > 4:
            return "…"
        if v is None or isinstance(v, (bool, int, float)):
            return v
        if isinstance(v, str):
            return v if len(v) <= MAX_STR else v[:MAX_STR] + "…"
        if isinstance(v, Proposition):
            return self.describe_prop(v)
        if isinstance(v, ThoughtBox):
            return self.describe_tb(v)
        if isinstance(v, ClaimRecord):
            return self.describe_claim(v)
        if isinstance(v, ConceptualLoopResult):
            return self.describe_loop(v)
        if isinstance(v, InducedRule):
            return {
                "規則": v.rule_id,
                "種類": v.kind,
                "支持": v.support,
                "反例": v.counterexamples,
            }
        if isinstance(v, torch.Tensor):
            return f"tensor{tuple(v.shape)}"
        if isinstance(v, dict):
            items = list(v.items())
            out = {str(k): self.describe(x, depth + 1) for k, x in items[:MAX_LIST]}
            if len(items) > MAX_LIST:
                out["…"] = f"ほか {len(items) - MAX_LIST} 件"
            return out
        if isinstance(v, (list, tuple, set, frozenset, deque)):
            seq = list(v)
            out_l = [self.describe(x, depth + 1) for x in seq[:MAX_LIST]]
            if len(seq) > MAX_LIST:
                out_l.append(f"…ほか {len(seq) - MAX_LIST} 件")
            return out_l
        if dataclasses.is_dataclass(v) and not isinstance(v, type):
            return {
                f.name: self.describe(getattr(v, f.name), depth + 1)
                for f in dataclasses.fields(v)
                if not f.name.startswith("_")
            }
        r = repr(v)
        return r if len(r) <= 120 else r[:120] + "…"

    def describe_prop(self, p: Proposition) -> dict:
        return {
            "_type": "命題",
            "発話の種類": ACT_NAMES.get(p.speech_act, str(p.speech_act)),
            "対象": self.concept(p.entity_id),
            "性質": p.surface_element or self.element(p.element_id),
            "性質ID": self.element(p.element_id),
            "相手": self.concept(p.target_entity_id),
            "極性": p.polarity,
            "文": self.describe(p.raw_text),
            "文番号": p.sent_idx,
            "出どころ": p.doc_id,
            "記憶の層": p.memory_layer,
        }

    def describe_tb(self, tb: ThoughtBox) -> dict:
        return {
            "_type": "思考の箱",
            "状態": STATE_NAMES.get(tb.epistemic_state, str(tb.epistemic_state)),
            "状態番号": tb.epistemic_state,
            "発話の種類": ACT_NAMES.get(tb.speech_act, str(tb.speech_act)),
            "対象": self.concept(tb.entity_id),
            "性質": tb.surface_element or self.element(tb.element_id),
            "極性": tb.polarity,
            "答えの概念": self.concept(tb.answer_entity_id),
            "候補の概念": self.concept(tb.candidate_concept_id),
            "確信度": round(float(tb.confidence), 4),
            "不明の種類": tb.unknown_kind,
            "使った規則": tb.rule_id,
            "推論の出どころ": tb.inference_provenance,
            "根拠の文書": list(tb.evidence_docs),
            "根拠のターン": list(tb.evidence_turns),
            "検証の違反": list(tb.meta_violations),
            "由来の手触り": {
                "直接さ": round(tb.provenance_trace[0], 3),
                "例外の割合": round(tb.provenance_trace[1], 3),
                "自作の仮説": round(tb.provenance_trace[2], 3),
                "段数": round(tb.provenance_trace[3], 3),
            },
            "緊張": {
                "矛盾": round(tb.tension_trace[0], 3),
                "欠け": round(tb.tension_trace[1], 3),
                "符号の食い違い": round(tb.tension_trace[2], 3),
                "無関係": round(tb.tension_trace[3], 3),
            },
            "連鎖": [(self.element(e), p) for e, p in tb.loop_chain_elements],
            "両面の要素": [(self.element(e), p) for e, p in tb.loop_dual_elements],
        }

    def describe_claim(self, c: ClaimRecord) -> dict:
        return {
            "_type": "記憶",
            "対象": self.concept(c.entity_id),
            "性質": self.element(c.element_id),
            "相手": self.concept(c.target_entity_id),
            "極性": c.polarity,
            "出どころ": c.doc_id,
            "話者": c.speaker_id,
            "層": c.memory_layer,
            "取り消し済み": c.superseded,
            "文": self.describe(c.raw_text),
        }

    def describe_item(self, it: ScratchpadItem) -> dict:
        return {
            "種類": it.kind,
            "対象": self.concept(it.entity_id),
            "性質": self.element(it.element_id),
            "極性": it.polarity,
            "目標への向き": it.sign_towards_goal,
            "目標に届く": it.goal_reachable,
            "捨てた": it.pruned,
            "捨てた理由": it.prune_reason,
            "連鎖": [(self.element(e), p) for e, p in it.chain_nodes],
        }

    def describe_loop(self, res: ConceptualLoopResult) -> dict:
        out = res.summary_dict(self.registry)
        out["_type"] = "思考ループ"
        out["items"] = [self.describe_item(it) for it in res.items]
        self.concept(res.goal_entity_id)
        self.element(res.goal_element_id)
        for e, _ in res.active_chain_elements:
            self.element(e)
        return out

    def describe_args(self, fn: Any, args: tuple, kwargs: dict) -> dict:
        try:
            sig = self._sig_cache.get(id(fn))
            if sig is None:
                sig = inspect.signature(fn)
                self._sig_cache[id(fn)] = sig
            bound = sig.bind_partial(*args, **kwargs)
            pairs = list(bound.arguments.items())
        except (TypeError, ValueError):
            pairs = [(f"引数{i}", a) for i, a in enumerate(args)] + list(kwargs.items())
        out: dict[str, Any] = {}
        for name, val in pairs:
            if name in (
                "self",
                "ltm",
                "desk",
                "registry",
                "controller",
                "core",
                "vocab",
                "lm",
                "device",
                "extractor",
            ):
                continue
            key = PARAM_JA.get(name, name)
            if key in out:
                key = f"{key}（{name}）"
            is_int = isinstance(val, int) and not isinstance(val, bool)
            if is_int and name in CONCEPT_PARAMS:
                out[key] = {"概念": self.concept(val), "番号": val}
            elif name in CONCEPT_LIST_PARAMS and isinstance(val, (list, tuple, set)):
                out[key] = [self.concept(v) for v in list(val)[:MAX_LIST]]
            elif is_int and name in ELEMENT_PARAMS:
                out[key] = {"性質": self.element(val), "番号": val}
            else:
                out[key] = self.describe(val)
        return out

    # ------------------------------------------------------------------ 同義語の表
    def _jepa_vec(self, surface: str) -> torch.Tensor | None:
        jepa = getattr(self.agent, "concept_jepa", None)
        if jepa is None or not surface or surface in ("?", "IS_A"):
            return None
        vec = self._vec_cache.get(surface)
        if vec is None:
            with torch.no_grad():
                v = jepa.encode_surface(
                    surface, self.agent.vocab, self.agent.lm, self.agent.device
                )
            vec = F.normalize(v.float().flatten(), dim=0).cpu()
            self._vec_cache[surface] = vec
        return vec

    def name_table(self, concepts: list[str], elements: list[str]) -> dict:
        """表示に使う名前ごとに、登録済みの別名・同一かもしれない概念・近い概念を集める。

        - 登録済みの別名: 登録簿で同じ番号に結び付いている表記（本体が同じものと見なしているもの）
        - 同一かもしれない: 記憶が「同一かもしれない」と保留している概念の組
        - 近い概念: ConceptJEPA の埋め込みの近さ（推定。本体は同じものと見なしていない）
        """
        reg = self.registry
        ltm = self.agent.core.ltm
        c_alias: dict[int, list[str]] = {}
        for s, cid in reg.surface_to_concept.items():
            c_alias.setdefault(cid, []).append(s)
        e_alias: dict[int, list[str]] = {}
        for s, eid in reg.surface_to_element.items():
            e_alias.setdefault(eid, []).append(s)
        for eid, s in reg.element_surfaces.items():
            if s not in e_alias.setdefault(eid, []):
                e_alias[eid].append(s)
        e_by_surface = {s: eid for eid, s in reg.element_surfaces.items()}
        tentative: dict[int, list[tuple[int, str]]] = {}
        for (a, b), st in ltm.tentative_identity_pairs.items():
            tentative.setdefault(a, []).append((b, st))
            tentative.setdefault(b, []).append((a, st))

        out: dict[str, dict] = {}
        pools = {"c": sorted(set(concepts)), "e": sorted(set(elements))}
        vecs = {
            k: {s: self._jepa_vec(s) for s in pool[:NAME_POOL_MAX]}
            for k, pool in pools.items()
        }
        for kind, pool in pools.items():
            for s in pool:
                if kind == "c":
                    cid = reg.surface_to_concept.get(s)
                    aliases = (
                        [a for a in c_alias.get(cid, []) if a != s]
                        if cid is not None
                        else []
                    )
                    maybe = (
                        [
                            {
                                "名前": reg.concept_name(o),
                                "状態": "同一かもしれない"
                                if st == "TENTATIVE"
                                else "別物と判断",
                            }
                            for o, st in tentative.get(cid, [])
                        ]
                        if cid is not None
                        else []
                    )
                else:
                    eid = reg.surface_to_element.get(s, e_by_surface.get(s))
                    aliases = (
                        [a for a in e_alias.get(eid, []) if a != s]
                        if eid is not None
                        else []
                    )
                    maybe = []
                near: list[dict] = []
                v = vecs[kind].get(s)
                if v is not None:
                    scored = [
                        (float(torch.dot(v, w)), o)
                        for o, w in vecs[kind].items()
                        if o != s and w is not None and o not in aliases
                    ]
                    scored.sort(reverse=True)
                    near = [{"名前": o, "近さ": round(c, 3)} for c, o in scored[:5]]
                out[f"{kind}:{s}"] = {
                    "別名": aliases[:20],
                    "保留中の同一性": maybe[:10],
                    "近い": near,
                }
        return out

    # ------------------------------------------------------------------ 記録の木
    def _begin(self, stage: str, name: str, args: dict) -> dict | None:
        if self._turn is None:
            return None
        self._turn["counts"][name] += 1
        if self._turn["n_events"] >= MAX_EVENTS_PER_TURN:
            self._turn["truncated"] = True
            return None
        self._turn["n_events"] += 1
        self._seq += 1
        ev = {
            "id": self._seq,
            "stage": stage,
            "name": name,
            "args": args,
            "children": [],
            "t0": time.perf_counter(),
        }
        parent = self._stack[-1] if self._stack else None
        (parent["children"] if parent is not None else self._turn["events"]).append(ev)
        self._stack.append(ev)
        return ev

    def _end(
        self, ev: dict | None, result: Any, error: BaseException | None = None
    ) -> None:
        if ev is None:
            return
        ev["ms"] = round((time.perf_counter() - ev.pop("t0")) * 1000.0, 2)
        if error is not None:
            ev["error"] = f"{type(error).__name__}: {error}"
        else:
            ev["result"] = result
        if self._stack and self._stack[-1] is ev:
            self._stack.pop()

    def _make_wrapper(
        self, fn: Any, stage: str, name: str, result_fn: Any = None, args_fn: Any = None
    ) -> Any:
        tracer = self

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if tracer._turn is None:
                return fn(*args, **kwargs)
            ev = tracer._begin(
                stage,
                name,
                args_fn(args, kwargs)
                if args_fn
                else tracer.describe_args(fn, args, kwargs),
            )
            try:
                res = fn(*args, **kwargs)
            except BaseException as e:
                tracer._end(ev, None, e)
                raise
            if ev is not None:
                tracer._end(
                    ev,
                    result_fn(res, args, kwargs) if result_fn else tracer.describe(res),
                )
            return res

        wrapper.__thought_tracer__ = True  # type: ignore[attr-defined]
        return wrapper

    def _patch_instance(
        self, obj: Any, attr: str, stage: str, name: str, **kw: Any
    ) -> None:
        if obj is None or not hasattr(obj, attr):
            return
        orig = getattr(obj, attr)
        if getattr(orig, "__thought_tracer__", False):
            return
        had_own = attr in getattr(obj, "__dict__", {})
        object.__setattr__(obj, attr, self._make_wrapper(orig, stage, name, **kw))
        self._patches.append((obj, attr, orig, had_own))

    def _patch_class(
        self,
        cls: Any,
        attr: str,
        stage: str,
        name: str,
        *,
        static: bool = False,
        **kw: Any,
    ) -> None:
        raw = cls.__dict__[attr]
        fn = raw.__func__ if static else raw
        if getattr(fn, "__thought_tracer__", False):
            return
        wrapped = self._make_wrapper(fn, stage, name, **kw)
        setattr(cls, attr, staticmethod(wrapped) if static else wrapped)
        self._patches.append((cls, attr, raw, True))

    # ------------------------------------------------------------------ 取り付け・取り外し
    def attach(self) -> None:
        with self._lock:
            self.detach()
            ag = self.agent
            core = ag.core

            # 1. 聞き取り
            self._patch_instance(
                ag,
                "_extract_turn_props_with_mode",
                "聞き取り",
                "発話から命題を抜き出す",
            )
            self._patch_instance(
                ag.extractor, "extract_propositions", "聞き取り", "統計の方式で抜き出す"
            )
            if getattr(ag, "neural_extractor", None) is not None:
                self._patch_instance(
                    ag.neural_extractor,
                    "extract_propositions_and_causal",
                    "聞き取り",
                    "ニューラルの方式で抜き出す",
                    args_fn=lambda a, k: {
                        "text": self.describe(a[0] if a else k.get("text"))
                    },
                    result_fn=lambda r, a, k: {
                        "命題": self.describe(r[0]),
                        "因果のつながり": self.describe(r[1]),
                        "生の件数": self.describe(r[2]),
                    },
                )

            # 2. 判断（思考の中心）
            self._patch_instance(
                core.knowledge,
                "process",
                "判断",
                "思考の中心で判断する",
                args_fn=lambda a, k: {
                    "命題": self.describe(a[0] if a else k.get("prop")),
                    "黙読": bool(k.get("silent", a[3] if len(a) > 3 else False)),
                },
            )

            # 3. 記憶の検索
            self._attach_ltm()

            # 4. 思考ループと検証
            self._patch_class(
                IterativeConceptualEngine, "run", "思考ループ", "思考ループを回す"
            )
            self._patch_class(
                ReflectiveVerifier,
                "verify",
                "検証",
                "推論の一歩を検証する",
                static=True,
                result_fn=lambda r, a, k: (
                    {"合格": self.describe(r[0]), "違反": self.describe(r[1])}
                    if isinstance(r, tuple) and len(r) == 2
                    else self.describe(r)
                ),
            )

            # 5. 発話
            orig_focus = ua_mod.select_turn_focus_tbs
            if not getattr(orig_focus, "__thought_tracer__", False):
                ua_mod.select_turn_focus_tbs = self._make_wrapper(
                    orig_focus,
                    "発話",
                    "注目する思考を選ぶ",
                    args_fn=lambda a, k: {
                        "思考の箱": self.describe(
                            a[1] if len(a) > 1 else k.get("step_tbs")
                        )
                    },
                    result_fn=lambda r, a, k: {
                        "選ばれた思考": self.describe(r[0]),
                        "対象が明示": r[1],
                        "作業机に載せる思考": self.describe(r[2]),
                    },
                )
                self._patches.append(
                    (ua_mod, "select_turn_focus_tbs", orig_focus, True)
                )
            self._patch_instance(
                ag,
                "_thought_prefix_from_tbs",
                "発話",
                "作業机の中身を言語モデルに渡す",
                args_fn=lambda a, k: {
                    "作業机の思考": self.describe(a[0] if a else k.get("tbs")),
                    "表層の手がかり": self.describe(
                        k.get("surface_hint", a[1] if len(a) > 1 else "")
                    ),
                },
                result_fn=lambda r, a, k: self.describe(r),
            )
            self._patch_instance(
                ag.lm,
                "generate",
                "発話",
                "言語モデルで文を作る",
                args_fn=lambda a, k: {
                    "温度": k.get("temperature"),
                    "最大トークン": k.get("max_new_tokens"),
                    "コピー候補あり": bool(k.get("copy_ids") or k.get("slot_copy_ids")),
                },
                result_fn=lambda r, a, k: {"文": self._decode(r)},
            )

    def _attach_ltm(self) -> None:
        ltm = self.agent.core.ltm
        for name, member in inspect.getmembers(type(ltm)):
            if name.startswith("_") or name in LTM_SKIP or not callable(member):
                continue
            if isinstance(
                inspect.getattr_static(type(ltm), name), (staticmethod, classmethod)
            ):
                continue
            self._patch_instance(ltm, name, "記憶の検索", f"記憶.{name}")

    def reattach_memory(self) -> None:
        """会話のやり直しで記憶が作り直されたときに、記憶の記録を付け直す。"""
        with self._lock:
            self._attach_ltm()

    def detach(self) -> None:
        with self._lock:
            for obj, attr, orig, had_own in reversed(self._patches):
                if isinstance(obj, type) or obj is ua_mod:
                    setattr(obj, attr, orig)
                elif had_own:
                    object.__setattr__(obj, attr, orig)
                else:
                    try:
                        object.__delattr__(obj, attr)
                    except AttributeError:
                        pass
            self._patches.clear()

    def _decode(self, ids: Any) -> str:
        try:
            return self.agent.vocab.decode(list(ids)).split("\n", 1)[0].strip()
        except (TypeError, ValueError, KeyError):
            return self.describe(ids)

    # ------------------------------------------------------------------ 1ターンの記録
    def run_turn(self, kind: str, text: str, fn: Any) -> dict:
        with self._lock:
            self._stack.clear()
            self._turn = {
                "kind": kind,
                "input": text,
                "events": [],
                "counts": Counter(),
                "n_events": 0,
                "truncated": False,
                "touched_concepts": set(),
                "touched_elements": set(),
            }
            t0 = time.perf_counter()
            error = None
            result: Any = None
            try:
                result = fn()
            except Exception as e:  # noqa: BLE001  画面に誤りを見せるため、種類を問わず受け止める
                error = f"{type(e).__name__}: {e}"
            turn = self._turn
            self._turn = None
            self._stack.clear()
            turn["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            turn["error"] = error
            turn["counts"] = dict(turn["counts"].most_common())
            turn["touched_concepts"] = sorted(turn["touched_concepts"])
            turn["touched_elements"] = sorted(turn["touched_elements"])
            if kind == "respond" and isinstance(result, tuple) and len(result) == 2:
                turn["reply"] = result[0]
                turn["final_tb"] = self.describe_tb(result[1])
            elif result is not None:
                turn["result"] = self.describe(result)
            turn["memory_after"] = self.memory_snapshot()
            mem = turn["memory_after"]
            c_names = set(turn["touched_concepts"])
            e_names = set(turn["touched_elements"])
            for c in mem["記憶"]:
                c_names.update(x for x in (c["対象"], c["相手"]) if x)
                if c["性質"] != "IS_A":
                    e_names.add(c["性質"])
            for r in mem["一種"]:
                c_names.update((r["子"], r["親"]))
            for r in mem["因果"]:
                e_names.update((r["原因"], r["結果"]))
            ftb = turn.get("final_tb") or {}
            c_names.update(
                x
                for x in (ftb.get("対象"), ftb.get("答えの概念"), ftb.get("候補の概念"))
                if x
            )
            if ftb.get("性質"):
                e_names.add(ftb["性質"])
            try:
                turn["names"] = self.name_table(
                    sorted(c_names - {"?"}), sorted(e_names - {"?"})
                )
            except (RuntimeError, ValueError, AttributeError) as e:
                turn["names"] = {}
                turn["names_error"] = f"{type(e).__name__}: {e}"
            turn["turn_no"] = len(self.turns) + 1
            self.turns.append(turn)
            return turn

    # ------------------------------------------------------------------ 記憶の全体像
    def memory_snapshot(self) -> dict:
        ltm = self.agent.core.ltm
        reg = self.registry
        claims = []
        for recs in ltm.claims.values():
            for c in recs:
                claims.append(
                    {
                        "対象": reg.concept_name(c.entity_id),
                        "性質": "IS_A"
                        if c.element_id == REL_IS_A
                        else (reg.element_surface(c.element_id) or ""),
                        "相手": reg.concept_name(c.target_entity_id)
                        if c.target_entity_id is not None
                        else None,
                        "極性": c.polarity,
                        "出どころ": c.doc_id,
                        "層": c.memory_layer,
                        "取り消し済み": c.superseded,
                        "文": (c.raw_text or "")[:160],
                    }
                )
        is_a = [
            {"子": reg.concept_name(child), "親": reg.concept_name(parent)}
            for child, parents in ltm.is_a.items()
            for parent in parents
        ]
        causal = [
            {
                "原因": reg.element_surface(s_el) or f"#{s_el}",
                "原因の極性": s_p,
                "結果": reg.element_surface(d_el) or f"#{d_el}",
                "結果の極性": d_p,
                "重み": round(w, 3),
            }
            for (s_el, s_p), outs in ltm.causal_graph.edges.items()
            for (d_el, d_p), w in outs.items()
        ]
        rules = [self.describe(r) for r in ltm.induced_rules.values()]
        return {"記憶": claims, "一種": is_a, "因果": causal, "帰納した規則": rules}
