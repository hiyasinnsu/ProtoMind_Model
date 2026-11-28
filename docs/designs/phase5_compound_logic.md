# Phase 5 設計書：複合知覚推理（AND / OR / NOT / NOR / NAND / XOR ＋ 1-hop 関係伝播）と言語・チャンク統合

## 1. 全体ロードマップ上の位置づけ（1 → 2 → 3 → 6 → 4 → 5）

| Phase | 対応課題 | 主機能 |
|---|---|---|
| **Phase 5（本フェーズ）** | **1. 条件の AND/OR/NOT/NOR/NAND/XOR ＋ 関係伝播** | 凍結 `g15` を壊さず条件マスクの微分可能論理合成層を構築 |
| Phase 6 | 2. 自発的抽象化（自律チャンク発見・類推） | 共通部分木・手順を自動抽出し記憶へ圧縮 |
| Phase 7 | 3. アルゴリズム的思考（分岐・ループ・逆算） | Phase 5 条件木を `if/while` ガードに直結 |
| Phase 8 | 6. 能動的な確認・実験 | 仮説不一致から判別盤面／質問を能動生成 |
| Phase 9 | 4. n 次元記憶空間での連想検索 | `chunk_vec`＋開始/終了差分座標での高速検索＋世界モデル検算 |
| Phase 10 | 5. 現実の複雑な状況の抽象化 | 生言語・連続量・ノイズから物体・属性グラフを切り出す |

## 2. プロジェクトの根幹ロジック（凍結 `g15` の確率空間分離の維持）

`models/protomind_v2.py` の `GraphWorldPredictor` は Stage 1（`cond_mask` ∈ [0,1]^N）と Stage 2（`p_act` ∈ Δ^{N×4×4}）を確率空間で完全分離している：
$$p_{\text{out}} = (1 - m_{\text{cond}}) \cdot x_{\text{oh}} + m_{\text{cond}} \cdot p_{\text{act}}$$

本フェーズでは **既存の `protomind_v2.py` / `multistep_wm.py` / `program_language.py` を一切改変せず**、原子条件マスク `m_c` を組み合わせる条件木 `CondExpr` を上層に導入する。

### 2.1 `CondExpr` 表現（1段で `NOR` / `NAND` / `XOR` / `XNOR` を網羅）
- 原子リテラル: `AtomLit(c_idx, neg ∈ {0,1}, rel_mode ∈ {0..10})`
  - `rel_mode=0`: 自ノードの原子条件（`1..19`、`all=0` は単一専用）
  - `rel_mode=1..4`: `edges[u, v] == e` なる入力辺の親 `u` が原子条件を満たす（`EXISTS_IN_e`）
  - `rel_mode=5..8`: `edges[v, w] == e` なる出力辺の子 `w` が原子条件を満たす（`EXISTS_OUT_e`）
  - `rel_mode=9`: 任意の入力辺を持つ親 `u` が条件を満たす（`EXISTS_IN_ANY`）
  - `rel_mode=10`: 任意の出力辺を持つ子 `w` が条件を満たす（`EXISTS_OUT_ANY`）
  - リテラルマスク（微分可能）: 関係伝播 $m' = \max_{u}(A_{\text{rel}}[u,v] m_u)$ 適用後に否定 $l = \text{neg} ? (1 - m') : m'$
- 2項論理演算子 (`op ∈ {SINGLE=0, AND=1, OR=2, XOR=3}`):
  - `AND(l1, l2)` $= l_1 \cdot l_2$
  - `AND(¬A, ¬B)` $= \text{NOR}(A, B)$ （1段でそのまま表現）
  - `OR(l1, l2)` $= l_1 + l_2 - l_1 \cdot l_2$
  - `OR(¬A, ¬B)` $= \text{NAND}(A, B)$ （1段でそのまま表現）
  - `XOR(l1, l2)` $= l_1 + l_2 - 2 l_1 l_2$ （`XOR(A, ¬B)` で `XNOR` も 1段表現）
- 3項（`depth3_ood` 評価専用ゼロショット）: `op2(op1(l1, l2), l3)`

## 3. 非縮退保証と `COMP_OOD` / `HELDOUT` 厳密分離

- **非縮退条件（`env_graph/compound_logic.py`）**:
  - `SUPPORT_K = 4` 例示上で変化ノード `>= 2` かつ非変化有効ノード `>= 2`。
  - `find_consistent_single_rules` が空（既存の単一ルール 0..279 のどれでも説明できない）。
  - 2項演算では合成マスクが `m(L1), m(L2), ~m(L1), ~m(L2)` のいずれとも一致しない。
  - `REL` 問題では `rel_mode=0` のマスクと必ず異なる。
  - `CONTRADICTORY` 例示は `uint64` ビットパック厳密オラクル `has_consistent_depth2_compound` で深さ 2 全組み合わせ・全 14 行動にて解ゼロを検証。
- **Zero-Leakage `COMP_OOD` 規定**:
  - `COMP_OOD_COND_FAM_PAIRS = {("kind", "out_edge"), ("state", "in_edge"), ("in_edge", "struct")}`
  - `COMP_OOD_REL_FAMS = {"kind"}`
  - `COMP_OOD_XOR_FAMS = {"struct"}`
  - さらに既存の `COMP_OOD_PAIRS`（`cond_family × action_family`）のいずれかに該当する規則も学習・`val`・`test_id` から完全除外。

## 4. 事前登録した成功基準・維持基準（3シード平均 `s42 / s43 / s44`）

- **5A（盤面例示からの複合論理推論）**:
  - `single`（退行なし）: `test_id >= 0.94`
  - `logic2`（`AND/OR/NOR/NAND/XOR` 統合）: `test_id >= 0.88`, `test_comp_ood >= 0.80`（演算別内訳も全て記録）
  - `rel` + `rel_logic`: `test_id >= 0.82`, `test_comp_ood >= 0.75`
  - `test_depth3_ood`（ゼロショット 3 原子）: `>= 0.70`
  - `contra_recall`: `>= 0.92`, `false_contra_rate < 0.08`
- **5B（純ニューラル複合言語＋`DynamicChunkMemory` 統合）**:
  - `comp_lang`（1–2 手、`AND/OR/NOT/NOR/NAND/XOR/REL` 含む）: `test_id >= 0.90`, `test_comp_ood >= 0.82`
  - `chunk_reuse_greek`: `test_id >= 0.85`, `test_comp_ood >= 0.78`
  - `swap_both >= 0.85`, `redef_override >= 0.85`, `no_body < 0.05`
  - 厳密不変性（未知文字・無関係記憶・記憶順）: `atol = 1e-6`
- **計算資源・非妥協制約**:
  - Peak VRAM `< 2.5 GB`（GTX 1660 SUPER 6 GB）、`truncation_count == 0`
  - 正規表現・辞書分割・外部学習済み重みゼロ、`COMP_OOD` / `HELDOUT` / ギリシャ文字 / `depth3` の学習漏洩ゼロ
  - 既存 68 件の単体テストを全件維持

## 5. タスク一覧
- [x] Task 5-0: 設計書 `docs/designs/phase5_compound_logic.md` 作成＋`project.md` 登録
- [ ] Task 5-1: `env_graph/compound_logic.py`・`tests/test_phase5_compound_env.py`・`data_graph/phase5` 生成
- [ ] Task 5-2: `models/compound_cond.py`・`tests/test_phase5_cond_model.py`
- [ ] Task 5-3: `train_phase5_cond.py` 実装＋`s42` パイロット→3 シード確認（Milestone 5A）
- [ ] Task 5-4: `models/chunk_memory.py` 互換拡張＋`env_graph/compound_language.py`＋`models/compound_language.py`＋`tests/test_phase5_lang.py`
- [ ] Task 5-5: `train_phase5_lang.py` 実装＋`s42` パイロット→3 シード確認（Milestone 5B）
- [ ] Task 5-6: `evaluate_phase5_session.py`・簡素 HTML トレース・全回帰 `pytest`・`project.md` 完了更新
