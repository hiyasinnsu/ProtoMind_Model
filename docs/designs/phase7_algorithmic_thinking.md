# Phase 7 設計書：アルゴリズム的思考（条件分岐 `If/Else`・反復ループ `While`＋長さ外挿・目標逆算計画・純ニューラル制御言語）

## 1. 全体ロードマップ上の位置づけ（1 → 2 → 3 → 6 → 4 → 5）

| Phase | 対応課題 | 主機能 |
|---|---|---|
| Phase 5（完了） | 1. 条件の AND/AND-NOT/OR/NOR/NAND/XOR ＋ 関係伝播 | 凍結 `g15` 上に微分可能複合条件木 `CondExpr` と純ニューラル言語統合を構築 |
| Phase 6（完了） | 2. 自発的抽象化（自律チャンク発見・構造的類推） | Wake-Sleep ループで `8/8` マクロ・`8/8` 複合述語・リレースキーマを教師なしで自発発見 |
| **Phase 7（本フェーズ）** | **3. アルゴリズム的思考（分岐・ループ・計画）** | **盤面量化ガード `BoardGuard` による `If/Else` 分岐・停止条件付き/不動点 `While` ループ（長手順外挿 `5–8` 回）・6–8 手目標探索計画・純ニューラル制御言語** |
| Phase 8 | 6. 能動的な確認・実験 | 仮説不一致・バージョン空間から判別盤面／質問を能動生成 |
| Phase 9 | 4. n 次元記憶空間での連想検索 | `[e_pre, e_delta, e_struct]` 距離検索＋活性拡散＋System-2 検算 |
| Phase 10 | 5. 現実の複雑な状況の抽象化 | 知覚→グラフ変換（達成基準未達なら `ProtoMindV3` 刷新を検討） |

## 2. プロジェクトの根幹ロジック・保護ファイル維持方針

以下の既存ファイル・データ・記録は一切変更しない（読み取り・凍結推論のみ）：
- `models/protomind_v2.py`、`env_graph/language.py`、`models/multistep_wm.py`、`models/program_language.py`、`models/compound_cond.py`、`models/compound_language.py`
- `data_graph/full/*`、`data_graph/phase4/*`、`data_graph/phase5/*`、`data_graph/phase6/*`
- `F:\GLM_PROJECT\project.md`、`PROTO_MIND/project.md` §9〜§12

また、アルゴリズム推論器（`AlgorithmicReasoner`）および制御言語モデル（`AlgoSentenceToProgram`）の**推論段階**では、教師ルール番号 `rule_id` や正解分岐/ループ/計画ラベルを一切参照しない（Phase 4 無教師手続き記憶 `proc_c_bank` / `proc_a_bank` と Phase 6 自発発見 `AutoMacro` / `AutoPredicate` を使用）。一方、**学習段階**では `AlgoPlannerNet` は `rule_seq`・`guard_c_idx`・`guard_quant`・制御種別で教師あり学習し、`AlgoSentenceToProgram` は `precompute_crisp_atom_banks`（正解照合）による `c_bank` / `a_bank` を回帰目標かつ 7D 推論時の最近傍参照表として使用する（無教師表への差替および `AlgoPlannerNet` 除去の比較検証は `project.md` §18 に記録）。また 7B `cycle_escape_rate == 1.00` は例からの帰納能力ではなく、正解 `body_rule` から組んだプログラムに対する実行器の構造的安全性確認（`max_iter=10`＋不動点検出）である。正規表現・辞書マッチ・外部事前学習済み重みも使用禁止。

## 3. アーキテクチャ設計

### 3.1 制御構造 AST と状態分類（`models/algo_program.py` ＋ `models/chunk_memory.py`）
1. **盤面全体ガード `BoardGuard`**:
   - Phase 5 `CondExpr` / Phase 6 `AutoPredicate` / 原子条件 `z_c` が返す活性ノードごとの確率マスク `m ∈ [0, 1]^N` を、盤面全体の真偽値へ集約する：
     - `GUARD_EXISTS (0)`: 活性ノードの 1 つ以上で条件が成立 (`max(m) > 0.5`)
     - `GUARD_FORALL (1)`: 全活性ノードで条件が成立 (`min_{active}(m) > 0.5`)
     - `GUARD_COUNT_GE2 (2)`: 2 つ以上の活性ノードで条件が成立 (`sum(m > 0.5) >= 2`)
     - `GUARD_NOT_EXISTS (3)`: どの活性ノードでも条件が成立しない (`max(m) <= 0.5`)
     - `GUARD_NOT_FIXED_POINT (4)`: ループ本体適用前後で盤面が変化する間継続（不動点停止）
2. **制御ノード**:
   - `IfBranch(guard, then_items, else_items)`: 入力盤面ごとに `guard` を評価し、`True` なら `then_items`、`False` なら `else_items` を実行。
   - `WhileLoop(guard, body_items, max_iter=10, stop_on_fixed_point=True)`: 盤面ごとのバイト表現履歴 `visited` を保持し、再訪を検知した瞬間に **`status = "CYCLE_HALT"`** で安全停止。最大反復上限到達時は **`status = "MAX_ITER_HALT"`**、ガード偽または不動点到達で **`status = "OK"`** として明確に区別して返す。
   - `DynamicChunkMemory` 後方互換拡張: `ProgramItem.kind` に `"algo"`（`algo_prog: dict`）を追加し、既存の `"leaf"` / `"chunk_ref"` と併存。既存テスト（Phase 4〜6）への影響ゼロを保証。

### 3.2 アルゴリズム推論器（`AlgoPlannerNet` ＋ `AlgorithmicReasoner`）
1. **7A（`IfBranch` 条件分岐帰納）**:
   - サポート `K=8` 盤面対 `(sx, sy)` に対し、`AlgoPlannerNet` の分岐ガード予測＋凍結 `ProtoMindV2` による一括 `cond_masks` / `action_probs` 前計算で全候補 `BoardGuard` 分割（`2 <= |True| <= K-2`）を列挙・重複排除。
   - 各有効分割の `True` 部分集合と `False` 部分集合を無教師 `proc_c_bank x proc_a_bank`（＋2手合成フォールバック）で同時検証し、最小不一致（`mm==0` 優先、`mm<=1` 許容）・最小加重 CE の `IfBranch` を採用。
2. **7B（`WhileLoop` 反復ループ帰納と長さ外挿）**:
   - 訓練・支持例では **2〜4 回** 反復の短手順のみを観測し、`loop_extrap_ood` 評価時に **5〜8 回** 反復の未見長チェーン・伝播盤面へ外挿。
   - 候補本体ペア `(c, a)` を 1 ステップ進捗度で上位選別してバッチ展開し、`GUARD_NOT_FIXED_POINT`（不動点一致）および `BoardGuard`（全 `t < t_k` で真かつ `t == t_k` で偽）の両方を検算。
3. **7C（6–8 手目標逆算探索＋矛盾拒否ゲート）**:
   - `AlgoPlannerNet` が現盤面 `x_cur` と目標盤面 `x_goal` の差分から次手候補スコア（`z_step_pred`）と残余距離推定（`dist_pred`）を出力。
   - Phase 6 で自発発見した `AutoMacro`（1 アクションで 2 手進む）と神経上位 `top-k` 原子規則を組み合わせた訪問済み状態重複排除付き最良優先ビーム探索（`max_depth=8`）により 6–8 手を解く。
   - いずれのモードでも検証誤差 `best_err >= tau_contra` または目標未到達時は **`status = "CONTRADICTORY"`** として厳格拒否（成功・不正解と明確に分離）。

### 3.3 純ニューラル制御言語（`AlgoSentenceToProgram`）
- `CharMatchLayer5D` と `build_slot_char_match_features`（`models/program_language.py` 流用）を用いた完全文字レベル純ニューラル変換器（`vocab` の `split="train"` はギリシャ文字 `α–ω` および第 3 評価表現固有文字を一切含まない）。
- 「もし〜なら〜、そうでなければ〜」「〜の間、〜を繰り返す」「変化がなくなるまで〜を繰り返す」に加え、実手順と `DynamicChunkMemory` 上の未知ギリシャ文字チャンク呼出を統合解釈。
- `slot_attn_head` は `CharMatchLayer5D` 相対特徴のみに依存させ、未知文字置換 `α -> \uE001` に対して `atol=1e-6` 不変性を保証。

## 4. 事前登録した成功基準・維持基準（3 シード平均 `s42 / s43 / s44`）

- **7A（条件分岐 `IfBranch`）**:
  - `branch_id >= 0.85`
  - `branch_comp_ood >= 0.78`（非分岐シーケンシャル `OFF` 比 `+40pt` 以上）
- **7B（反復ループ `WhileLoop` ＋ 長さ外挿）**:
  - `loop_id (2–4 iter) >= 0.85`
  - `loop_extrap_ood (5–8 iter) >= 0.75`（固定深さ平坦探索 `OFF < 0.25` 対比）
  - 無限ループ循環検知停止率 `cycle_escape_rate == 1.00`（`status == "CYCLE_HALT"`）
- **7C（6–8 手目標探索 ＋ 矛盾拒否）**:
  - `plan_horizon_6_8 >= 0.75`
  - `contra_reject >= 0.90`（`status == "CONTRADICTORY"` として分離出力）
- **7D（純ニューラル制御言語）**:
  - `lang_ctrl_flow >= 0.85`（ID + OOD 言い回し + 未知ギリシャ文字チャンク呼出の総合）
  - `swap_both >= 0.90`、`redef_override >= 0.90`、`no_body < 0.05`、`truncation_count == 0`、未知文字不変性 `atol=1e-6`
- **維持基準**:
  - Peak VRAM `< 2.5 GB`、全既存テスト 86 件＋Phase 7 新規テスト全合格（`0 failed`）、保護対象ファイル変更ゼロ。

## 5. タスク一覧
- [x] Task 7-0: 詳細設計書 `docs/designs/phase7_algorithmic_thinking.md` 作成＋`project.md` §13 骨格登録
- [x] Task 7-1: [env_graph/algo_world.py](file:///f:/GLM_PROJECT/PROTO_MIND/env_graph/algo_world.py)・[tests/test_phase7_algo_env.py](file:///f:/GLM_PROJECT/PROTO_MIND/tests/test_phase7_algo_env.py)（3 passed）・`data_graph/phase7/` 生成
- [x] Task 7-2: [models/algo_program.py](file:///f:/GLM_PROJECT/PROTO_MIND/models/algo_program.py)・[models/chunk_memory.py](file:///f:/GLM_PROJECT/PROTO_MIND/models/chunk_memory.py) 後方互換拡張・[tests/test_phase7_program.py](file:///f:/GLM_PROJECT/PROTO_MIND/tests/test_phase7_program.py)（1 passed）
- [x] Task 7-3: [models/algo_planner.py](file:///f:/GLM_PROJECT/PROTO_MIND/models/algo_planner.py)・[train_phase7_planner.py](file:///f:/GLM_PROJECT/PROTO_MIND/train_phase7_planner.py)（`s42/43/44`）・[tests/test_phase7_planner.py](file:///f:/GLM_PROJECT/PROTO_MIND/tests/test_phase7_planner.py)（2 passed）
- [x] Task 7-4: [env_graph/algo_language.py](file:///f:/GLM_PROJECT/PROTO_MIND/env_graph/algo_language.py)・[models/algo_language.py](file:///f:/GLM_PROJECT/PROTO_MIND/models/algo_language.py)・[train_phase7_lang.py](file:///f:/GLM_PROJECT/PROTO_MIND/train_phase7_lang.py)（`s42/43/44`）・[tests/test_phase7_lang.py](file:///f:/GLM_PROJECT/PROTO_MIND/tests/test_phase7_lang.py)（3 passed）
- [x] Task 7-5: [evaluate_phase7_algo.py](file:///f:/GLM_PROJECT/PROTO_MIND/evaluate_phase7_algo.py)（3 seed）・[outputs/phase7_algo_trace.html](file:///f:/GLM_PROJECT/PROTO_MIND/outputs/phase7_algo_trace.html)・全 `pytest -q` 単独回帰（95 passed）・`project.md` §13 完了記録
