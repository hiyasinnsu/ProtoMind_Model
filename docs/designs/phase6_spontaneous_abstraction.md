# Phase 6 設計書：自発的抽象化（Wake-Sleep 自律チャンク発見・条件部分木昇格・穴あき類推スキーマ）

## 1. 全体ロードマップ上の位置づけ（1 → 2 → 3 → 6 → 4 → 5）

| Phase | 対応課題 | 主機能 |
|---|---|---|
| Phase 5（完了） | 1. 条件の AND/AND-NOT/OR/NOR/NAND/XOR ＋ 関係伝播 | 凍結 `g15` 上に微分可能複合条件木 `CondExpr` と純ニューラル言語統合を構築 |
| **Phase 6（本フェーズ）** | **2. 自発的抽象化（自律チャンク発見・構造的類推）** | **人間からの命名・境界教示なしに、Wake-Sleep ループで共通手順・複合述語・穴あき類推スキーマを自発抽出し、長期問題・Depth-4・少数例転移を加速** |
| Phase 7 | 3. アルゴリズム的思考（分岐・ループ・逆算） | Phase 5/6 条件木を `if/while` ガードへ直結 |
| Phase 8 | 6. 能動的な確認・実験 | 仮説不一致から判別盤面／質問を能動生成 |
| Phase 9 | 4. n 次元記憶空間での連想検索 | `chunk_vec`＋開始/終了差分座標での高速検索＋世界モデル検算 |
| Phase 10 | 5. 現実の複雑な状況の抽象化 | 生言語・連続量・ノイズから物体・属性グラフを切り出す |

## 2. プロジェクトの根幹ロジック・凍結ファイル維持方針

凍結 Phase 2 `ProtoMindV2` (`models/protomind_v2.py`), `env_graph/language.py`, `models/multistep_wm.py`, `models/program_language.py`, `models/compound_cond.py`, `models/compound_language.py` は一切変更しない。
また、Sleep 統合エンジン（`models/abstraction_library.py`）および推論時ソルバへ **教師ルール番号 `rule_id` や正解マクロ/述語ラベルを一切渡さない**（ゼロ教師ラベル原則）。

### 2.1 3 層 Wake-Sleep 自律抽象化アーキテクチャ
1. **Wake（検証済み経験の収集）**:
   - `MultiStepWorkingMemory`（Phase 4A）および `CompoundLogicReasoner`（Phase 5A）でストリーム課題を解き、`not is_contra` かつ `best_err < tau_write` の解だけを Sleep 候補へ残す。
2. **Sleep（教師なし行動正規化 ＋ MDL 圧縮 ＋ 構造的反単一化）**:
   - **行動署名による同一視**: 探索用プローブ盤面 `P=16` 上の出力ビット署名（ハミング一致率 `>= 0.95`）により、異なる潜在スロットを同一行動／同一述語へ正規化。
   - **層 1 — 手順マクロ抽出（Concrete Macro MDL Mining）**: 反復 Byte-Pair MDL 圧縮（`freq * 1.0 - mdl_overhead > 0`）により頻出 2 手部分列 `(u -> v)` を自動抽出し、`DynamicChunkMemory` に `origin="auto_macro"`, `name="自動手順k"` として登録（無変化・縮退候補はプローブ盤面で自動除外）。
   - **層 2 — 複合条件部分木昇格（Predicate Concept Promotion）**: 異なる複数行動と共起する頻出 Depth-2 複合条件木 `P_k` を自動発見し、新しい 1 原子述語 `AutoPredicate`（`name="自動条件k"`）として登録。`eval_tree_cond_expr_mask` により Depth-3/4 条件木および `K=3` 少数例課題で直接参照可能にする。
   - **層 3 — 穴あきリレースキーマ抽出（Parameterized Attribute-Relay Anti-Unification）**: 具体マクロの重複を排した上で、異なるインスタンス間で「第 1 手が属性 `attr_a` を値 `v` へ書き換え、第 2 手が `attr_a == v` に反応して行動する」因果パターンが一定数（`>= 5` 異なる事例）見られたとき、穴あきスキーマ `AutoSchema(kind="attr_relay", attr_idx=a)` へ昇格。
3. **神経ライブラリ想起器（`AbstractionRetriever`）＋ 言語別名連携**:
   - 連続的なプローブ行動署名からライブラリ要素をゼロショット符号化する `AbstractionRetriever`（約 `0.8M` パラメータ）が、新規課題の盤面対 `(support_x, support_y)` から有望な自発発見マクロ／述語／リレー属性・値を先読みランキングし、世界モデル検算で確定する。
   - `DynamicChunkMemory.bind_alias(target, alias)` により、自発発見チャンクに後から人間が与えたギリシャ文字等の別名を紐づけ、Phase 5B `CompoundSentenceToProgram` からそのまま呼び出せる。

## 3. 事前登録した成功基準・維持基準（3 シード平均 `s42 / s43 / s44`）

- **6A（手順マクロ自律発見 → 長期ホライゾン・思考コスト削減）**:
  - 未見 **4 手合成**（`test_4step_macro_id` / `test_4step_macro_comp_ood`、同一マクロ探索深さ制限下）: `>= 0.80` かつ 抽象化 OFF 比 `+40pt` 以上
  - 未見 **5〜6 手合成**（`test_56step_macro`）: `>= 0.65`
  - 世界モデル評価呼出数（`wm_calls`）削減率: `>= 30%`
- **6B（複合条件部分木昇格 ＋ 穴あき類推転移）**:
  - **Depth-3 転移**（`test_depth3_transfer`）: `>= 0.82`
  - **Depth-4 転移**（`test_depth4_transfer`）: `>= 0.70`
  - **少数例（`K=3`）転移**（`test_fewshot_k3`）: 抽象化 OFF 比 `+15pt` 以上
  - **`COMP_OOD` リレースキーマ転移**（`test_relay_comp_ood`）: `>= 0.80`
- **6C（安全性・言語別名統合）**:
  - 矛盾混入ストリームでの毒マクロ/毒条件混入率: `< 0.02`
  - 無構造ランダム流での誤抽象化（偽マクロ/偽条件率）: `< 0.05`
  - 自発発見概念＋言語別名呼び出し成功率: `>= 0.90`（`truncation_count == 0`）
- **維持基準**:
  - 既存単体テスト **78 件** 全合格（退行 0）、Peak VRAM `< 2.5 GB`、正規表現/辞書解析/`rule_id`/`COMP_OOD`/ギリシャ文字学習リークゼロ

## 4. タスク一覧
- [x] Task 6-0: 詳細設計書 `docs/designs/phase6_spontaneous_abstraction.md` 作成＋`project.md` §12 登録
- [x] Task 6-1: `env_graph/abstraction_world.py`・`tests/test_phase6_abstraction_env.py`・`data_graph/phase6` 生成
- [x] Task 6-2: `models/chunk_memory.py` 別名拡張＋`models/abstraction_library.py`・`tests/test_phase6_library.py`
- [x] Task 6-3: `models/abstraction_reasoner.py`・`tests/test_phase6_reasoner.py`・`train_phase6_retriever.py`（`s42/43/44`）
- [x] Task 6-4: `evaluate_phase6_abstraction.py`（3 シード OFF vs ON・言語統合・簡素 HTML `outputs/phase6_abstraction_trace.html`）
- [x] Task 6-5: 全 `pytest -q` 単独回帰＋`project.md` §12 完了記録
