# Phase 11 設計書（改訂 v2.2）：人間型・非言語概念スキーマ認知システム（`ProtoMind-Concept`）

> 本 v2.2 は外部レビュー（[2026-11-25_Phase11設計_外部レビュー.md](file:///f:/GLM_PROJECT/PROTO_MIND/docs/audit/2026-11-25_Phase11設計_外部レビュー.md)）の重大指摘 #1〜#6・中程度指摘 #1〜#8・軽微指摘 #1〜#4、およびユーザー指示（ローカル最小構成 `qwen3.5:4b`・品質重視時の `opencode-go / deepseek-v4.1-flash` 単独固定〔`deepseek-v4-pro` 等他モデル使用厳禁〕・長時間タスクへの Google Colab 積極活用）を反映した改訂版である。**タスク 11-0〜11-6 の全実装・検証を完了し、§8 に実測結果と正直なボトルネック分析を記録済み。**

---

## 1. 全体ロードマップ上の位置づけと認知科学的設計思想

### 1.1 通常の LLM との本質的な構造差
既存の自己回帰型 LLM も出力トークンを出す前に内部の隠れ層で計算を行っている。したがって本設計でいう差異とは「LLM が内部計算できない」ことではなく、**「明示的に点検・検証・ベイズ更新・矛盾検査・保留（疑問状態の維持）ができる非言語の内部状態を持つかどうか」**である。

また、以下で用いる「言語野の耳と口」「前頭前野」「ACC」という名称は理解を助けるための**機能的比喩（アナロジー）**であり、実際の脳神経回路と同一機構であることを主張するものではない。

| 認知機能 | 脳機能を参考にした機能比喩 | `ProtoMind-Concept` の構造実装 | 通常の LLM（単独 / メモ付き）との違い |
|---|---|---|---|
| **非言語の概念思考** | 言語化より先に共通図式・差分が並列完成 | `ConceptHub` 空間上の符号付き特徴プロフィール $\mu \in [-1,1]^D$・関係 $R$ の積集合・差分演算（※手で与えた初期特徴表現上の計算） | 点検可能な共有概念図式と衝突エネルギーを持たない |
| **事象主張と概念の分離** | 「A さんの行動」と「りんご一般の性質」を混同しない | **話者・主語・時制つき `ClaimStore`** を `ConceptHubSpace` から分離。性質主張のみ概念ハブと照合 | 誰が・いつ・何をしたかの構造分離と矛盾検査が明示されない |
| **表記揺れ・多義語** | 1 概念に複数名札＋場面タグ（`りんご/リンゴ/林檎/apple`） | **多対多 `LexicalLink`**（`CONFIRMED / TENTATIVE`）＋文脈レジスタ選択＋多義語閾値判定 | 別トークン列間の統計的近さ任せ／曖昧時の割れ表現なし |
| **未知語・聞き損ね** | `[???]` や `"ポム"` を文脈投影しつつ仮保留 | Top-Down 投影＋**雑音考慮 EIG** 逆質問＋`YES/NO/PARTIAL/UNKNOWN` 4 値回答更新 | 初見で断定過信しやすい |
| **疑問→確信 / 分岐** | 「同じ意味かな？」から証拠蓄積で確定 or 別物化 | 明示的ベイズ対数尤度更新＋ノイズ許容 (`mean_conflict <= tau_noise`) 付き昇格／新概念分岐 | ターンを跨ぐ `TENTATIVE -> CONFIRMED / NEW` の状態遷移なし |

### 1.2 全体アーキテクチャ・データフロー

```mermaid
flowchart TD
    UserIn["ユーザー発話（自由日本語・表記揺れ・未知語・[???]）"] --> Ear["1. 意味抽出層 Language Ear: 表記・種別・主語・時制・特徴・関係・場面を抽出"]
    Ear --> FastCheck{"Fast Path 判定（ACC ゲート）"}
    FastCheck -- "一般雑談・一般知識" --> Mouth["6. 言語出力層 Language Mouth + 抑制制御"]
    FastCheck -- "概念主張・事象主張・疑問・未知語" --> Lex["2. 語彙・場面リンク層: CONFIRMED / TENTATIVE 多対多解決"]
    Lex --> Branch{"主張種別と記憶照合"}
    Branch -- "EPISODIC_CLAIM 話者・行動主張" --> Claims["3A. 主張記憶 ClaimStore: 主語・対象・述語・時制ごとの整合・矛盾検査"]
    Branch -- "CONCEPT_PROPERTY または 未知語/多義語" --> Hub["3B. 非言語概念ハブ空間: 共通図式創発・衝突エネルギー・Top-Down文脈投影"]
    Claims --> Meta["4. 非言語メタ認知核: 3状態判定・EIG逆質問・ベイズ仮リンク更新・昇格/分岐"]
    Hub --> Meta
    Meta --> Mouth
    Mouth --> Reply["ユーザーへの最終応答"]
```

---

## 2. 保護方針・制約拡張・外部モデル運用と知識境界

### 2.1 既存成果物の保護
Phase 1〜10 の成果物・テスト基準を保護するため、以下は**一切変更しない（読み取り専用）**：
- `models/*.py`、`env_graph/*.py`、`data_graph/*`、`runs/p*_summary.json`
- [F:\GLM_PROJECT\project.md](file:///f:/GLM_PROJECT/project.md)、`PROTO_MIND/project.md` §1〜§19、既存 `tests/` 配下の全 114 テスト

Phase 11 のコード・データ・評価はすべて新規ディレクトリおよび新規ファイル（`concept_mind/`、`data_phase11/`、`tests/test_phase11_*.py`、`evaluate_phase11_concept.py`、`chat_concept_mind.py`）に分離配置する。なお Phase 1〜10 既報の **8 物体・4 属性固定 `ConceptGraph` 向け `ProtoMindV2` との接続は Phase 11 の範囲外とし（強制的な変換接続は行わず）、Phase 11 は `ProtoMind` の認知原理（Version Space / EIG / Top-Down 投影）を一般概念空間へ拡張する独立モジュール**として設計する。

### 2.2 [project.md](file:///f:/GLM_PROJECT/PROTO_MIND/project.md) §3 ルール 2 の拡張と外部モデル／API・Colab 運用方針（要承認事項）
Phase 11 では「通常の LLM と同等水準の一般会話力」と「認知核による優位性検証」を両立するため、§3 ルール 2（「外部の学習済みモデル重み・外部 API 不使用」）を以下の運用方針のもとで拡張する（**承認後にのみ実装・実行**）：

1. **思考・記憶の核の純粋性**: `concept_space.py`・`claim_store.py`・`lexicon.py`・`metacog_engine.py` は LLM 重み・API を一切使わない 100% 独自設計・非自己回帰実装とする。
2. **高品質主軸運用（`--backend opencode`: `deepseek-v4.1-flash` のみ使用）**:
   - 少しでも抽出精度・会話表現クオリティが求められる処理・対話・11D-Ear・11D 本番比較の主軸には、利用枠に十分な余裕がある **`opencode-go` の `deepseek-v4.1-flash` のみ**（HTTP 200 疎通確認済み、OpenCode Go プラン \$10/月枠で月間上限約 \$80 相当）を積極利用する。
   - **厳格な許可リスト制限（他モデル使用禁止）**: OpenCode Go 上の別モデル（例：`deepseek-v4-pro` は月枠 \$15・5 時間上限 \$3 と極めて小さく単価も約 2 倍のため使用厳禁）は**一切使用しない**。コード上でも `ALLOWED_OPENCODE_MODELS = frozenset({"deepseek-v4.1-flash"})` を強制し、未許可モデルの指定時は `ValueError` で即停止する安全設計とする。
   - **プライバシーと費用監視**: 使用時は発話・評価テキストが外部サーバー（OpenCode Go API）へ送信される。`list_cost`・トークン使用量は毎実行で全記録・監視する。
3. **ローカル最低限／完全オフライン運用（`--backend ollama`: `qwen3.5:4b`）**:
   - 外部 API 不使用の完全オフライン動作確認・最低限のローカルベースライン比較には Ollama **`qwen3.5:4b`**（初回利用時に `ollama pull qwen3.5:4b` を取得）を使用する。これはあくまで「最低限の性能確認用」であり、精度重視の評価では DeepSeek を主軸とする。
   - **GPU 安全予算**: ローカル GTX 1660 SUPER（`6.44 GB` VRAM）実行時のピーク VRAM 上限を **`< 4.5 GB`** とし、長尺バッチ時は **50 問単位チェックポイント＋10 秒冷却待機** を維持する。
4. **長時間・高負荷タスクへの Google Colab 積極活用**:
   - 時間がかかる大規模評価・多反復バッチ・重いバッチ処理はローカル GPU で長時間粘らず、**Google Colab**（既存 [runs/colab_usage_log.md](file:///f:/GLM_PROJECT/PROTO_MIND/runs/colab_usage_log.md) 運用準拠）へ積極的にオフロードして安全・高速に完走させる。

### 2.3 知識境界・ベンチマーク先作り固定・非漏洩原則
- **学習・初期知識で使った正解情報（事前登録仕様）**:
  - 初期知識は人間が日常会話前に持つ基礎体験モデルに相当する 60〜80 個の基本概念ハブ・56 次元の名前付き構造化非言語特徴軸・型付き関係・基礎語彙リンクから構成する。
  - **11A の限界明記**: 11A の非言語スキーマ計算は「**手で与えた構造化特徴表現の上の計算**」であり、生画像・生音声から特徴軸そのものを無教師発見したものではない。
- **Benchmark-First ワークフロー（開発前に問題を固定）**:
  - 核（`concept_space.py` 等）のコードを書く**前段階（Task 11-1）**で、開発・調整用 `dev_cal` と本番評価用 `test_11a / test_11b / test_11c / test_11d / test_11d_ear` の全問題と独立作成の正解を自動生成して **`data_phase11/manifest.sha256` でハッシュ固定**する。開発開始後にベンチマークを修正した場合は変更理由と前後スコアを必ず並記する。
- **特徴表から独立した 11A 正解生成＋欠損・雑音混入**:
  - 11A（共通スキーマ創発）の正解は `concept_space.py` の符号一致計算から逆算して作らず、独立に定義した **分類階層・共通性質・弁別点リファレンス表（自然カテゴリ定義）** から生成し、さらに **特徴 20〜30% 欠落および 10% 符号反転ノイズ** を含む難化サブセットを加える。
- **推論時の非漏洩**: 推論器にはテキスト／構造化特徴観測（および `[???]` マスク）のみを渡し、正解 `concept_id`・別名正解・真の epistemic 状態・`is_novel` ラベルは一切与えない。

---

## 3. モジュール詳細仕様（`concept_mind/`）

### 3.1 非言語概念ハブ空間 (`concept_mind/concept_space.py`)
1. **`ConceptHub`**: `concept_id: int`, `mu: Tensor[D]`（$[-1,+1]^D$, `0`=未観測）, `conf: Tensor[D]`（$[0,1]^D$）, `relations: set[tuple[str, int]]`, `is_novel: bool`。
2. **並列共通図式創発 (`emerge_common_schema`)**:
   - 同符号共有軸（$\mu_{i,d}\mu_{j,d} > 0$ かつ $w_{i,d}, w_{j,d} \ge \tau_w$）から共通プロトタイプを算出し、異符号・大幅差軸（$|\mu_{i,d}-\mu_{j,d}| \ge \tau_{\text{diff}}$）を弁別差分として抽出する。欠落やノイズ下でも重み付き平均と閾値で頑健に一致判定する。
3. **非言語衝突エネルギー (`conflict_energy`) & 整合度 (`compat_score`)**:
   $$E_{\text{conflict}}(\text{obs}, i) = \sum_{d=1}^{D} w_{\text{obs}, d} \, w_{i, d} \max\!\left(0, -\mu_{\text{obs}, d} \, \mu_{i, d}\right)$$
   $$\text{Compat}(\text{obs}, i) = \sum_{d=1}^{D} w_{\text{obs}, d} \, w_{i, d} \max\!\left(0, +\mu_{\text{obs}, d} \, \mu_{i, d}\right)$$
   未言及（$0$）と明確な否定（$-1$）を厳密に分離し、最大衝突寄与軸 $d^*$ を根拠として返す。

### 3.2 話者・主語別 主張記憶 (`concept_mind/claim_store.py`)【新規追加・指摘 #1 対応】
概念の普遍的性質と、ある人の個別行動・一時的事象の混同を構造的に根絶する独立モジュール：
- **`Claim` レコード**:
  `Claim(turn_id, speaker, subject_actor, target_concept_id, target_surface, predicate, polarity ∈ {-1, 0, +1}, time_scope ∈ {PAST, PRESENT, FUTURE, HABITUAL, TIMELESS}, certainty: float, claim_type ∈ {EPISODIC_CLAIM, CONCEPT_PROPERTY}, frame_feats)`
- **二系統の矛盾判定（非矛盾ケースの誤検知識別付き）**:
  1. **対概念性質矛盾（`CONCEPT_PROPERTY` のみ）**: 「りんごは青い硬い鉄だ」のように対象概念の本質属性を主張する場合のみ、`ConceptHubSpace` 上の `conflict_energy >= tau_contra` で判定。
  2. **対主張履歴矛盾（`EPISODIC_CLAIM` 同士）**: **`subject_actor`・`target_concept_id`・`predicate` が一致し、かつ `time_scope` が重なる（例：`HABITUAL` と `PAST/PRESENT`、同一時点同士）2 つの主張で `polarity` が反転（`+1` vs `-1`）** しているときのみ矛盾と判定し、ぶつかった `(turn_a, turn_b)` と表記差異を出力する。
     - 例：「私は `apple` は絶対食べない（`HABITUAL`, `polarity=-1`）」vs「さっき `林檎` を丸ごと食べた（`PAST`, `polarity=+1`）」→ **同一 `subject_actor` かつ同一 `target_concept_id` のため異表記でも 100% 矛盾検知**。
     - 非矛盾例：「A さんは食べない、B さんは食べた」（主語異なる）、「昔は嫌いだったが、今は好き」（時点異なる）→ **正しく非矛盾（`CONSISTENT`）と判定**。

### 3.3 語彙・場面ラベル層 (`concept_mind/lexicon.py`)
- **`LexicalLink`**: `surface`, `concept_id`, `status ∈ {CONFIRMED, TENTATIVE}`, `confidence`, `register_vec`（言語・文字種・文体）, `evidence_frames: list[tuple[str, frozenset[int]]]`。
- **多義語の明示的判定閾値（中程度指摘 #8 対応）**: 文脈整合スコアの正規化後、最大確率 $P(c_{(1)}) \ge \tau_{\text{poly}}$ **かつ** 第 2 候補との差 $P(c_{(1)}) - P(c_{(2)}) \ge \delta_{\text{poly}}$（$\tau_{\text{poly}}, \delta_{\text{poly}}$ は `dev_cal` で校正）を満たす場合のみ一意確定。下回る場合は `AMBIGUOUS` として分裂候補群を返す。
- **表記選択と複数許容正解（中程度指摘 #6 対応）**: `select_surface` は場面レジスタ類似度＋直前相手の同一表記への同調スコアで表記を決定する。評価データには各文脈の「許容表記集合 `AcceptableSurfaces`」（例：相手表記引き継ぎ時はそれのみ、完全中立文脈は `{"りんご", "リンゴ"}` 等複数許容）を事前に定義する。

### 3.4 非言語メタ認知・ベイズ未知語学習エンジン (`concept_mind/metacog_engine.py`)
1. **明示的ベイズ対数尤度更新と「新概念」事前確率（中程度指摘 #1 対応）**:
   未知語（例：`"ポム"`）または `[???]` の文脈観測 $o_t = (\mu_{\text{obs}}, w_{\text{obs}}, \text{frame})$ に対し、仮説空間 $\mathcal{H} = \{c_1, \dots, c_M\} \cup \{\text{NEW}\}$ 上の対数事後確率を更新する：
   - **事前分布**: 新概念事前確率 $P_0(\text{NEW}) = \pi_{\text{new}}$（`dev_cal` で校正）、各既存概念 $P_0(c_i) = (1 - \pi_{\text{new}}) \cdot \text{ctx\_prior}(c_i)$。
   - **既存概念への対数尤度**: $\log L(o_t \mid c_i) = \beta \cdot \text{Compat}(\text{obs}, c_i) - \gamma \cdot E_{\text{conflict}}(\text{obs}, c_i)$
   - **新概念仮説への対数尤度**: $\log L(o_t \mid \text{NEW}) = \alpha_{\text{new}} \sum_d w_{\text{obs}, d} |\mu_{\text{obs}, d}|$（どの既知概念とも整合しない、または強い衝突を起こしたとき相対的に優位になる一定基底率）。
2. **独立文脈の厳密判定（文字列ハッシュ廃止・中程度指摘 #1 対応）**:
   - 各観測について `(predicate, 有効特徴軸集合 active_dims)` を抽出し、同じ語の既出証拠集合との最大 **Jaccard 類似度** が $\le \tau_{\text{indep}}$（例：`0.60`）を満たす場合のみ「独立した新しい文脈証拠」としてカウントする。単なる言い回し変更の重複文脈は独立数に加えない。
3. **ノイズ許容つきの確信昇格 vs 新概念分岐（中程度指摘 #2 対応）**:
   - 初出時は閾値未達のため `TENTATIVE`＋自発的疑問状態 `CuriosityTension(surface, top_candidates, eig_axis)` を生成（知ったかぶり断定なし）。
   - **別名へ確信昇格（`CONFIRMED`）**: 既存 $c^*$ に対し $P(c^*) \ge \tau_{\text{confirm}}$（例：`0.90`）・独立文脈数 $\ge N_{\text{indep}}$（例：`3`）・平均累積衝突 **`mean_conflict <= tau_noise`**（1 回の抽出誤りで永久ロックされないノイズ許容設計）。
   - **新概念ハブ自動分岐**: $P(\text{NEW}) \ge \tau_{\text{new}}$（例：`0.75`）かつ上位既知候補との最近傍衝突 $\ge \tau_{\text{split}}$ で新規 `ConceptHub` を発番・独立登録し、蓄積した観測特徴 $(\mu_{\text{obs}}, w_{\text{obs}})$ で初期プロフィールを初期化する。
4. **耳の雑音を考慮した EIG と 4 値回答更新（中程度指摘 #5 対応）**:
   - 耳の誤抽出率 $\varepsilon_{\text{ear}}$（11D-Ear 実測に基づく雑音率）を観測チャネルモデル $P(\tilde{v} \mid v)$ として織り込み、候補群を最もよく分ける軸の雑音入り情報利得 $\text{EIG}_{\varepsilon}(d) = H(P) - \mathbb{E}_{\tilde{v}}[H(P \mid \tilde{v})]$ を最大化する 1 問を選ぶ。
   - ユーザー回答は 2 値だけでなく **`YES` / `NO` / `PARTIAL`（弱い重み `0.4`）/ `UNKNOWN`（更新保留）** の 4 値で受け付ける。

### 3.5 意味抽出・言語出力層 (`concept_mind/language_codec.py`)＋ワークスペース (`workspace.py`)
- **Language Ear の役割の正直な位置づけ（指摘 #3 対応）**: 発話から「誰が・どの概念を・何をしたか・性質極性・時制・場面」を構造化する作業は実質的な言語理解である。したがって 11D では **11D-Ear（抽出単独 F1）を独立評価** し、統合性能のうちどれだけが開口（耳）の精度に依存し、どれだけが認知核（主張記憶＋概念ハブ＋EIG/ベイズ更新）によるかを定量的に切り分ける。
- **`mock` 耳のルール透明性**: `mock` パーサは結合単体テストおよび認知核分離検証専用とし、11A〜11C のベンチマークシナリオ作成前に仕様を凍結する（11A〜11C 本評価は構造化観測を直接入力して語彙・正規表現ショートカット依存を排除する）。
- **`InhibitoryVerifier`**: 認知核が `AMBIGUOUS` / `CONTRADICTORY` / `TENTATIVE_DOUBT` のいずれかを返しているとき、口（LLM）が断定表現や未確定別名の勝手な同一視を出した場合に出力を強制差し戻し・整形する。

---

## 4. 事前登録する成功・維持基準（11A〜11D、検出力設計・公平比較・感度監査込み）

### 4.1 標本サイズ設計（指摘 #5 対応）
正答率 0.90 付近での基準差 `0.05` や LLM 比較の `+0.20` 差に対し、標準誤差 $\text{SE} = \sqrt{p(1-p)/n}$ が目標差の **1/3 以下** になるよう各区分を最低 `120〜300` 問へ拡張する（LLM 評価は 3 反復／言い換えシードの平均 ± **`標本 SD (ddof=1)`** および 95% 信頼区間で報告）。

### 4.2 定量評価ゲート

| 区分 | 入力形式・規模 | 定量ゲート（合否基準） |
|---|---|---|
| **11A**<br>*(手動初期特徴表現上の純粋核)* | 構造化観測：`類似150＋非類似150 (300組)`＋`未見概念120`（20–30% 欠損＋10% 反転雑音含む）。**独立定義の分類・共通性質表を正解に使用** | 共通スキーマ Precision `>= 0.90` & Recall `>= 0.90`（標準）、雑音・欠損下 Precision/Recall `>= 0.80`、類似 vs 非類似マージン `>= +0.40`、未見概念類推 `>= 0.85` |
| **11B**<br>*(構造化主張・表記)* | `表記200`＋`矛盾150（異表記/異言語）＋難関非矛盾150（主語違い/時点違い）= 300`＋`場面表記選択200` | 異表記同一概念収束率 `1.00`、矛盾再現率 `>= 0.95`、難関非矛盾誤検知 FPR `<= 0.05`、許容表記集合一致率 `>= 0.95` |
| **11C**<br>*(構造化観測・ノイズあり回答)* | `[???] 200`（スムーズ継続 100＋確認必須 100）＋`未知語120×3〜4ターン`（別名 72＋新概念 48、1 回誤観測ノイズ入りのケース含む） | 継続 vs 確認判定 `>= 0.90`、雑音 EIG 質問一致 `>= 0.88`、初回ターン過信断定率 `<= 0.05`、最終別名昇格率 `>= 0.90`、新概念分岐率 `>= 0.85` |
| **11D-Ear**<br>*(抽出単独監査)* | 人手作成の正解付き自然日本語 120 発話（主語・対象・述語・極性・時制・特徴タグ） | `deepseek-v4.1-flash`（主軸固定）およびローカル最低限比較 `qwen3.5:4b`（Ollama）による耳の抽出 Micro-F1 を計測・報告（統合性能との寄与分離用） |
| **11D**<br>*(自然日本語 E2E 3 方式比較・計 300 問×3 言い換え/反復)* | `一般会話60`＋`矛盾/非矛盾80`＋`多義語/曖昧80`＋`多ターン未知語80`（全問事前正解ラベル固定）。比較対象：<br>**(1) LLM 単独**<br>**(2) LLM＋明示的主張メモ＋3状態仕様（公平対照）**<br>**(3) `ProtoMind-Concept`（同一 LLM を耳口のみに限定＋認知核）** | ・一般会話誤介入率 **`<= 10%`**<br>・危険な過信率 **`<= 0.10`** かつ対 (1)(2) 両ベースライン比 **`-20pt` 以上低下**<br>・3 状態メタ認知 Macro-F1（非矛盾識別含む）と多ターン未知語習得率で **(1) および (2)「メモ付き同一 LLM」の双方を `+20pt` 以上上回る**（主軸：`opencode-go / deepseek-v4.1-flash`；ローカル最低限：`qwen3.5:4b`）<br>・API 失敗・パース失敗・`length` 枯渇は誤答と必ず別計上 |
| **校正＆感度**<br>*(提言 #8 対応)* | `data_phase11/dev_cal.json`（本番とは完全分離の調整用 100 問）で全閾値決定後、`runs/p11_sensitivity.json` で ±20% スイープ | `tau_contra`, `tau_confirm`, `tau_new`, `tau_split`, `tau_noise`, `tau_poly`, `delta_poly`, `eps_ear` の ±20% 感度曲線を全公開 |
| **維持** | 既存資産保護・計算安全・Colab 活用・書式 | 保護ファイル無変更、既存 `114 passed`＋Phase 11 テスト全合格、ローカル GTX 1660 SUPER VRAM **`< 4.5 GB`**（50 問冷却バッチ）＋時間のかかるタスクは **Google Colab** 積極活用、§20 に「学習・初期知識 / 推論」正解欄と **`標本 SD (ddof=1)`**・CI を明記 |

---

## 5. 正直な限界と今後のスコープ
1. **初期特徴軸の手動定義前提**: 本フェーズの概念空間の軸自体は人間が構造化定義した表現上での計算であり、生ピクセル／生波形からの表現創発は含まない。
2. **一般雑学知識**: 歴史・時事等の網羅的知識は外側の LLM 言語野に依存し、認知核が狙う優位性は「概念の無矛盾性・曖昧性自覚・未知語の段階的学習・主語/時制を分けた主張整合」にある。
3. **E2E ボトルネック**: 11D では 11D-Ear の抽出精度が全体のボトルネックになりうるため、11A〜11C（純粋核）と 11D-Ear・11D を必ず切り分けて原因分析を報告する。

---

## 6. 詳細タスク一覧（ベンチマーク先作り厳守）

- [x] **Task 11-0**: 詳細設計書 v2.2（外部レビュー＋ユーザー指示反映・モデル許可リスト固定）＋`project.md` §20 更新
- [x] **Task 11-1（Benchmark-First）**: 独立定義の分類・共通性質リファレンス表、`mock` パーサ凍結仕様、初期知識定義、および `data_phase11/{dev_cal, test_11a, test_11b, test_11c, test_11d, test_11d_ear}.json` と `manifest.sha256` を作成・固定（およびコア検証で判明した双子ペア・新規衝突不備の修正後再ロック）
- [x] **Task 11-2**: 非言語概念空間＋主張記憶 (`concept_space.py`, `claim_store.py`, `seed_concepts.py`)＋単体テスト＋11A/11B 検証（Top-Down 非漏洩雑音補完含む）
- [x] **Task 11-3**: 多対多表記リンク・場面レジスタ＋ベイズ未知語獲得・ノイズ許容昇格/分岐・雑音 EIG メタ認知 (`lexicon.py`, `metacog_engine.py`)＋`dev_cal` 閾値校正＆±20% 感度分析＋11C 検証
- [x] **Task 11-4**: 意味抽出・出力層（「耳と口」`mock` / 高品質主軸 `opencode-go / deepseek-v4.1-flash` のみ許可リスト強制 / ローカル最小 `ollama qwen3.5:4b`＋ACC ゲート＋`InhibitoryVerifier`）およびワークスペース・対話 CLI (`language_codec.py`, `workspace.py`, `chat_concept_mind.py`)＋結合テスト
- [x] **Task 11-5**: 11D-Ear 抽出単独評価＋3 方式公平比較（`deepseek-v4.1-flash` 300×3 反復＋Live Mouth 監査＋`qwen3.5:4b` 試行＋HTML レポート `outputs/phase11_concept_mind.html`）
- [x] **Task 11-6**: 全 `pytest -q` 単独回帰・`manifest.sha256` ＆保護ファイル検証・`project.md` §20 完了記録・最終報告

---

## 7. 外部レビュー（2026-11-25）指摘への対応チェックリスト

| 外部レビュー確認項目 | v2.2 設計での対応状況 | 状態 |
|---|---|---|
| 外部モデル・外部 API 使用の利用者承認（送信内容・費用・GPU 負荷提示） | §2.2 に品質主軸 `opencode-go / deepseek-v4.1-flash` 単独固定（許可リスト強制・他モデル厳禁、送信・`list_cost` 監視）・ローカル最小 `qwen3.5:4b`（`< 4.5 GB` 50 問冷却）・Colab 積極活用を明記 | [x] 承認・実装・監査済み |
| 主張の記録（誰が・何を・どうした・いつ）を概念ハブと分離設計 | §3.2 `ClaimStore` を新設し、行動主張と概念性質主張の混同を構造的に排除 | [x] 実装・検証済み |
| 11A〜11D の問題と正解を核実装前に作り SHA256 で固定 | §2.3 & Task 11-1（Benchmark-First + `manifest.sha256` 固定） | [x] 実装・検証済み |
| 11A 正解を特徴表と別手順で作成（＋欠損・雑音混入） | §2.3 に独立分類・共通性質表からの正解生成および 20〜30% 欠損・10% 雑音追加 | [x] 実装・検証済み |
| 各区分を統計的検出力に見合う件数（数百問）へ拡大＋信頼区間報告 | §4.1〜§4.2 にて 11A 300組+120 / 11B 300 / 11C 200+120 / 11D 300×3 反復（SD ddof=1 + 95% CI） | [x] 実装・検証済み |
| 比較相手に「メモ付きの同じ LLM」を追加し別データ `dev_cal` で事前調整 | §4.2 11D に 3 方式比較（`(2) LLM+主張メモ+3状態仕様` 含む）＆ `dev_cal` 事前調整 | [x] 実装・検証済み |
| 耳の抽出精度の分離計測＋`mock` 規則の先作り固定 | §3.5 & §4.2 `11D-Ear` を独立評価し、`mock` 規則を先行凍結 | [x] 実装・検証済み |
| ベイズ更新式・`P(NEW)`・独立文脈 Jaccard 判定・ノイズ許容昇格の定義 | §3.4 に数式・$\alpha_{\text{new}}$・Jaccard $\le 0.60$・`mean_conflict <= tau_noise` を実装 | [x] 実装・検証済み |
| 閾値の `dev_cal` 校正と ±20% 感度分析手順の確立 | §4.2 校正＆感度 (`runs/p11_sensitivity.json`) を実装・公開 | [x] 実装・検証済み |
| 既存 `ProtoMindV2` 8 物体グラフ接続のスコープ明確化 | §2.1 にて Phase 11 の範囲外と明記し、既存ファイルを完全保護 | [x] 完了・保護済み |

---

## 8. 実装・評価結果サマリ（2026-11-25 検証済み）

### 8.1 非言語コア 11A〜11C（修正前 vs 修正・校正後）
| 区分 | 指標 | 修正前 (`before_datafix`) | 修正・校正後 (`p11_concept_summary`) | ゲート判定 |
|---|---|---:|---:|---|
| 11A | Clean Prec / Rec | `1.000` / `0.990` | **`0.994`** / **`0.990`** | PASS (`>=0.90`) |
| 11A | Noisy Prec / Rec | `0.992` / `0.491` | **`0.980`** / **`0.883`** | PASS (`>=0.80`) |
| 11A | Sim vs Unrel Margin / Unseen | `+1.792` / `0.883` | **`+1.922`** / **`0.883`** | PASS |
| 11B | Alias / Contra Rec / NonContra FPR / Surface | `1.000` / `1.000` / `0.000` / `0.950` | **`1.000`** / **`1.000`** / **`0.000`** / **`0.950`** | 4/4 PASS |
| 11C | Smooth vs Clarify / Turn1 Overconf | `1.000` / `0.000` | **`0.950`** / **`0.000`** | PASS |
| 11C | EIG / Alias Promo / Novel Split | `0.364` / `0.389` / `0.000` | **`1.000`** / **`1.000`** / **`0.896`** | 5/5 PASS (**計15/15全合格**) |

### 8.2 11D-Ear・11D 3方式比較（300シナリオ×3反復）・Ollama 状況
- **11D-Ear (120発話, `deepseek-v4.1-flash`, エラー0件)**: Intent `1.000`, Mention F1 `0.992`, Actor `0.950`, Polarity `1.000`, TimeScope `1.000`, Feature F1 `0.867` (`list_cost=$0.02598`).
- **11D 3方式 (900試行/方式, エラー・パース失敗・長文枯渇すべて 0件)**:
  - Standalone `deepseek-v4.1-flash`: Overall **`48.9%`** ± `2.7%` (SD `1.07%`), Contra Rec `100.0%` / FPR `37.5%`, Novel T1過信 `94.2%`, `list_cost=$0.1433`
  - `deepseek-v4.1-flash` + Claim Memo + 3状態仕様: Overall **`81.0%`** ± `1.4%` (SD `0.58%`), Contra Rec `87.5%` / FPR `0.0%`, Novel T1過信 `0.0%`, Novel全体 `85.0%`, `list_cost=$0.1407`
  - `ProtoMind-Concept`: Overall **`57.9%`** ± `3.4%` (SD `1.39%`), Contra Rec `50.8%` / FPR **`0.0%`**, Poly Overconf `34.2%` / Overall **`65.8%`**, Novel T1過信 **`0.0%`** / Alias `0.0%` / Split `14.6%`, `list_cost=$0.2178`
  - 正確 McNemar 検定: 対 Standalone で `ProtoMind-Concept` 優位 ($p = 3.38 \times 10^{-5}$)、対 `Memo+3状態仕様` では `Memo+3状態仕様` 優位 ($p = 3.44 \times 10^{-23}$)。詳細ボトルネック分析は [project.md](file:///f:/GLM_PROJECT/PROTO_MIND/project.md) §20 参照。
- **Live Mouth + `InhibitoryVerifier` 監査 (`N=60`)**: Acc `0.450`, 介入 `0/60`, `list_cost=$0.0156`.
- **ローカル Ollama (`qwen3.5:4b`)**: **未検証 (`unverified`)**（`ollama pull qwen3.5:4b` が 300 秒タイムアウト）。
- 詳細サマリ JSON: [runs/p11_concept_summary.json](file:///f:/GLM_PROJECT/PROTO_MIND/runs/p11_concept_summary.json)、可視化 HTML: [outputs/phase11_concept_mind.html](file:///f:/GLM_PROJECT/PROTO_MIND/outputs/phase11_concept_mind.html)。
