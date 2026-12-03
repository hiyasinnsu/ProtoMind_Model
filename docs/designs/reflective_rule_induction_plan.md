# 反省的規則帰納・再帰メタ検証 設計書（Reflective Rule Induction & Metacognitive Reification）

## 1. 認知科学的根拠と統合目標（2026-11-29 合意）

本設計は、言語獲得前から働く **暗黙の前駆体（生得的基盤）** と、経験・言語・論理教育によって後から獲得される **明示的推論規則＋宣言的メタ制約（自己検算）** の二層構造を `ProtoMindCore` へ統合する。

1. **三段論法・関係推移律の MDL 帰納（`MDLRuleInducer`）**
   - 「`A は B`・`B は C`・`A は C`」や「`parent(A,B) ∧ parent(B,C) ⇒ grandparent(A,C)`」のような観測事実の連鎖から、個別の語や言語に依存しない抽象関係規則 $R_1(X, Y) \land R_2(Y, Z) \to R_3(X, Z)$・性質継承規則 $R(X, Y) \land P(Y) \to P(X)$・対称規則 $R_1(X, Y) \to R_2(Y, X)$ を帰納する。
   - 総当たり探索を行わず、長期記憶（`LongTermMemory`）に実在する連鎖だけを疎列挙し、**真の MDL（規則＋例外リスト）圧縮** により「少数例外（例：ニワトリは鳥・飛べない）があっても、原則則 1 本＋例外リストで記述長短縮利得 $> 0$ かつ精度 $\ge 0.70$ なら昇格する」2 段階規則を採用する：
     - **`strict` 則**（例外 0、`confidence = 1.0`）
     - **`default` 則**（例外あり、`confidence = support / (support + counterexamples)`。既知例外は直接記憶が常に優先上書きし、例外自体は `what_is_unknown()` の `unexplained_exception` として自覚、厳密論理学モード時は `require_zero_counterexample_rule` で区別可能）。

2. **生得的基盤と後天的学習の明示的分離（`docs/principles.md` 原則 #6）**
   - 生得的な低層前駆体（直接記憶照合・矛盾検知・3 種の分からなさ検知・オン／オフ切替可能な `enable_innate_inheritance`）と、MDL で帰納獲得された推論規則を `ThoughtBox.inference_provenance`（`"direct"` | `"induced_rule"` | `"innate"` | `"meta_rejected"`）と `rule_id` で明確に切り分ける。これにより、`enable_innate_inheritance=False` の条件でも具体例から推論規則を後から帰納できるか検証（アブレーション）できる。

3. **思考過程の作業机への再対象化（Reification: `InferenceTrace` on `WorkingDesk`）**
   - 「前提命題群・適用規則・推論方向・結論命題」を `InferenceTrace` として外から学んだ命題と同じ作業机（`WorkingDesk`）に並べる（`WorkingDesk.reified_items()`）。思考過程自体が知識と同じテーブル上の検査対象になることで、初めて学んだ知識を自分の思考に還元できる。

4. **監視→制御の再帰メタ検証ループ（Nelson & Narens: `MetaConstraint` + `ReflectiveVerifier`）**
   - 学んだ宣言的検証則（例：`forbid_converse_leap`＝「`P→Q` から逆 `Q→P` を対称規則なしに飛躍させない」、`forbid_contradicted_premise`、`forbid_unverified_identity_transfer`＝「`TENTATIVE` / `unresolved_difference` ペア間で安易に性質を移さない」、`require_zero_counterexample_rule`）を、`WorkingDesk` 上の `InferenceTrace` に照合してから `ThoughtBox` を確定する。
   - 違反時は推論を棄却して `STATE_UNKNOWN`（`unknown_kind="invalid_inference"`, `inference_provenance="meta_rejected"`）へ降格し、`what_is_unknown()` に明示記録する。既存チェックポイント（`v3.4`〜`v3.7`）との埋め込み次元互換性を保つため、`N_UNKNOWN_KINDS = 4` は変更しない。

---

## 2. データ構造と主要 API（[models/reflective_logic.py](file:///f:/GLM_PROJECT/PROTO_MIND/models/reflective_logic.py)・[models/protomind_core.py](file:///f:/GLM_PROJECT/PROTO_MIND/models/protomind_core.py)）

- `InducedRule`: `rule_id`, `kind` (`"rel_chain"` | `"prop_transfer"` | `"rel_symmetry"`), `rel1`, `rel2`, `head_rel`, `support`, `counterexamples`, `mdl_gain`, `provenance="induced_rule"`, `active`
- `MetaConstraint`: `constraint_id`, `kind` (`"forbid_converse_leap"` | `"forbid_contradicted_premise"` | `"forbid_unverified_identity_transfer"` | `"require_zero_counterexample_rule"`), `target_rel`, `description`, `active`
- `InferenceTrace`: `trace_id`, `turn_id`, `premises`, `conclusion`, `rule_id`, `provenance`, `direction`, `relation_id`, `involved_entities`, `status` (`"accepted"` | `"rejected_by_meta"` | `"revised_by_meta"`), `violated_constraints`
- **MDL 利得式**:
  - `rel_chain`: $\text{gain} = \text{support} \cdot \log_2(\max(2, |\mathcal{C}|)) - \text{rule\_cost\_bits} - \text{penalty} \cdot \text{counterexamples}$
  - `prop_transfer`: $\text{gain} = 1.5 \cdot \text{support} - \text{rule\_cost\_bits} - \text{penalty} \cdot \text{counterexamples}$
  - `rel_symmetry`: $\text{gain} = \text{support} \cdot \log_2(\max(2, |\mathcal{C}|)) - \text{rule\_cost\_bits} - \text{penalty} \cdot \text{counterexamples}$（非対称連鎖があれば反例計上）

---

## 3. 次段 Phase #1（最小入れ替え区間・動的語彙）との接続

1. 最小入れ替え可能区間（`あま | い`, `walk | ed`）で語・関係を抽出し、`GrowingUnitTree` と `ConceptRegistry` を接続。
2. 同一文脈枠に入る候補語同士（例：`りんご` と `ぶどう`）は `TENTATIVE`／`unresolved_difference` を経て分化・統合され、`forbid_unverified_identity_transfer` により未確認のまま誤って知識移転するのを防ぐ。
3. 蓄積した関係連鎖・性質から `MDLRuleInducer` が三段論法や継承規則を帰納し、`ReflectiveVerifier` が自分の推論過程を同じ `WorkingDesk` 上で検算する。
