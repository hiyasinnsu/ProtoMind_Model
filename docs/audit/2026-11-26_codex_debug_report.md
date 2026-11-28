# Phase 12 v3 独立点検

最も重大なのは、**偶然の共起を見積もる計算に集計ミスがあり、意味が変わった返答も段階 6 の評価を通る**ことです。また、学習後に古い判定を使い続けるキャッシュの不具合を再現しました。この3点は、否定の学習、知ったかぶりの抑制、訂正の効果測定に直接影響します。

ファイルの変更・作成・削除や外部通信は行わず、`JPN_LLM` も参照していません。読み取り専用で Phase 12 の関連テスト **14 件が合格**し、v3 の二つのマニフェストに記載された **10 ファイルの SHA-256 がすべて一致**しました。以下では、実行で確認した結果とコード上の指摘を区別しています。

## 重大

1. **`rehear_rate` の分子と分母が異なるものを数えています。**  
   分母はホストごとに文字列順の先頭40候補を使います。分子は出現順の先頭40候補を使い、あるホストで対象になった組について、対象外のホストでの共起まで足します。**実測**では、親の発話と語形データを使った段階 2 の入力で、現行の係数は **0.547**、分子を分母と同じホスト・候補に限定すると **0.382** でした。同じ文集合を逆順で聞かせる小例でも係数が変わりました。さらに、同じホストの200枠に `X` と `Y` が各100回ずつ、重なりなしで現れる例では、補正前の期待値50が補正で0になり、判定は `unknown` でした。**修正案**は、観測数と期待数を同じホスト・候補集合で数え、共起が少ないという検定対象の現象を使って期待値までゼロにしないことです。 [char_alternation.py:151](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:151)

2. **共起を同義とみなすため、口が意味を変えても忠実度1.000になります。**  
   **保存結果と現行コードで確認**しました。`かぬはうごく` が `かぬはちいさいんだね` に変わり、`compare()` はこれを `paraphrase` と判定します。段階 6b は候補の採用と忠実度の採点に同じ判定を使います。§21 も採点の循環性を記録していますが、保存例には実際の意味の変化まであります。**修正案**は、候補を採用する条件から単なる共起を外し、評価では独立した基準で対象・性質・極性が保存されたかを判定することです。 [char_alternation.py:191](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:191) · [lm_mouth.py:109](F:/GLM_PROJECT/PROTO_MIND/baby_mind/lm_mouth.py:109) · [evaluate_v3_stage6.py:85](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage6.py:85) · [段階 6 保存結果:233](F:/GLM_PROJECT/PROTO_MIND/runs/p12v3_stage6_summary.json:233)

3. **新しい文を聞いても、概念側は古い比較結果と類似度を使い続けます。**  
   **実測**では、`aXa` と `aYa` を一度比較した後で `aYa / bXb / bYb` を追加すると、文字比較は `paraphrase` に更新されましたが、概念側の `_against()` は未判定のままで、キャッシュを消すと `consistent` になりました。類似度も同様で、別の語を追加した後、既存語 `ab` の `XT` の重みはキャッシュで **0.307**、再計算で **0.200** でした。先に何を尋ねたかが後の判定に影響します。**修正案**は、比較結果を語形学習の版に、ベクトルを文書頻度の版にひも付け、版が変わったら再計算することです。 [text_concepts.py:119](F:/GLM_PROJECT/PROTO_MIND/baby_mind/text_concepts.py:119) · [text_concepts.py:183](F:/GLM_PROJECT/PROTO_MIND/baby_mind/text_concepts.py:183) · [text_concepts.py:214](F:/GLM_PROJECT/PROTO_MIND/baby_mind/text_concepts.py:214)

4. **`negative_marker` の点数からは、どちらが否定か決まりません。**  
   **コード確認**では、候補は両側の文字列の対称差から選ばれ、どちら側に現れたかを保存しません。同じ語尾を含む重複区間も別の証拠として加点されます。未見語への適用には「否定側の方が長い」という形態上の仮定があり、既知の排他対を `polarity` に変換するときは、その条件さえ使いません。**実測**では、親の発話を混ぜると `い` が選ばれ、`あかいね` と `あかいのいいね` が矛盾になりました。**修正案**は、文脈をまたいで同じ働きをする証拠と、肯定・否定の向きを決める証拠を分け、向きが識別できない場合は保留することです。 [char_alternation.py:209](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:209) · [char_alternation.py:257](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:257) · [char_alternation.py:337](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:337)

5. **否定が2か所あると、比較結果が `paraphrase` になります。**  
   **実測**では、固定の語形データで学習した後、`りんごはあかいよ、いぬははしるよ` と `りんごはあかくないよ、いぬははしらないよ` を比べると、両区間が `polarity` なのに全体は `paraphrase` でした。最後の分岐が `n_pol` を確認していません。段階 6b の候補検査にも影響します。**修正案**は、言い換えを許可する条件に `n_pol == 0` を加え、複数命題の比較は確実に対応付けられた単位で行うことです。 [char_alternation.py:337](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:337)

6. **Poisson の有意確率は、現在の数え方では校正されていません。**  
   **コード確認**では、同じホスト内で枠数と各候補の出現枠数を固定し、枠を等確率で割り当てる場合、重なりの帰無分布は超幾何分布です。Poisson は疎な場合の近似です。現状は、同じ発話から作る重複区間の依存、話題ごとの出現機会の差、多数の候補対の同時検定も扱いません。数値計算にも別の問題があり、**実測**では `_poisson_cdf(800, 800)` が `0.0`、対数空間での計算では約 `0.5094` でした。この例は既定の比率条件で排他判定にはなりません。**修正案**は、まず同じ話題・会話・枠の中で候補を入れ替える帰無モデルを定め、会話単位で校正し、多重比較を管理することです。 [char_alternation.py:57](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:57) · [char_alternation.py:128](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:128) · [char_alternation.py:191](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:191)

## 高

7. **概念の根拠が、別の対象の事実でも成立します。**  
   **現行データで再現**しました。`かぬはきいろいよ` に対し、`いよ` を対象語として選んで、`うさぎはしろいよ` を根拠に確信度0.9の矛盾を返します。固定評価で学習文と完全一致する156件中の120件を調べると、**17件を矛盾**と判定しました。段階 4 の共起による補完も、語ごとの組が別々の文に出ていれば成立します。**修正案**は、同じ対象・性質・時点に結び付いた根拠だけで矛盾を判定し、既存の支持と反証を両方保持することです。共起は推測候補を探す用途に使えます。 [text_concepts.py:230](F:/GLM_PROJECT/PROTO_MIND/baby_mind/text_concepts.py:230) · [text_concepts.py:239](F:/GLM_PROJECT/PROTO_MIND/baby_mind/text_concepts.py:239) · [text_concepts.py:289](F:/GLM_PROJECT/PROTO_MIND/baby_mind/text_concepts.py:289)

8. **固定ハッシュは一致していますが、段階 2 の語形スコアは調整に使った問題の成績です。**  
   **記録とコードで確認**しました。計画では誤りの中身を見た問題を調整用に格下げすることになっていますが、`morph.json` の誤りを見て実装を調整した後も、同じ問題を主ゲートに使っています。段階 2 の合成データの **0.967** は再現し、別の否定セットも保存結果にあります。また、生成器のコメントと §21 は肯定を多くしたとしていますが、固定ファイルの内訳は **肯定484、否定1,116** です。評価スクリプトに実行時のマニフェスト照合もありません。**修正案**は、現行 `morph` を調整用と明記し、語・構文・会話を分離した新しい評価を固定して再測定することです。 [実装計画:20](F:/GLM_PROJECT/PROTO_MIND/docs/designs/phase12_v3_implementation_plan.md:20) · [build_v3_benchmarks.py:142](F:/GLM_PROJECT/PROTO_MIND/baby_mind/build_v3_benchmarks.py:142) · [evaluate_v3_stage2.py:38](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage2.py:38) · [project.md:2070](F:/GLM_PROJECT/PROTO_MIND/project.md:2070)

9. **段階 3・4・6 の正解に、記憶・推論・未知の区別を崩す箇所があります。**  
   **固定データで確認**しました。`KNOWN_SAME` と `TELL_SAME` はそれぞれ **120/156件**が正規化後に学習文と完全一致します。記憶の再認の測定には使えますが、未知の言い回しに答える力とは分けて集計する必要があります。また、排他群で `おおきい` と `ちいさい` を同時に成立させない仕様なのに、明示された `ちいさい` とカテゴリ既定の `おおきい` が共存する作り語が4語あります。`てらはちいさい？` のように、既定の性質と同じ排他群なのに「未知」とされる問題もありました。生成文の検査は、`とぶ` の事実に対して `とばない` や `とってもながい` も受理します。これは検査関数で再現し、固定データでの実際の極性誤りの総数は調べていません。別名の **1.000 は評価可能な10組中10組**で、欠落した2組は分母から外れています。**修正案**は、仕様の整合性と生成文の含意を固定前に検証し、完全一致・未見表現・未発見の別名をそれぞれ集計することです。 [build_v3_benchmarks.py:250](F:/GLM_PROJECT/PROTO_MIND/baby_mind/build_v3_benchmarks.py:250) · [build_v3_benchmarks.py:364](F:/GLM_PROJECT/PROTO_MIND/baby_mind/build_v3_benchmarks.py:364) · [build_v3_stage6_benchmark.py:38](F:/GLM_PROJECT/PROTO_MIND/baby_mind/build_v3_stage6_benchmark.py:38) · [evaluate_v3_stage3.py:44](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage3.py:44)

10. **段階 6 の回答ゲートは、常に「はい」と答えても通ります。**  
    **固定データと採点コードで確認**しました。`ASK_KNOWN` は「はい」が117/156件なので、常に `answer/yes` なら **0.750**。基準0.700を通り、保存結果の **0.744** を上回ります。全体ゲートには別の条件もありますが、この回答ゲート単独では知識の利用を示せません。`ASK_INFER` は留保した回答の極性を採点せず、聞き返しも何を聞き返したかを確認しません。**修正案**は、肯定・否定別の正答率と多数派ベースラインを報告し、実際の返答文の意味と、聞き返した対象も採点することです。 [evaluate_v3_stage6.py:35](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage6.py:35) · [evaluate_v3_stage6.py:103](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage6.py:103) · [段階 6 保存結果:3](F:/GLM_PROJECT/PROTO_MIND/runs/p12v3_stage6_summary.json:3)

11. **段階 7 の比較から、訂正に反応して学ぶ効果は切り出せません。**  
    **コードと保存ログで確認**しました。両条件とも返答を `hear()` に渡すだけで、自分のどの発言が訂正されたか保持しません。比較条件にも子の発言を渡しており、保存例では「1つの事実」の指示に対し複数の事実が入っています。同じターン数でも、教えられた事実や文数が異なります。事後評価は親役に渡した事実を再度問い、実際の返答文ではなく内部の `answer` を採点します。また、保存済みプロトコルは集計と一致しますが、評価コードはそのファイルを読み込まず、無ければ実行開始時に生成するため、実装前の固定をコードでは強制しません。**修正案**は、伝える事実と発話量をそろえ、訂正と元の発話の対応だけを変える比較にし、固定プロトコルを読んで照合した上で、未使用の問い方でも測ることです。 [evaluate_v3_stage7.py:71](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage7.py:71) · [evaluate_v3_stage7.py:89](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage7.py:89) · [evaluate_v3_stage7.py:111](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage7.py:111) · [段階 7 保存結果:108](F:/GLM_PROJECT/PROTO_MIND/runs/p12v3_stage7_summary.json:108)

## その他の実装・検証上の問題

12. **分節器は、学習前に参照しただけで学習結果が変わります。**  
    **実測**では、同じ種・同じ7文で、毎回 `observe_utterance(s)` の直前に `segment(s)` を呼ぶだけで、内部の `acc` の分割が `a|c|c` と `a|cc` に分かれました。`P0` が文字頻度と単語数 `N` に依存するのに、キャッシュは単語文字列だけをキーにし、文字の追加時や一文除外時に一貫して無効化されません。**コード確認**では、文字の文頭頻度の分母に単語数を使うため、文頭の文字遷移確率も正規化されません。段階 1 の12Aは採点対象の末尾100文を学習済みで、安定性単独なら常に1文字ずつ切る方式でも1.000です。**修正案**は、文字モデルの分母を対応する遷移数にそろえ、キャッシュを固定したモデル状態に限定し、既存12Aに加えて未学習文で分割精度を測ることです。 [segmentation_bayes.py:70](F:/GLM_PROJECT/PROTO_MIND/baby_mind/segmentation_bayes.py:70) · [segmentation_bayes.py:204](F:/GLM_PROJECT/PROTO_MIND/baby_mind/segmentation_bayes.py:204) · [segmentation_bayes.py:236](F:/GLM_PROJECT/PROTO_MIND/baby_mind/segmentation_bayes.py:236) · [evaluate_v3_stage1.py:26](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage1.py:26) · [evaluate_v3_stage1.py:44](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage1.py:44)

13. **会話入口は白紙から教えられず、複数文の境界も失います。**  
    **実測**では、空の `DialogueMind` に `learn=True` で普通の説明を3つ渡しても、全部聞き返しになり、学習件数は0でした。また `ぷにょはあかい？ぷにょはまるい？` は文の境界を消してから判定され、結合した文への留保が返りました。質問の識別は末尾の `？` / `?` の分岐に依存しています。**修正案**は、未知の説明を未確定の発話として記録できるようにし、発話の境界と記号を保持したまま入力を扱うことです。 [dialogue_v3.py:76](F:/GLM_PROJECT/PROTO_MIND/baby_mind/dialogue_v3.py:76) · [text_concepts.py:239](F:/GLM_PROJECT/PROTO_MIND/baby_mind/text_concepts.py:239)

14. **段階 3 の速度合格は、実際に重い処理を測っていません。**  
    **コードと実測**では、速度評価の後半は同じコーパスの再投入で、語形側は既出文の索引追加を省きます。計測するのは `hear()` のみで、`consolidate()`、判定、マーカー再計算を含みません。段階 3 の学習だけで約 **43.7万枠、27.1万候補対**を持ちました。マーカー候補列挙はホスト内の候補数に対して二次で、会話では未知部分を探すために全文履歴も走査します。一方、矛盾候補検索は三文字列ごとの直近400件しか見ず、より古い候補が `k=1000` でも外れる例を再現しました。**修正案**は、重複の少ない会話列で学習・問い合わせの時間とピークメモリを測り、検索上限による見逃し率も測ることです。 [evaluate_v3_stage3.py:58](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage3.py:58) · [char_alternation.py:108](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:108) · [char_alternation.py:219](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:219) · [char_alternation.py:365](F:/GLM_PROJECT/PROTO_MIND/baby_mind/char_alternation.py:365) · [dialogue_v3.py:65](F:/GLM_PROJECT/PROTO_MIND/baby_mind/dialogue_v3.py:65)

15. **CHILDES ローダーは、入力の欠落や話者形式の違いを安全に扱えません。**  
    **人工レコードで再現**しました。養育者 `<V0>` の後に第三話者 `<V2>` の子どもが話すと、`<V2>` が読み飛ばされ、子どもの発話も養育者のものとして返ります。実コーパスで第三話者が現れるかは未確認です。**コード確認**では、ファイル欠落を黙って飛ばすため全件欠落なら `ch[0]` で失敗し、保留側が400件未満なら `random.sample()` が失敗します。`limit=0` にも1件返す経路があり、少数だけ使う場合でも全レコードを読み込んでソートします。**修正案**は、話者切り替えを `roles` に従って処理し、欠落ファイル・件数不足・0件指定を入口で扱うことです。 [childes_caregiver.py:26](F:/GLM_PROJECT/PROTO_MIND/baby_mind/childes_caregiver.py:26) · [childes_caregiver.py:49](F:/GLM_PROJECT/PROTO_MIND/baby_mind/childes_caregiver.py:49) · [evaluate_v3_stage5.py:34](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage5.py:34) · [evaluate_v3_stage5.py:52](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage5.py:52)

16. **口の流暢さ評価と再現性には、未管理の条件が残っています。**  
    **実測**では、交互に分けた口用と採点用の学習集合に、正規化すると同じ文が **175種類**ありました。未知文字はすべてPADに変わり、別々の未知文字を含む文が同じスコアになることも確認しました。未学習での `sample_continuations()` は `TypeError`、`train(..., epochs=0)` は `UnboundLocalError` でした。**コード確認**では、時間上限に達するとマシンの速度によって更新回数が変わります。保存されたハッシュ種0・1の成績は、時間関連の項目を除き段階2・3・6で一致しました。**修正案**は、会話単位で重複を排除して分割し、未知文字を独立に扱い、学習ステップ数・実行環境を固定して比較することです。 [lm_mouth.py:46](F:/GLM_PROJECT/PROTO_MIND/baby_mind/lm_mouth.py:46) · [lm_mouth.py:73](F:/GLM_PROJECT/PROTO_MIND/baby_mind/lm_mouth.py:73) · [lm_mouth.py:81](F:/GLM_PROJECT/PROTO_MIND/baby_mind/lm_mouth.py:81) · [evaluate_v3_stage6.py:70](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage6.py:70)

17. **記録の主要値は一致していますが、測った指標の説明にずれがあります。**  
    点検中の再読時には §21 と実装計画が更新されており、現行JSONと主要値が一致しました。段階 2 の自然発話 **81/393** は独立に再計算して一致しました。ただし、段階 2・5 の「誤検出率」は、人が矛盾の有無を判定した割合ではなく、保留発話のうちモデルが矛盾とした割合です。正規化すると、段階 2 の保留393件中 **36件**は学習文と完全一致します。また、段階 5 の表記ペアは「互いが最近傍」と記録されていますが、コードはカタカナからひらがなへの片方向だけを測ります。**修正案**は、判定率と注釈付き誤検出率を区別し、表記ペアは両方向を測ることです。 [project.md:2091](F:/GLM_PROJECT/PROTO_MIND/project.md:2091) · [project.md:2106](F:/GLM_PROJECT/PROTO_MIND/project.md:2106) · [evaluate_v3_stage2.py:75](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage2.py:75) · [evaluate_v3_stage5.py:59](F:/GLM_PROJECT/PROTO_MIND/evaluate_v3_stage5.py:59)

18. **既存テストは今回の重大な不具合を検出できません。**  
    **コード確認とテスト実行**では、分節のテストは文字をつなぎ直せることと同じ実行順での一致を確認します。否定のテストは調整に使った語形データで `な` が出ることを固定しており、その印が自然発話でも否定を表すかは測りません。会話の `assert dm.own` は返答が1件以上記録されたことだけを確かめ、学習用記憶への混入までは検査しません。**修正案**は、共起の手計算例、発話順・参照順の入れ替え、追加学習後の再判定、二重の極性差、別対象の根拠の拒否を小さな回帰テストにすることです。 [tests/test_phase12_v3.py:16](F:/GLM_PROJECT/PROTO_MIND/tests/test_phase12_v3.py:16) · [tests/test_phase12_v3.py:28](F:/GLM_PROJECT/PROTO_MIND/tests/test_phase12_v3.py:28) · [tests/test_phase12_v3.py:41](F:/GLM_PROJECT/PROTO_MIND/tests/test_phase12_v3.py:41)

本体が否定・正誤ラベルを直接受け取る経路や、外部の学習済み重みをロードする経路は、点検した範囲では見つかりませんでした。段階 1 の全学習、段階 5 の実コーパス、段階 6b のGPU学習、段階 7 の外部対話は再実行していません。

## 全体として最終目標に届くか

**共起の数え上げだけでは届かない**と見ます。共起は、語形の候補や似た文脈を持つ語を見つける手がかりになります。しかし、「同じ対象に二つの性質が当てはまる」と「二つの言い方が同じ意味を持つ」は、共起だけでは区別できません。上の計算ミスを直した新しい評価で、どこまで改善するかはまだ測れます。会話で矛盾に気づき、知らないことを留保するには、その上で**何について、どの性質を、どの時点・条件で述べたか**を表し、支持・反証・証拠不足を別々に保持する仕組みが必要です。