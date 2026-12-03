# Phase #1: Minimal-Substitution Dynamic Unit Tokenizer (`MinimalSubstitutionTokenizer`) + Compositional Growable `ProtoMindLM`

Status: Design & Implementation Plan (User-Approved A1+A2+A3, 2026-11-29)

## 1. Motivation & Empirical Causal Proof from Stage 4 v3.7

In Stage 4 v3.7 (`runs/stage4_pm_v3_7_l4`), isolating per-speaker `ProtoMindCore`s and preserving full-surface predicate slots pushed epistemic KL from `0.948` to `5.673` and eliminated all `ノア / ピリカ` leakage. Yet inspecting exact tokenizations from `runs/stage2_pm_v3_l4/unit_tokenizer.json` (32k fixed byte-level BPE) proved why the last factual errors happened:

- `メロンはあまい？` -> `['メロンは', 'あまい', '？']` (standalone `'あまい'`) -> **100% faithful reply**
- `クジラはさかな？` -> `['クジラは', 'さかな', '？']` (standalone `'さかな'`) -> **100% faithful reply**
- `コアラはあまい？` -> `['コアラ', 'はあまい', '？']` (glued `'はあまい'` hid `'あまい'`) -> **predicate drifted to `しろい`**
- `イルカはあたたかい？` -> `['イルカ', 'はあたたかい', '？']` -> **`魚もはあたたかいよ`**
- `りんごとりんごは` -> `['りん', 'ごと', 'りんごは']` -> **mis-split inside `りんご` because high-frequency BPE merged `ごと`**

Fixed greedy BPE merges arbitrary frequent substrings regardless of paradigmatic substitutability. It glues function particles (`は`, `が`, `を`, `と`) onto content stems and breaks indivisible roots (`りんご`).

## 2. User-Approved Design Choices (A1 + A2 + A3)

1. **Minimal-Substitution Principle**: A linguistic unit is the minimal span that can be substituted by another unit inside the same surrounding context while preserving validity — directly bridging tokenization slots and `ProtoMindCore` concept comparison.
2. **A1 (Granularity)**: Cut down to **stem + inflectional ending** (`あま | い`, `あま | くない`, `あたたか | い`, `walk | ed`, `walk | ing`), while keeping indivisible roots (`りんご`, `コアラ`, `イルカ`, `にわとり`, `とまと`, `さかな`, `apple`, `koala`, `red`, `sweet`) whole.
3. **A2 (Online OOV & Compositional Embeddings)**: Dynamically sprout unseen spans (`ザクロ`, `kumquat`) as new immutable tail IDs initialized compositionally from constituent subword/char/byte embeddings plus frame-substitute neighbor embeddings, backed by a lossless UTF-8 raw byte layer (`0..259`) so `decode(encode(s)) == s` always holds.
4. **A3 (Roadmap)**: Finish v3.7 verification first (complete), then implement, unit-test, and retrain Stage 2 + Stage 4 on the new tokenizer.

## 3. Mathematical Specification

### 3.1 Unicode-Only Pre-Chunking
Reuse `_iter_chunks(text)` from `models/unit_tokenizer.py`, grouping characters purely by Unicode whitespace (`ch.isspace()`), Unicode punctuation (`unicodedata.category(ch).startswith("P")`), or content — zero hardcoded scripts or symbols.

### 3.2 Bilateral Substitution & Boundary Discovery (`B_conn`)
From weighted content chunks (`max_entropy_chunks = 60,000`), collect apriori-pruned substrings up to `max_sub_len = 6` along with left/right 1-char neighbor distributions (including `<BOC>`/`<EOC>` chunk boundary sentinels), yielding left branching entropy $H_L(s)$ and right branching entropy $H_R(s)$.

For candidate boundary unit $u$ with $H_L(u) \ge h_{\text{conn}}$, $H_R(u) \ge h_{\text{conn}}$, and medial ratio $\ge 0.45$, compute the **independent-side split rate**: the frequency-weighted fraction of internal occurrences $L \cdot u \cdot R$ where $|L| \ge 2$ with free right continuation ($H_R(L) \ge 0.85$ or $L$ appears standalone) AND $|R| \ge 2$ with free left continuation ($H_L(R) \ge 0.85$ or $R$ appears standalone).
- Unspaced Japanese clause connectors (`は, が, を, に, で, と, も, の`) achieve high independent-side split rates (`> 0.40`).
- Spaced English word-internal letters (`e, a, t`) almost never join two independent content chunks and score `< 0.05`.
- Optional `GrowingUnitTree` (`phi_right`) pure-content 1-char branches passing the same independent-side guard reinforce `B_conn`.

Internal splits around $u \in B_{\text{conn}}$ inside a chunk trigger only when both left and right sides behave as free constituents (or $u$ is chunk-final after $|L| \ge 2$), keeping indivisible nouns (`にわとり`, `とまと`, `はな`) unsplit.

### 3.3 Shared-Stem Mutual-Substitution Paradigms (`S_inf`)
Over the `B_conn`-split spans (whole words in spaced languages, particle-free words in unspaced languages), collect `(stem L, ending R)` pairs for $|L| \ge 2$, $0 \le |R| \le 4$ (including the bare stem anchor $R = \varepsilon$).

An ending $R$ ($1 \le |R| \le 4$) enters `paradigm_suffixes` ($S_{\text{inf}}$) when:
1. It attaches to $\ge \text{min\_stems}$ stems $L$ that also appear with at least one other ending $R' \neq R$ (with secondary support $\ge 3\%$ of $f(L)$).
2. It shares $\ge \text{min\_shared}$ stems mutually with a partner ending $R' \in S \cup \{\varepsilon\}$.
3. Its alternating-stem coherence satisfies $|\text{AltStems}(R)| / |\text{AllStems}(R)| \ge 0.22$ (or `GrowingUnitTree` `phi_right` confirmation + $|\text{AltStems}(R)| \ge \text{min\_stems}$).

Stems in `alternating_stems` are sub-split cleanly at `stem | ending` (`あま | い`, `あま | くない`, `walk | ed`, `walk | ing`), while non-alternating stems (`red`, `bed`, `sweet`, `りんご`, `コアラ`) stay intact. Long unspaced compounds ($\ge 5$ chars) only split at points where both halves occur independently with strong bilateral branching entropy ($H_R(L) \ge 1.5, H_L(R) \ge 1.5$).

### 3.4 Boundary-Protected Viterbi Unigram EM & Exact Viterbi DP
- Base vocabulary IDs `0..n_special-1` (`<pad>`, `TURN_A`, `TURN_B`, `DOC_SEP`) and `n_special..n_special+255` (all 256 raw UTF-8 bytes) are immutable.
- Multi-char candidate pieces are forbidden from crossing `alternating_stem + S_inf`, `L + c` ($c \in B_{\text{conn}}, H_R(L) \ge h_{\text{split}}$), or `c + R` ($c \in B_{\text{conn}}, H_L(R) \ge h_{\text{split}}$), making tokens like `はあまい`, `コアラは`, `はあたたかい`, and `ごと` impossible.
- EM pruning retains `vocab_size` pieces optimizing unigram corpus likelihood while protecting `B_conn`, `S_inf`, frequent characters, and alternating stems.
- Inference `encode()` uses exact Viterbi DP (longest/lowest-cost segmentation, never greedy BPE merge rank).

### 3.5 Online Dynamic Sprouting & Compositional `ProtoMindLM` Growth (A2)
- `sprout_unit(unit, left_ctx, right_ctx)` assigns an immutable monotonic ID at the tail of the vocabulary, records `constituent_ids` (pre-sprout Viterbi encoding) and `neighbor_ids` (top co-occurring fillers sharing the `(left_ctx, right_ctx)` frame), and sets a competitive unigram log-prob so subsequent `encode()` emits the new ID immediately.
- `observe_and_sprout(text, min_count=1)` detects contiguous novel short-unit runs inside productive `(left_ctx, ___, right_ctx)` frames, sprouts them, and returns neighbor substitutes usable for `ProtoMindCore` concept comparison.
- `ProtoMindLM.grow_vocab_compositional(new_unit_specs, context_weight=0.25)` expands `emb` and tied `head` in-place while keeping `0..old_V-1` rows bit-for-bit identical, initializing each new token row as $(1 - w_{\text{ctx}}) \bar{e}_{\text{constituents}} + w_{\text{ctx}} \bar{e}_{\text{neighbors}}$ matched in L2 norm to existing embeddings.

### 3.6 `UnsupervisedLanguageStats` Fixes (Language-Agnostic)
1. **Question-ending posterior guard**: require both enrichment ratio $\ge 2.5$ AND posterior question probability $c_Q / (c_Q + c_{\neg Q}) \ge 0.55$, eliminating false `ACT_ASK_YN` triggers from common declarative endings (e.g. `る` in `"また連絡する〜"`).
2. **Clean Wh-unit extraction**: when `tokenizer` is `MinimalSubstitutionTokenizer`, extract `wh_units` from clean minimal units without cross-word fixed 2-3 char substring slicing.
