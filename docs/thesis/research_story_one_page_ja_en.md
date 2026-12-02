# 修士論文 研究ストーリー主線（1ページ論理チェーン）／ Master's Thesis Research Story Mainline (One-Page Logic Chain)

> **Status**: v2 (Acceleration-first progressive storyline; aligned with frozen confirmation data in `docs/formal_v1/FINAL_RESEARCH_REPORT.md`, `docs/formal_v1/CLAIM_EVIDENCE_MAP_2026-11-17.md`, and prototype history in `docs/formal_v1/RESEARCH_STORY_2026-11-06.md`)
> **Parallel Chinese Reference**: [`research_story_one_page_zh.md`](research_story_one_page_zh.md)
> **Scope Guardrail**: Strictly excludes retracted legacy lines (sampling cost predictor, CBP/FFD scheduler, and non-authoritative `paper/draft/method.md`). Early C1 tail-only prototype findings are retained strictly as Gen-1 iterative design motivation and are never merged into the 12-seed confirmation statistics.

---

## Part 1: 日本語版（修士論文・執筆基準）

### 仮題（Working Title）
**知識グラフ埋め込み学習の高速化に向けた GPU 負サンプリングの方向組織化と品質・効率トレードオフの実証研究**
*— muKG における TransE 学習を対象とした段階的設計と統制実験 —*

### 一文要約（Core Thesis Statement）
本研究は、知識グラフ埋め込み（KGE）フレームワーク `muKG` の TransE 学習における負サンプリングボトルネックを GPU テンソル実行により解消することを目的とし、単純な GPU 化が招く予測品質劣化（初期の尾置換のみ試作における頭予測低下、および頭尾 75＋75 混合構成におけるテスト MRR 約 **7.74%** 低下）の根本要因が**正サンプル 1 件あたりの頭・尾方向組織化**にあることを統制実験で解明した。その知見に基づき設計した単方向 GPU 負サンプリング（**M10**）により、既存 CPU ベースライン **A** に対する品質劣化をほぼ完全に解消しつつ（テスト MRR 比 **0.9987**）、完全学習エポック全体で **8.44 倍**、同一サンプリング規則下の GPU 実行経路で **3.55 倍**の高速化を達成し、さらに重複排除（**M11**）との精度・コストのトレードオフを階層的に定量化した。

### 研究ストーリーの循序漸進（3段階 RQ × 8ステップ論理チェーン）

- **全体目標**：リンク予測精度の劣化を抑え既存 CPU ベースラインと同等の品質を維持しながら、GPU 負サンプリングによって `muKG` の KGE 学習を大幅に高速化する。

1. **出発点：KGE 学習における CPU 負サンプリングのボトルネック（第1章・第2章）**
   - 自己敵対的負サンプリング（正トリプル 1 件あたり負サンプル $k=150$）を用いた TransE 学習では、候補生成・真トリプル除外フィルタ・再試行ループ・テンソル構築が大きな負荷となる。
   - 従来の `muKG` CPU 実装（経路 **A**）では負サンプル生成が 1 ステップの大半を占め（フルバッチ 5,000 件あたりサンプリング **414.730 ms** / ステップ **465.882 ms**、1 エポック平均 **25.242 秒**）、学習全体の支配的ボトルネックとなっている。

2. **研究課題（研究の進行に沿った段階的 RQ1–RQ3：第1章）**
   - **RQ1（高速化の実現と品質劣化の発見）**：`muKG` の負サンプリングを GPU テンソル実行へ移行することで KGE 学習をどの程度高速化できるか。また、速度優先の単純な GPU 化は予測品質にどのような劣化をもたらすか。
   - **RQ2（品質劣化の原因特定と品質維持のための再設計）**：高速化構成で生じた大幅な品質低下を引き起こす主要サンプリング規則要因は何か。品質劣化を抑え既存 CPU ベースラインと同等の精度を回復するには、負サンプリングをどのように再構成すべきか。
   - **RQ3（品質回復後の階層的速度帰属と設計トレードオフ）**：品質劣化を解消した設計は、完全学習エポック全体・同一規則下の GPU/CPU 実行経路・検証込み学習タスク全体でそれぞれどの程度の高速化を達成するか。また、行内重複排除（M11）と重複許容（M10）の精度・時間トレードオフはどうか。

3. **第1〜第2世代の試作と反直感的な壁（RQ1 に対応：第2章末尾・第3章 3.1）**
   - **第1世代 GPU 試作（C1：尾置換のみ＋バッチ内尾集合フィルタ）**：初期試作（別プロトコルの C1-R1 にて約 6.01 倍のエポック高速化を観測）により GPU テンソル化の高速化可能性を確認したが、初期品質診断（C1-Q1 および 100 エポック診断）で**尾置換のみでは頭エンティティ予測精度が大きく低下する**こと、およびバッチ内尾集合フィルタの不厳密性が露呈した。
   - **第2世代 GPU 設計（旧 A/B/C：行内 75頭＋75尾混合＋厳格な学習真トリプル除外）**：頭尾不均衡とフィルタ不備を直すため、各正サンプルに頭 75 件・尾 75 件を均等配置して厳格フィルタを導入。完全エポックは約 **8.45 倍**高速化されたものの、テスト MRR は従来法 **A** 比 **0.9226**（95% CI `[0.9097, 0.9358]`、約 **7.74% 低下**）と依然大きく劣化した。
   - **決定的な切り分け**：同じ 75＋75 規則の CPU 経路 **B** でも同等の品質劣化が発生しており、**劣化の原因は GPU 計算自体ではなくサンプリング規則にある**ことが判明した。

4. **要因分解と単方向 GPU 負サンプリング設計（RQ2 に対応：第3章 3.2–3.4）**
   - **2×2 機構要因実験**（3 ペアシード・12 検証学習）により、「方向組織化（行内 75＋75 混合 vs 正サンプル毎ランダム単方向 150）」と「行内重複排除（許容 vs 一意）」を直交分離。結果、方向組織化の主効果は検証 MRR 比 **1.0917** `[1.0847, 1.0987]` と明確であった一方、重複排除の主効果は **1.0011** `[0.9969, 1.0054]` で不明確であった。
   - **最終設計と6経路統制マトリクス**：
     - **M10-GPU（主力設計：品質回復＋最高効率）**：正サンプルの提示ごとに確率 1/2 で頭または尾を 1 端選択し、同方向の負サンプル 150 件を重複許容で一括テンソル生成。元正サンプルと学習真トリプルを厳格除外（最大 64 ラウンド再試行、枯渇時は明示失敗）。
     - **M11-GPU（重複排除対照・原確認プロトコル主判定対象）**：M10 に行内候補容量チェックと一意性制約を追加。
     - **比較経路**：従来 CPU 実装 **A**、混合方向 GPU 対照 **M00**（75＋75）、および同一テンソル規則の CPU 経路 **M10-CPU / M11-CPU**（全 6 経路ともモデル学習は GPU 上で実行）。

5. **統制確認プロトコル（第4章 4.1）**
   - **固定条件**：FB15k-237 公式分割、TransE 250 次元 L1、自己敵対的損失（`logistic_adv`, margin 7, $\alpha=2$）、Adam (`lr=0.0005`)、負サンプル 150、バッチサイズ 5,000、CPU 10 スレッド、単一 RTX 3070。
   - **4 段階独立プロセス評価（全 204/204 有効タスク、欠損ペアなし）**：
     - **S（完全エポック速度）**：12 ペアシード × 6 経路 ＝ 72 タスク（ウォームアップ 1 輪＋計測 5 輪）。
     - **T（段階別同期計測）**：6 ペアシード × 6 経路 ＝ 36 タスク（フルバッチ 54 個と端数バッチ 2,115 件を分離集計）。
     - **Q（品質学習）**：12 ペアシード × 4 品質経路（A, M00, M10-GPU, M11-GPU）＝ 48 タスク（固定 1,000 輪、10 輪毎に全件検証、双方向総合検証 MRR 最大チェックポイントを選択）。
     - **E（公式テストゲート）**：全 48 件の Q 検証と選模リスト・テストハッシュ確認完了後に各 1 回評価（48 タスク）。
   - **統計手法**：独立単位をシードに限定し、シード内比の対数平均からペア幾何平均と両側 95% $t$ 信頼区間を算出。

6. **主要な定量結果（RQ2・RQ3 への回答：第4章 4.2–4.5）**
   - **品質劣化の解消（E、12 シード）**：
     - **M10-GPU / A** ＝ **0.9987** `[0.9958, 1.0017]`（平均テスト MRR：0.319066 vs 0.319469；第2世代で見られた約 7.74% の劣化をほぼ完全に解消し、従来 CPU ベースラインと同等の精度を回復）。
     - **M10-GPU / M00** ＝ **1.0886** `[1.0853, 1.0918]`（同一 GPU 経路での方向組織化介入により約 **+8.86%** 改善）。
     - **M11-GPU / A** ＝ **1.0003** `[0.9980, 1.0027]`（原凍結プロトコル主判定；品質維持を支持）。
     - **M11-GPU / M10-GPU** ＝ **1.0016** `[0.9987, 1.0045]`（区間が 1 を跨ぎ、重複排除の追加品質利得は不明確）。
   - **階層的な高速化とコスト分析（S・T・Q）**：
     - **全体エポック高速化（A / M10-GPU）**：**8.4368 倍** `[8.3489, 8.5255]`（25.242 s → 2.992 s；事後補足比較。原主判定 **A / M11-GPU** は **6.9167 倍** `[6.8513, 6.9827]`）。
     - **同一規則 GPU 実行経路の寄与（M10-CPU / M10-GPU）**：**3.5532 倍** `[3.5312, 3.5753]`（10.630 s → 2.992 s；CPU 経路は負サンプル H2D 転送を含む）。
     - **重複排除の追加コスト（M11-GPU / M10-GPU）**：**1.2198 倍** `[1.2179, 1.2216]`（1 エポックあたり約 **+21.98%** の時間増）→ 品質利得が不確定なまま速度を約 22% 犠牲にするため、**M10 が実用的トレードオフとして優位**。
     - **段階別内訳（T、フルバッチ）**：負サンプル生成が **414.730 ms → 7.074 ms**（ステップ全体 465.882 ms → 54.470 ms）へ短縮され、主たる高速化源がサンプリングであることを裏付け。
     - **検証込み学習タスク全体（Q、記述平均比）**：8.070 時間 → 1.659 時間（約 **4.8644 倍**）。負サンプリング高速化後、固定頻度の全件検証（0.767 時間）が M10 全体壁時計時間の約 **46.2%** を占める新たな支配コストとなることが判明。

7. **機構解釈の手掛かりと学術的位置づけ（第5章）**
   - **自己敵対的重み競合の局所手掛かり**：学習済み固定パラメータの 2 アンカー観測では、M00 において頭・尾の負サンプル数が 50/50 でも、自己敵対的 softmax 重みの約 **60%–61%** が頭置換側に偏り、方向別正規化で即時勾配が変化することを確認。重み競合仮説と整合するが、方向介入は候補構成や勾配相関も同時に変えるため**完全な因果証明とは主張しない**。
   - **関連研究との誠実な境界**：単方向行構成と自己敵対的重みは RotatE 公式コードに先例があり（バッチ交互 vs 正サンプル毎ランダム選択の差はある）、バッチ共有・テンソル化や品質・効率同時評価も DGL-KE / PyTorch-BigGraph / Marius 等に先例がある。したがって本研究の貢献は「新規サンプリングアルゴリズムの発明」ではなく、**段階的試作から導かれた統制介入証拠・精度を維持する GPU テンソル実装・階層的な効率要因分解**と位置づける。

8. **透明な開示・適用範囲・今後の課題（第5章・第6章）**
   - **統計的役割の透明開示**：原確認プロトコルは M11 を主判定（品質・速度とも区間支持）、M10 を事前宣言の省時間代替として凍結。本論文で M10 を中心に据えるのは結果確認後の記述選択であり、M11・M00・A の全結果および未補正の副次信頼区間を併記する。
   - **妥当性の脅威と境界**：FB15k-237 テストセットは過去段階での歴史的可視性を有し、今回のテストゲートは本段階の選択自由度を制約する。結論は単一データセット・TransE 250 次元 L1・固定 1,000 輪・RTX 3070 に限定され、CPU 経路は S/T のみ計測、`Q-A-504` の外部 GPU 干渉（2 回失敗）と承認済み再実行も完全開示する。
   - **今後の課題**：①独立損失正規化制御による完全因果検証、②他モデル（RotatE, DistMult 等）や大規模グラフへの拡張、③高速化後に 46.2% を占める検証工程の高速化。

---

## Part 2: English Version (Abstract / English Thesis / Paper Alignment)

### Working Title
**Accelerating Knowledge Graph Embedding Training via Direction-Organized GPU Negative Sampling: A Controlled Study on Quality–Efficiency Trade-offs in muKG**

### Core Thesis Statement
Aiming to eliminate the negative sampling bottleneck in TransE training within the `muKG` knowledge graph embedding (KGE) framework through tensorized GPU execution, this thesis investigates why speed-first GPU sampling designs suffer severe prediction quality degradation—from head-prediction loss in an initial tail-only prototype (**C1**) to an unexpected **~7.74% test MRR drop** even under balanced 75-head/75-tail mixed rows. Through controlled factorial intervention and 12-seed paired confirmation experiments, we identify **per-positive head/tail direction organization** as the primary quality factor and establish a single-direction GPU design (**M10**) that eliminates the accuracy degradation relative to historical CPU baseline **A** (paired test MRR ratio **0.9987**), while delivering **8.44×** full-epoch speedup over **A** and **3.55×** matched-rule GPU-over-CPU execution speedup, alongside a quantitative trade-off against within-row deduplication (**M11**).

### Progressive Research Storyline (3 Stage-Aligned RQs × 8-Step Logic Chain)

- **Overarching Goal**: Substantially accelerate `muKG` KGE training via GPU negative sampling while minimizing accuracy degradation and preserving link prediction quality comparable to the CPU baseline.

1. **Starting Point: The CPU Negative Sampling Bottleneck (Ch. 1 & Ch. 2)**
   - Training TransE with self-adversarial negative sampling ($k=150$ negatives per positive triple) requires heavy candidate generation, true-triple filtering, retry loops, and tensor construction.
   - In historical `muKG` CPU sampling (**path A**), negative sample generation dominates training steps (**414.730 ms** sampling out of **465.882 ms** per 5,000-triple full batch; **25.242 s/epoch**), forming the primary runtime bottleneck.

2. **Progressive Research Questions Following the Research Journey (RQ1–RQ3, Ch. 1)**
   - **RQ1 (Acceleration & Emerging Quality Crisis)**: To what extent can migrating `muKG` negative sampling to tensorized GPU execution accelerate KGE training, and what prediction quality degradation arises under naive speed-first GPU designs?
   - **RQ2 (Root-Cause Localization & Quality-Preserving Redesign)**: Which sampling-rule factor drives the sharp accuracy drop in the accelerated design, and how should negative sampling be reorganized to suppress quality degradation and recover baseline-comparable accuracy?
   - **RQ3 (Post-Recovery Efficiency Attribution & Design Trade-offs)**: Once prediction quality is recovered, how much speedup is achieved across full epochs, matched-rule GPU vs. CPU execution paths, and end-to-end training jobs, and what is the accuracy–runtime trade-off between within-row deduplication (**M11**) and allowing duplicates (**M10**)?

3. **Gen-1 & Gen-2 Iterations and the Counter-Intuitive Wall (Addresses RQ1: Ch. 2 & Ch. 3.1)**
   - **Gen-1 GPU Prototype (`C1`: tail-only corruption + batch tail-set filtering)**: Demonstrated strong GPU acceleration feasibility (recording ~6.01× epoch speedup under an earlier separate C1-R1 protocol), yet preliminary quality diagnostics (`C1-Q1` and 100-epoch seed-7 checks) exposed **pronounced head-prediction degradation under tail-only corruption** and imprecise batch-level filtering.
   - **Gen-2 GPU Design (Legacy `A/B/C`: fixed 75 head + 75 tail per row + strict training true-triple filtering)**: Designed directly to fix head/tail imbalance and filtering rigor. Full epochs sped up by **~8.45×**, yet official test MRR still fell to **0.9226** of baseline **A** (95% CI `[0.9097, 0.9358]`, ~**7.74%** relative drop).
   - **Crucial Diagnostic Split**: The matching CPU path **B** exhibited the same accuracy drop, proving that **quality loss stemmed from the sampling rule rather than GPU execution itself**.

4. **Factor Decomposition & Single-Direction GPU Design (Addresses RQ2: Ch. 3.2–3.4)**
   - **2×2 Mechanism Study** (3 paired seeds, 12 validation runs) decouples *direction organization* (fixed 75+75 mixed vs. per-positive single-direction 150) from *within-row uniqueness* (duplicates allowed vs. unique). Direction exhibits a clear main effect on validation MRR (**1.0917**, `[1.0847, 1.0987]`), whereas uniqueness is inconclusive (**1.0011**, `[0.9969, 1.0054]`).
   - **Final Design & 6-Path Controlled Matrix**:
     - **M10-GPU (Primary Efficiency Focus)**: For each positive presentation, select head or tail with probability 1/2, generate 150 same-direction negatives in GPU tensors (duplicates allowed), and strictly reject the original positive and training true triples (up to 64 retries; explicit failure if exhausted).
     - **M11-GPU (Deduplicated Counterpart / Original Pre-Registered Primary)**: Adds candidate capacity checking and within-row uniqueness enforcement to M10.
     - **Controls**: Historical CPU **A**, mixed-direction GPU **M00** (75+75), and rule-matched CPU paths **M10-CPU / M11-CPU** (all 6 paths train the model on GPU).

5. **Controlled Confirmation Protocol (Ch. 4.1)**
   - **Fixed Setup**: Official FB15k-237 split, TransE 250d L1, self-adversarial logistic loss (`margin=7`, $\alpha=2$), Adam (`lr=0.0005`), 150 negatives, batch size 5,000, 10 CPU threads, single RTX 3070.
   - **Four Independent-Process Stages (204/204 valid jobs, zero missing pairs)**:
     - **S (Full-Epoch Speed)**: 12 paired seeds × 6 paths = 72 jobs (1 warmup + 5 measured epochs).
     - **T (Stage-Synchronized Breakdown)**: 6 paired seeds × 6 paths = 36 jobs (54 full batches and 1 short tail batch reported separately).
     - **Q (Quality Training)**: 12 paired seeds × 4 quality paths (A, M00, M10-GPU, M11-GPU) = 48 jobs (fixed 1,000 epochs, full validation every 10 epochs, checkpoint selected by highest overall bidirectional validation MRR).
     - **E (Gated Official Test)**: 48 jobs unlocked only after all Q rankings, selection manifests, and test checksums passed verification.
   - **Statistical Method**: Seed is the sole independent unit; report paired geometric mean ratios and two-sided 95% $t$-intervals on log-ratios.

6. **Key Quantitative Findings (Answers RQ2 & RQ3: Ch. 4.2–4.5)**
   - **Quality Recovery (E, 12 paired seeds)**:
     - **M10-GPU / A** = **0.9987** `[0.9958, 1.0017]` (mean test MRR 0.319066 vs. 0.319469; effectively eliminates the ~7.74% degradation and recovers baseline-comparable accuracy).
     - **M10-GPU / M00** = **1.0886** `[1.0853, 1.0918]` (+8.86% concurrent direction-organization gain on the identical GPU path).
     - **M11-GPU / A** = **1.0003** `[0.9980, 1.0027]` (original pre-registered primary; preserves baseline accuracy).
     - **M11-GPU / M10-GPU** = **1.0016** `[0.9987, 1.0045]` (CI spans 1; extra quality benefit of deduplication remains unclear).
   - **Layered Efficiency Attribution & Cost Analysis (S, T, Q)**:
     - **Overall Epoch Speedup (`A / M10-GPU`)**: **8.4368×** `[8.3489, 8.5255]` (25.242 s → 2.992 s; post-hoc supplementary comparison; original primary `A / M11-GPU` = **6.9167×** `[6.8513, 6.9827]`).
     - **Matched-Rule GPU Contribution (`M10-CPU / M10-GPU`)**: **3.5532×** `[3.5312, 3.5753]` (10.630 s → 2.992 s; CPU path includes H2D negative transfer).
     - **Deduplication Overhead (`M11-GPU / M10-GPU`)**: **1.2198×** `[1.2179, 1.2216]` (+21.98% epoch time), favoring **M10** as the stronger practical accuracy–speed trade-off.
     - **Stage Breakdown (T, full batch)**: Sampling drops **414.730 ms → 7.074 ms** (step: 465.882 ms → 54.470 ms), verifying sampling as the primary saving source.
     - **End-to-End Job Wall-Clock (Q, descriptive mean ratio)**: 8.070 h → 1.659 h (**4.8644×**), revealing that fixed-frequency validation (0.767 h) now consumes **~46.2%** of M10's total wall-clock time.

7. **Mechanism Clue & Honest Academic Positioning (Ch. 5)**
   - **Self-Adversarial Weight-Competition Clue**: Equal negative counts (75+75) do not yield equal softmax weights. On two trained fixed-parameter anchors, M00 head negatives capture **~60%–61%** of total weight, and per-direction normalization alters immediate gradients. Consistent with weight competition, **without claiming complete causal proof**.
   - **Boundary vs. Related Work**: Single-direction rows and self-adversarial weighting exist in RotatE's official code (batch-alternating vs. per-positive random choice); batch sharing, tensorization, and joint quality–efficiency evaluation exist in DGL-KE, PyTorch-BigGraph, and Marius/MariusGNN. Thus, this work claims **controlled iterative intervention evidence, a quality-preserving GPU tensor design, and layered efficiency attribution**, rather than a novel sampling algorithm.

8. **Transparency, Scope Boundaries & Future Work (Ch. 5 & Ch. 6)**
   - **Statistical Role Transparency**: The original frozen protocol designated M11 as primary and M10 as a pre-declared faster alternative; foregrounding M10 is a post-result narrative decision, with all groups and unadjusted secondary intervals fully retained.
   - **Threats to Validity**: Historical test exposure on FB15k-237 across earlier phases; conclusions bounded to TransE 250d L1, FB15k-237, fixed 1,000-epoch budget, and RTX 3070; CPU paths measured in S/T only; two external GPU interference failures and one authorized recovery on `Q-A-504` disclosed.
   - **Future Work**: (1) Controlled loss-normalization training to close the causal loop, (2) cross-model (RotatE, DistMult) and large-graph generalization, and (3) accelerating validation (46.2% post-speedup bottleneck).
