# 修士論文 研究ストーリー主線（1ページ論理チェーン）／ Master's Thesis Research Story Mainline (One-Page Logic Chain)

> **Status**: Draft v1 (Aligned with frozen confirmation results in `docs/formal_v1/FINAL_RESEARCH_REPORT.md` and `docs/formal_v1/CLAIM_EVIDENCE_MAP_2026-11-17.md`)
> **Parallel Chinese Reference**: [`research_story_one_page_zh.md`](research_story_one_page_zh.md)
> **Scope Guardrail**: Strictly excludes retracted legacy lines (sampling cost predictor, CBP/FFD scheduler, and non-authoritative `paper/draft/method.md`).

---

## Part 1: 日本語版（修士論文・執筆基準）

### 仮題（Working Title）
**知識グラフ埋め込み学習における負サンプリングの方向組織化とGPU実行に関する品質・効率トレードオフの実証研究**
*— muKG における TransE 学習を対象とした統制実験 —*

### 一文要約（Core Thesis Statement）
本研究は、知識グラフ埋め込み（KGE）フレームワーク muKG の TransE 学習において、負サンプリングの単純な GPU 化が引き起こす予測品質低下（テスト MRR 約 7.74% 低下）の要因が GPU 実行自体ではなく**正サンプル1件あたりの頭・尾方向組織化**にあることを統制実験により明らかにし、品質閾値（従来法 A の 95%）を満たしつつ学習エポック全体で **8.44 倍**、同一ルール下の GPU 実行経路で **3.55 倍**の高速化を達成する設計（M10）および重複排除（M11）とのトレードオフを階層的に定量化した。

### 8段階 論理チェーン（1ページ全体設計図）

1. **背景とシステムボトルネック（第1章・第2章）**
   - 知識グラフ埋め込み（KGE）学習では、正トリプル 1 件あたり多数の負サンプル（本設定では 150 件）を生成・フィルタリング（真トリプル除外）・再試行する必要がある。
   - 従来の muKG CPU 実装（経路 **A**）では、負サンプル生成が学習エポックの大半を占め（フルバッチ 5,000 件あたりサンプリング約 **414.730 ms** / ステップ約 **465.882 ms**、1 エポック平均 **25.242 秒**）、深刻な実行ボトルネックとなっていた。
2. **反直感的な問題発見（動機：第1章・第2章）**
   - 予備の統一 A/B/C 実験において、各正サンプルに「頭 75 件＋尾 75 件」を固定混合するテンソル化 GPU サンプリング（経路 C）を導入したところ、1 エポックあたり約 **8.45 倍**高速化された一方で、テスト MRR が従来法 A 比 **0.9226**（95% CI `[0.9097, 0.9358]`、約 **7.74% 低下**）となり、許容閾値 0.95 を下回った。
   - 同様の品質低下は同一新ルールの CPU 経路 B でも生じており、**品質劣化の主因は GPU 計算ではなくサンプリング規則の変更にある**ことが示唆された。
3. **研究課題（RQ1–RQ3：第1章）**
   - **RQ1（予測品質）**：GPU テンソル化負サンプリングにおいて、どのように方向組織化を行えば従来法 A のテスト MRR 95% 閾値を満たせるか。
   - **RQ2（全体効率）**：品質閾値を満たす構成は、従来法 A に対して完全学習エポックをどれだけ短縮できるか。
   - **RQ3（要因分離と設計トレードオフ）**：同一の新サンプリング規則下で GPU 実行経路は CPU 経路よりどれだけ高速か。また、同一行内の重複排除（M11）は追加コストに見合う品質利得をもたらすか。
4. **要因分解と提案設計（第3章）**
   - **2×2 機構要因実験**（3 ペアシード・12 検証学習）により、「方向組織化（行内 75＋75 混合 vs 正サンプル毎ランダム単方向 150）」と「行内重複排除（許容 vs 一意）」を分離検証。方向主効果は検証 MRR 比 **1.0917** `[1.0847, 1.0987]` と明確であった一方、重複排除の主効果は **1.0011** `[0.9969, 1.0054]` で不明確であった。
   - **提案設計と6経路統制枠組み**：
     - **M10-GPU（主力の省時間設計）**：正サンプル毎に確率 1/2 で頭または尾を 1 端選択し、同方向の負サンプル 150 件を重複許容で生成。元正サンプルおよび学習用真トリプルを厳格に除外（最大 64 ラウンド再試行、枯渇時は明示失敗）。
     - **M11-GPU（重複排除対照・原プロトコル主判定対象）**：M10 に行内一意制約を追加。
     - **比較経路**：従来 CPU 実装 **A**、混合方向 GPU 対照 **M00**（75＋75）、および同一テンソル規則の CPU 実行経路 **M10-CPU / M11-CPU**（モデル学習はいずれも GPU 上で実施）。
5. **統制確認プロトコル（第4章 4.1）**
   - **共通固定設定**：FB15k-237 公式分割、TransE 250 次元 L1、自己敵対的損失（`logistic_adv`, margin 7, $\alpha=2$）、Adam (`lr=0.0005`)、負サンプル 150、バッチサイズ 5,000、CPU 10 スレッド、単一 RTX 3070。
   - **4 段階独立プロセス評価（全 204/204 有効タスク、欠損ペアなし）**：
     - **S（完全エポック速度）**：12 ペアシード × 6 経路 ＝ 72 タスク（ウォームアップ 1 輪後、連続 5 輪平均）。
     - **T（段階別同期計測）**：6 ペアシード × 6 経路 ＝ 36 タスク（フルバッチ・端数バッチ別集計）。
     - **Q（品質学習）**：12 ペアシード × 4 品質経路（A, M00, M10-GPU, M11-GPU）＝ 48 タスク（1,000 エポック固定、10 輪毎に全件検証、双方向総合検証 MRR 最大チェックポイントを選択）。
     - **E（公式テスト）**：全 Q の検証選模確定およびハッシュ照合後にテストゲートを開放し、48 タスクを各 1 回評価。
   - **統計規則**：独立単位はシードのみ。シード内比の対数平均からペア幾何平均と両側 95% $t$ 信頼区間を算出。
6. **主要な定量結果（第4章 4.2–4.5）**
   - **予測品質（E、12 シード）**：
     - **M10-GPU / A** ＝ **0.9987** `[0.9958, 1.0017]`（事前設定副次比較；下限 > 0.95 により品質閾値を支持。平均テスト MRR：0.319066 vs 0.319469）。
     - **M10-GPU / M00** ＝ **1.0886** `[1.0853, 1.0918]`（同一 GPU 経路での方向組織化介入により約 **+8.86%** 改善）。
     - **M11-GPU / A** ＝ **1.0003** `[0.9980, 1.0027]`（原凍結プロトコル主判定；品質閾値を支持）。
     - **M11-GPU / M10-GPU** ＝ **1.0016** `[0.9987, 1.0045]`（区間が 1 を跨ぎ、重複排除の追加品質利得は不明確）。
   - **実行効率の階層分離（S・T・Q）**：
     - **全体エポック高速化（A / M10-GPU）**：**8.4368 倍** `[8.3489, 8.5255]`（25.242 s → 2.992 s；事後補足比較。原主判定 **A / M11-GPU** は **6.9167 倍** `[6.8513, 6.9827]`）。
     - **同一規則 GPU 経路高速化（M10-CPU / M10-GPU）**：**3.5532 倍** `[3.5312, 3.5753]`（10.630 s → 2.992 s；CPU 経路は H2D 転送を含む）。
     - **重複排除コスト（M11-GPU / M10-GPU）**：**1.2198 倍** `[1.2179, 1.2216]`（1 エポックあたり約 **+21.98%** の時間増）。
     - **段階内訳（T、フルバッチ）**：負サンプル生成が **414.730 ms → 7.074 ms** へ大幅短縮（ステップ全体 465.882 ms → 54.470 ms）し、主たる短縮源がサンプリングであることを裏付け。
     - **学習タスク全体の実コスト（Q、記述平均比）**：8.070 時間 → 1.659 時間（約 **4.8644 倍**）。固定頻度の検証（0.767 時間）が M10 全体時間の約 **46.2%** を占める新たな支配要因となることも判明。
7. **機構解釈の手掛かりと学術的位置づけ（第5章）**
   - **重み競合の局所手掛かり**：学習済み固定パラメータの 2 アンカー観測では、M00 において頭・尾の負サンプル数が 50/50 でも、自己敵対的 softmax 重みの約 **60%–61%** が頭置換側に偏り、方向別正規化により即時勾配が変化することを確認。これは「同一行内の重み競合」という解釈と整合するが、方向介入は候補構成や勾配相関も同時に変えるため、**完全な因果証明とは位置づけない**。
   - **関連研究との境界**：単方向行構成・自己敵対的重みは RotatE 公式実装に先例があり（バッチ交互 vs 正サンプル毎選択という単位差はある）、バッチ共有・テンソル化や品質・効率同時評価も DGL-KE / PyTorch-BigGraph / Marius 等に先例がある。したがって本研究の貢献は「新規サンプリングアルゴリズムの発明」ではなく、**統制された介入証拠・品質閾値を満たす GPU テンソル実装・階層的な効率要因分解**にある。
8. **透明な開示・適用境界・今後の課題（第5章・第6章）**
   - **統計的役割の開示**：原確認プロトコルは M11 を主判定（品質・速度の両主判定とも区間支持で達成）、M10 を事前宣言の省時間代替として設計。本論文で M10 を主結果として提示するのは結果確認後の記述選択であり、全対照群および未補正副次区間を併記する。
   - **妥当性の脅威と境界**：FB15k-237 テストセットは過去段階での歴史的可視性を有し、今回のテストゲートは本段階の選択自由度を制約するものである。結論は単一データセット・TransE 250 次元 L1・固定 1,000 輪・RTX 3070 に限定され、CPU 経路は S/T のみ計測、Q-A-504 における外部 GPU 干渉（2 回失敗）と承認済み再実行も完全開示する。
   - **今後の課題**：①独立損失制御による機構因果の厳密検証、②他モデル（RotatE, DistMult 等）や大規模グラフへの外挿、③サンプリング高速化後に顕在化した検証コスト（46.2%）の最適化。

---

## Part 2: English Version (Abstract / English Thesis / Paper Alignment)

### Working Title
**Quality–Efficiency Trade-offs of Negative Sampling Direction Organization and GPU Execution in Knowledge Graph Embedding Training: A Controlled Empirical Study on muKG**

### Core Thesis Statement
In TransE training within the `muKG` knowledge graph embedding (KGE) framework, naive migration of negative sampling to GPU causes an unexpected **~7.74% test MRR degradation**. Through controlled factorial intervention and 12-seed paired confirmation experiments, this thesis shows that the quality loss stems from **per-positive head/tail direction organization** rather than GPU execution itself, and establishes a tensorized GPU design (**M10**) that meets the historical 95% quality threshold (**0.9987** paired test MRR ratio) while achieving **8.44×** full-epoch speedup over historical baseline **A** and **3.55×** matched-rule GPU-over-CPU execution speedup, alongside a quantitative trade-off analysis against within-row deduplication (**M11**).

### 8-Step Logic Chain (One-Page Blueprint)

1. **Background & System Bottleneck (Ch. 1 & Ch. 2)**
   - KGE training with self-adversarial negative sampling ($k=150$ negatives per positive triple) requires repeated candidate proposal, true-triple filtering, retry loops, and tensor assembly.
   - In historical `muKG` CPU sampling (**path A**), negative sample generation dominates each step (**414.730 ms** sampling out of **465.882 ms** per 5,000-triple full batch; **25.242 s/epoch**), forming the primary training bottleneck.
2. **Counter-Intuitive Motivation (Ch. 1 & Ch. 2)**
   - In legacy unified A/B/C experiments, moving to a tensorized GPU sampler with fixed **75 head + 75 tail** negatives per row (**path C**) accelerated epochs by **~8.45×**, yet dropped test MRR to **0.9226** of historical **A** (95% CI `[0.9097, 0.9358]`, ~7.74% relative drop), failing the pre-defined **0.95** quality threshold.
   - Because the degradation already appeared in the matching CPU rule (**path B**), the failure could not be attributed to GPU hardware execution, shifting the inquiry to **how sampling rules interact with training quality and execution efficiency**.
3. **Research Questions (RQ1–RQ3, Ch. 1)**
   - **RQ1 (Quality)**: Under tensorized GPU negative sampling, how should head/tail directions be organized so that test MRR satisfies the historical **95%** quality threshold?
   - **RQ2 (End-to-End Epoch Efficiency)**: How much full-epoch speedup does the threshold-meeting design achieve relative to historical baseline **A**?
   - **RQ3 (Layered Attribution & Deduplication Trade-off)**: Under the *same* new sampling rule, how much speedup comes from GPU vs. CPU execution? Does within-row deduplication (**M11**) justify its runtime cost?
4. **Factor Decomposition & Proposed Design (Ch. 3)**
   - **2×2 Mechanism Study** (3 paired seeds, 12 validation runs) separates *direction organization* (fixed 75+75 mixed vs. per-positive single-direction 150) from *within-row uniqueness* (duplicates allowed vs. unique). Direction shows a strong main effect on validation MRR (**1.0917**, `[1.0847, 1.0987]`), whereas uniqueness is inconclusive (**1.0011**, `[0.9969, 1.0054]`).
   - **Proposed Schemes & 6-Path Controlled Matrix**:
     - **M10-GPU (Primary Efficiency Focus)**: For each positive triple presentation, choose head or tail with probability 1/2, generate 150 same-direction negatives (duplicates allowed), strictly filter the original positive and training true triples (up to 64 retry rounds; explicit failure if exhausted).
     - **M11-GPU (Deduplicated Counterpart / Original Pre-Registered Primary)**: Identical to M10 plus within-row uniqueness enforcement and candidate capacity check.
     - **Controls**: Historical CPU **A**, mixed-direction GPU **M00** (75+75), and rule-matched CPU paths **M10-CPU / M11-CPU** (all 6 paths train the model on GPU).
5. **Controlled Confirmation Protocol (Ch. 4.1)**
   - **Fixed Configuration**: Official FB15k-237 split, TransE 250d L1, self-adversarial logistic loss (`margin=7`, $\alpha=2$), Adam (`lr=0.0005`), 150 negatives, batch size 5,000, 10 CPU threads, single RTX 3070.
   - **Four Independent-Process Stages (204/204 valid jobs, zero missing pairs)**:
     - **S (Full-Epoch Speed)**: 12 paired seeds × 6 paths = 72 jobs (1 warmup epoch + 5 measured epochs).
     - **T (Stage-Synchronized Breakdown)**: 6 paired seeds × 6 paths = 36 jobs (full batches and tail short batch separated).
     - **Q (Quality Training)**: 12 paired seeds × 4 quality paths (A, M00, M10-GPU, M11-GPU) = 48 jobs (fixed 1,000 epochs, full validation every 10 epochs, checkpoint selected by highest overall bidirectional validation MRR).
     - **E (Gated Official Test)**: 48 jobs opened only after all Q jobs, rankings, and selection manifests passed checksum verification.
   - **Statistical Rule**: Seed is the sole independent replicate; report paired geometric mean ratios and two-sided 95% $t$-intervals on log-ratios.
6. **Key Quantitative Results (Ch. 4.2–4.5)**
   - **Test Quality (E, 12 paired seeds)**:
     - **M10-GPU / A** = **0.9987** `[0.9958, 1.0017]` (pre-specified secondary; lower bound > 0.95 supports threshold; mean MRR 0.319066 vs. 0.319469).
     - **M10-GPU / M00** = **1.0886** `[1.0853, 1.0918]` (+8.86% concurrent direction-organization gain on the same GPU path).
     - **M11-GPU / A** = **1.0003** `[0.9980, 1.0027]` (original pre-registered primary; supports quality threshold).
     - **M11-GPU / M10-GPU** = **1.0016** `[0.9987, 1.0045]` (CI spans 1; additional quality benefit of deduplication remains unclear).
   - **Layered Efficiency & System Cost (S, T, Q)**:
     - **Overall Epoch Speedup (`A / M10-GPU`)**: **8.4368×** `[8.3489, 8.5255]` (25.242 s → 2.992 s; post-hoc supplementary comparison; original primary `A / M11-GPU` = **6.9167×** `[6.8513, 6.9827]`).
     - **Matched Execution Path (`M10-CPU / M10-GPU`)**: **3.5532×** `[3.5312, 3.5753]` (10.630 s → 2.992 s; includes H2D transfer for CPU-sampled negatives).
     - **Deduplication Overhead (`M11-GPU / M10-GPU`)**: **1.2198×** `[1.2179, 1.2216]` (+21.98% epoch runtime).
     - **Stage Attribution (T, full batch)**: Sampling time drops from **414.730 ms → 7.074 ms** (total step 465.882 ms → 54.470 ms), confirming sampling as the main source of savings.
     - **Full-Job Wall-Clock (Q, descriptive mean ratio)**: 8.070 h → 1.659 h (**4.8644×**); fixed-frequency validation (0.767 h) rises to **~46.2%** of M10's total wall-clock time.
7. **Mechanism Clue & Related-Work Positioning (Ch. 5)**
   - **Weight-Competition Clue**: Equal negative counts (75+75) do not imply equal self-adversarial weights. On two trained fixed-parameter anchors, M00 head negatives absorb **~60%–61%** of total softmax weight, and separate per-direction normalization alters immediate gradients. This aligns with a weight-competition explanation, **without claiming complete causal proof** (as direction changes candidate composition and gradient correlation simultaneously).
   - **Non-Overclaiming Contribution**: Single-direction rows and self-adversarial weighting appear in RotatE's official code (batch-alternating vs. per-positive random choice); batched sharing, tensorization, and joint quality–efficiency evaluation appear in DGL-KE, PyTorch-BigGraph, and Marius/MariusGNN. Hence, this thesis claims **controlled empirical intervention evidence, a threshold-meeting tensorized GPU implementation, and layered efficiency attribution**—not a brand-new sampling algorithm.
8. **Transparency, Validity Boundaries & Future Work (Ch. 5 & Ch. 6)**
   - **Pre-Registration vs. Narrative Role**: The original frozen protocol designated **M11** as primary (both quality and speed primary criteria met) and **M10** as a pre-declared faster alternative; highlighting M10 is a post-result presentation choice, and all groups/unadjusted secondary intervals are preserved transparently.
   - **Scope & Threats to Validity**: Historical visibility of the FB15k-237 test set across earlier stages (mitigated within confirmation by test gating, not erased globally); scope bounded to TransE 250d L1, FB15k-237, fixed 1,000-epoch budget, and single RTX 3070; CPU paths measured in S/T only; two external GPU interference failures and one authorized recovery on `Q-A-504` fully disclosed.
   - **Future Work**: (1) Controlled loss-normalization experiments to isolate full causal mechanisms, (2) cross-model (RotatE, DistMult) and larger-graph generalization, and (3) mitigating the post-acceleration validation bottleneck (46.2% of wall-clock).

---

## Part 3: Logic-Chain to 6-Chapter Thesis Mapping

| Logic Chain Step | Target Chapter | Primary Visuals / Tables from `docs/formal_v1/` |
| :--- | :--- | :--- |
| Steps 1–3 (Bottleneck → 7.74% drop → RQ1–3) | **Ch. 1 序論 / Introduction** | Legacy A/B/C motivation figure (`abc-test-mrr-by-direction.png`), summary of bounded contributions |
| Steps 1–2 & Related Work Boundaries | **Ch. 2 基礎知識と関連研究 / Background & Related Work** | TransE + `logistic_adv` formulas, Filtered MRR/Hits@k, Related-work positioning table (`CLAIM_EVIDENCE_MAP` §3) |
| Step 4 (2×2 Decomposition + M10/M11 & 6 Paths) | **Ch. 3 提案手法 / Proposed Design & Controlled Framework** | 6-path rule table (A, M00, M10/M11 GPU & CPU), tensor rejection-sampling & filtering workflow |
| Steps 5–6 (S/T/Q/E Protocol + All Quantitative Results) | **Ch. 4 性能評価 / Experimental Evaluation** | S/T/Q/E protocol table, 3-seed mechanism summary, 12-seed test MRR/Hits & CI table, S speedup table, T breakdown table, Q wall-clock & 3-axis validation curve (`confirmation-validation-2026-11-17.png`) |
| Steps 7–8 (Mechanism Clue + Related Work + Threats) | **Ch. 5 考察と妥当性の脅威 / Discussion & Threats to Validity** | Fixed-anchor weight share (~60%–61%), pre-registration vs. M10 narrative disclosure, scope & Q-A-504 recovery disclosure |
| Steps 3 & 8 (RQ Answers + Future Work) | **Ch. 6 結論と今後の課題 / Conclusion & Future Work** | RQ1–RQ3 closure checklist and minimal next-step roadmap |
