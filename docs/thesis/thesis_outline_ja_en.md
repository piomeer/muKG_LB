# 修士論文 6章セクション詳細アウトライン（日本語・英語）／ Master's Thesis 6-Chapter Section-Level Outline (JA & EN)

> **Aligned Storyline**: [`research_story_one_page_ja_en.md`](research_story_one_page_ja_en.md) (v2, Acceleration-first progressive narrative)
> **Parallel Chinese Reference**: [`thesis_outline_zh.md`](thesis_outline_zh.md)
> **Authoritative Evidence Base**: `docs/formal_v1/FINAL_RESEARCH_REPORT.md`, `docs/formal_v1/CLAIM_EVIDENCE_MAP_2026-11-17.md`, `docs/formal_v1/CONFIRMATION_RESULTS_2026-11-17.md`, `docs/formal_v1/RESEARCH_STORY_2026-11-06.md`

---

## Front Matter / 前付（要旨・目次）

- **和文要旨（Abstract in Japanese, ~600–1,000 字）**
  - 背景（KGE 学習の負サンプリングボトルネック）→ 単純な GPU 化による品質劣化の発見（初期尾置換のみ、および 75＋75 混合での MRR 約 7.74% 低下）→ 方向組織化の統制介入と M10 設計 → 主要結果（テスト MRR 比 `0.9987` による品質回復、完全エポック `8.44×`・同一規則 GPU 経路 `3.55×` 高速化、M11 重複排除の `+21.98%` コスト増と不確定利得）→ 適用境界。
- **Abstract in English (~250–350 words)**
  - Exact English counterpart aligned with the Japanese abstract and v2 core thesis statement.
- **目次・図目次・表目次 / Table of Contents, List of Figures, List of Tables**

---

## 第1章 序論 ／ Chapter 1: Introduction

### 1.1 研究背景 ／ 1.1 Research Background
- **JA 要点**（4段階の逆ピラミッド構成で現代 AI 文脈から計算ボトルネックへ収束）：
  1. **現代 AI における知識グラフ（KG）の役割**：顕示的トリプル $(h,r,t)$ により検証可能・更新可能・解釈可能な構造化知識を表現し、検索・推薦・質問応答・医薬・産業知識管理を支える基盤である。さらに大規模言語モデル（LLM）が主流となった現在においても、KG は外部事実基盤（知識強化推論、GraphRAG、事実検証、ハルシネーション抑制等）として不可欠な位置づけを持つ（*引用候補：Ji et al., 2021; Pan et al., 2024 等；過度に LLM サーベイへ広げず 1–2 段落に留める*）。
  2. **KG の不完全性と知識グラフ埋め込み（KGE）の必要性**：実世界の KG は大規模かつ疎で不完全であるため、離散的なエンティティ・関係を低次元連続ベクトル空間へ写像する KGE が、リンク予測（知識補完）・意味検索・ニューラルネットワークとの統合を担う中核技術となっている。
  3. **規模拡大・継続更新に伴う学習効率の課題**：知識グラフの肥大化や現実知識の定期的な更新に伴い、KGE モデルの再学習・ハイパーパラメータ反復の計算コストが実用上の大きな制約となる。
  4. **本研究の焦点（負サンプリングの支配的ボトルネック）**：開世界仮定の下で正トリプル $(h,r,t)$ に対して多数の負サンプル（本対象では $k=150$）を生成・真トリプル除外・再試行する訓練構造において、従来 CPU 負サンプリング（`muKG` 経路 **A**）は 1 フルバッチあたり約 `414.730 ms`（ステップ全体 `465.882 ms`、1 エポック平均 `25.242 s`）を占める支配的ボトルネックとなっている。
- **EN Points** (4-step inverted-pyramid funnel from modern AI context to the runtime bottleneck):
  1. **Role of KGs in Modern AI**: Knowledge Graphs store verifiable, updatable, and interpretable structured facts $(h,r,t)$ powering search, recommendation, QA, biomedicine, and enterprise knowledge systems. Even in the era of Large Language Models (LLMs), KGs remain indispensable as external factual backbones (e.g., KG-enhanced reasoning, GraphRAG, fact verification, and hallucination mitigation; *concisely grounded in 1–2 paragraphs citing surveys such as Ji et al., 2021 and Pan et al., 2024 without drifting into an LLM survey*).
  2. **From KG Incompleteness to KGE**: Because real-world KGs are inherently sparse and incomplete, Knowledge Graph Embeddings (KGEs) map entities and relations into continuous vector spaces to enable link prediction (KG completion), semantic retrieval, and neural integration.
  3. **Growing Scale & Training Efficiency Demand**: As KGs grow and evolve continuously, repeated KGE retraining and hyperparameter tuning make training throughput a practical systems bottleneck.
  4. **Focus of This Thesis (Negative Sampling Bottleneck)**: Under open-world training with self-adversarial negative sampling ($k=150$ negatives per positive triple), candidate proposal, true-triple filtering, retry loops, and tensor preparation dominate historical `muKG` CPU execution (**path A**: ~`414.730 ms` sampling out of `465.882 ms` per 5,000-triple full batch; ~`25.242 s/epoch`).

### 1.2 問題提起：GPU 高速化と予測品質劣化の衝突 ／ 1.2 Problem Statement: The Conflict Between GPU Speedup and Prediction Quality
- **JA 要点**：
  - 単純な GPU テンソル化は速度を劇的に改善する一方、ハードウェア移行に伴い**サンプリング規則（置換方向・フィルタ範囲・重複許容）**が暗黙に変化しやすい。
  - 初期の段階的試作が突き当たった 2 つの壁を動機として提示：
    1. 第 1 世代（C1 尾置換のみ試作）：高速化の可能性を示したが、頭予測精度が大きく低下。
    2. 第 2 世代（75 頭＋75 尾混合＋厳格フィルタの統一 A/B/C）：完全エポックを約 8.45 倍高速化したにもかかわらず、テスト MRR が従来法 A 比で約 **7.74% 低下**（`0.9226`）。しかも同一規則の CPU 経路 B でも同様に低下した。
  - したがって課題は「単なる GPU 移植」ではなく、**予測品質の劣化を抑えつつ KGE 学習を大幅に高速化するためのサンプリング規則設計と階層的検証**である。
- **EN Points**:
  - Hardware migration of negative sampling often alters underlying sampling semantics (direction, filtering, uniqueness).
  - Two motivating walls encountered during iterative acceleration: Gen-1 tail-only prototype (**C1**, head-prediction loss) and Gen-2 balanced 75+75 mixed rows (legacy `A/B/C`: ~8.45× faster epochs yet ~**7.74%** test MRR drop, `0.9226`, replicated on CPU path B).
  - Core challenge: achieving substantial GPU training speedup **while suppressing quality degradation and preserving baseline-comparable link prediction accuracy**.
- **図（Figure 1.1）**：`docs/formal_v1/figures/abc-test-mrr-by-direction.png`（動機図：旧 A/B/C の方向別テスト MRR 低下；旧段階 3 シードであり第 4 章 12 シードと混算しない旨をキャプション明記）。

### 1.3 研究目的と研究課題（RQ1–RQ3） ／ 1.3 Research Objectives and Progressive Research Questions
- **JA 要点**：
  - 研究目的：`muKG` の TransE 学習を対象に、予測品質の劣化を最小限に抑えながら GPU 負サンプリングによる大幅な高速化を実現し、その速度・品質トレードオフを統制実験で解明する。
  - 研究の流れに沿った 3 つの段階的 RQ：
    - **RQ1（高速化と品質劣化の顕在化）**：GPU テンソル負サンプリングによりどの程度の学習高速化が可能か。また、速度優先の単純構成ではどのような品質劣化が生じるか。
    - **RQ2（劣化要因の特定と品質回復設計）**：品質劣化の主要因はどのサンプリング規則にあり、どのように再組織化すれば既存 CPU ベースラインと同等の精度を回復できるか。
    - **RQ3（品質回復後の階層的速度帰属と重複排除トレードオフ）**：品質回復後の構成は全体エポック・同一規則 GPU/CPU 経路・検証込み学習全体でどれだけ速いか。また行内重複排除（M11）のコストと精度利得のバランスはどうか。
- **EN Points**:
  - Overarching objective and the exact 3 progressive RQs (RQ1 Acceleration & Emerging Quality Loss → RQ2 Root-Cause Localization & Quality-Preserving Redesign → RQ3 Layered Efficiency Attribution & Deduplication Trade-off).

### 1.4 本研究の貢献と位置づけ ／ 1.4 Contributions and Scope
- **JA 要点**（誇張を避けた 3 層の具体的貢献）：
  1. **段階的試作から導かれた統制介入証拠**：初期尾置換試作 → 75＋75 混合劣化 → 2×2 要因分解 → 12 シード確認という一貫した検証により、方向組織化が品質回復の決定要因であることを実証。
  2. **品質劣化を解消する GPU テンソル負サンプリング実装（M10）**：従来 CPU ベースライン A と同等の精度（テスト MRR 比 `0.9987`）を維持しつつ、完全エポック `8.44×` 高速化を達成。
  3. **階層的効率帰属と設計トレードオフの定量化**：全体加速（`8.44×`）・同一規則 GPU 経路寄与（`3.55×`）・段階別時間（サンプリング `414.7 ms → 7.1 ms`）・重複排除コスト（M11 `+21.98%`）・検証込み壁時計（`4.86×`, 検証 `46.2%`）を厳密に分離評価。
  - *注記*：新規サンプリングアルゴリズムの発明や全モデル・全ハードウェアへの無条件一般化は主張しない。
- **EN Points**:
  - Same three bounded empirical & engineering contributions without overclaiming algorithmic novelty or universal generalization.

### 1.5 本論文の構成 ／ 1.5 Thesis Organization
- **JA / EN**：第 2 章〜第 6 章（および付録）の役割と論理的つながりを 1 段落＋構成図（任意）で提示。

---

## 第2章 基礎知識と関連研究 ／ Chapter 2: Background and Related Work

### 2.1 知識グラフとリンク予測タスク ／ 2.1 Knowledge Graphs and Link Prediction
- **JA / EN**：
  - 知識グラフ $\mathcal{G}=(\mathcal{E},\mathcal{R},\mathcal{T})$、トリプル $(h,r,t)\in\mathcal{T}$ の形式的定義。
  - リンク予測（頭予測 $(?,r,t)$、尾予測 $(h,r,?)$）の定義。
  - 評価指標の厳密定義：Filtered 設定（検証は `train+valid`、テストは `train+valid+test` 除外）、平均同順位ランキング（average tie rank）、総合・頭・尾の **MRR** および **Hits@1 / Hits@3 / Hits@10**：
    $$\mathrm{MRR} = \frac{1}{N}\sum_{i=1}^{N}\frac{1}{\mathrm{rank}_i}, \qquad \mathrm{Hits@}k = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}(\mathrm{rank}_i \le k).$$

### 2.2 知識グラフ埋め込みモデル TransE と自己敵対的負サンプリング ／ 2.2 TransE and Self-Adversarial Negative Sampling
- **JA / EN**：
  - 本研究で用いる歴史的 TransE のスコア定義：$z(h,r,t)=\lVert e_h+e_r-e_t\rVert_1-\gamma$（250 次元、L1 距離、一様初期化 $\pm(\gamma+2)/d$、正規化なし）。
  - 自己敵対的負サンプリング重み（RotatE §3.3 由来）：
    $$w_{ij} = \operatorname{softmax}_j(-\alpha z_{ij}^-) \quad (\text{stop-gradient / detached})$$
  - バッチ和形式の `logistic_adv` 損失関数（実装 `src/py/experiments/formal_v1/core.py` と一致）：
    $$L = -\frac{1}{2}\left[\sum_i \log\sigma(-z_i^+) + \sum_i \sum_j w_{ij}\log\sigma(z_{ij}^-)\right].$$
  - **重要論点**：全体の頭・尾負サンプル総数が同じ 50/50 であっても、「1 行内に頭・尾を混在させて共通 softmax で正規化する場合」と「1 行を単一方向に揃える場合」とでは、重み $w_{ij}$ の競合構造が異なりうることを数式構造から指摘（ただし数式自体からは最終精度優劣を先験的に断定しない）。

### 2.3 関連研究と本研究の位置づけ ／ 2.3 Related Work and Positioning
- **JA / EN**（`CLAIM_EVIDENCE_MAP_2026-11-17.md` §3 の精査に基づく正確な位置づけ）：
  1. **自己敵対的負サンプリングと単方向構成**：**RotatE**（論文 §3.3 および公式 `dataloader.py` / `model.py`）— 単方向行構成と自己敵対的重みは既知。ただし公式コードは「頭バッチ・尾バッチを交互切替＋NumPy/CPU 生成」であるのに対し、本研究の M10 は「正サンプル提示ごとにランダム 1 端選択＋GPU テンソル拒否サンプリング」であり、選択単位と実装形態が異なる。
  2. **バッチ共有・テンソル化による KGE 学習高速化**：**DGL-KE**（CPU サンプリング・グループ内負サンプル共有・テンソル評価）、**PyTorch-BigGraph**（バッチ負サンプリング・行列化スコア計算）— バッチテンソル化自体は既存システム思想。
  3. **キャッシュ・クエリ指向の負サンプリング**：**NSCaching**（スコア更新付き候補キャッシュ）、**SMORE**（マルチホップクエリ向け双方向拒否サンプリング；「双方向」はクエリ探索方向であり本論文の行内 75＋75 混合とは別概念）。
  4. **システム効率と予測品質の同時評価**：**Marius / MariusGNN (COMET)**（データ移動・パイプライン・パーティションキャッシュにおける時間と MRR の同時評価）— 品質・効率同時評価の重要先例。本研究は GPU 常駐型 `muKG` 構成におけるサンプリング規則介入に特化。
  5. **隣接領域との区別**：**Fast KGC**（学習済み埋め込みの GPU 補完検索であり学習時負サンプリングとは段階が異なる）、マルチ GPU 分散フレームワーク（全文未照合項の限界を誠実に注記）。
- **表（Table 2.1）**：主要関連研究と本研究（M00/M10/M11）の 6 軸比較表（選端単位・真トリプルフィルタ・行内重複・自己敵対的重み・サンプリング実行位置・品質評価範囲）。

### 2.4 既存 `muKG` における負サンプリングと課題 ／ 2.4 Negative Sampling in Existing `muKG` and Open Problems
- **JA / EN**：
  - 学習 1 ステップの処理パイプライン（正サンプル抽出 → 候補生成 → 真トリプルフィルタ・再試行 → テンソル化・転送 → スコア・損失・逆伝播・更新）。
  - 歴史的 CPU 実装（経路 **A**）のアルゴリズム特性（再試行毎の方向選択、ラウンド内非復元抽出、最終ラウンドのフォールバック挙動）と実行ボトルネック。
  - **課題の集約**：単純な GPU 化で規則が暗黙に変わると精度が大きく崩れる恐れがあるため、「高速化 → 品質劣化の原因究明 → 品質回復と効率帰属」を段階的に解く必要があることを示し、第 3 章へ接続。
- **図（Figure 2.1）**：KGE 学習 1 ステップの処理フローと負サンプリングボトルネック位置の概念図。

---

## 第3章 提案手法：段階的設計と方向組織化 GPU 負サンプリング ／ Chapter 3: Proposed Methodology — Iterative Design and Direction-Organized GPU Negative Sampling

### 3.1 初期試作と設計課題の段階的発見（RQ1 へのアプローチ） ／ 3.1 Preliminary Prototypes and Iterative Problem Discovery
- **JA / EN**（ユーザーの研究プロセスに忠実な「第 1 世代 → 第 2 世代」の演進）：
  - **第 1 世代：尾置換のみ GPU 試作（C1 原型）**
    - 設計意図：最小限のテンソル操作（尾エンティティ一括置換＋バッチ内正尾集合フィルタ）で GPU 負サンプリングの高速化可能性を検証。
    - 得られた知見と限界：旧 C1-R1 実験（400 次元 L2 SimpleTransE 等の別プロトコル）で約 6.01 倍のエポック高速化を確認し GPU 化の有効性を掴んだ一方、予備品質診断（C1-Q1 および 100 輪 seed-7 診断：尾のみ GPU の頭 MRR `0.15192` vs 歴史 CPU `0.18945`）において、**尾のみの置換は頭予測精度を著しく損ない、バッチ単位フィルタも学習真トリプル除外として不厳密である**ことが判明。
    - *注意書き*：C1 は別プロトコルの探索的試作であり、第 4 章の 12 シード正式確認統計には合算しない。
  - **第 2 世代：頭尾均等混合（75＋75）＋厳格フィルタ（旧 A/B/C 設計）**
    - 設計意図：第 1 世代の 2 欠点を解消するため、各正サンプルに対し「頭 75 件＋尾 75 件」を固定配分し、完全トリプル単位で学習真トリプルを厳格除外（最大 64 ラウンド再試行、枯渇時は明示エラー）。
    - 遭遇した反直感的な壁：統一モデル・評価（旧 A/B/C）で完全エポックは約 8.45 倍高速化されたが、テスト MRR が従来法 A 比約 **7.74% 低下**（`0.9226`）。さらに同一規則の CPU 経路 B でも同様に低下したため、**問題は GPU 実行ではなくサンプリング規則内部にある**と絞り込まれた。

### 3.2 品質劣化要因の直交分解（2×2 機構設計） ／ 3.2 Orthogonal Factor Decomposition (2×2 Mechanism Design)
- **JA / EN**：
  - 歴史実装 A と第 2 世代規則の差分を整理し、品質に影響しうる 2 つの主要設計軸を抽出：
    1. **方向組織化（Direction Organization）**：行内混合（75 頭＋75 尾） vs 正サンプル毎の単方向（確率 1/2 で頭または尾を選び 150 件すべて同方向）。
    2. **行内重複制約（Within-Row Uniqueness）**：重複許容（高速・単純） vs 行内一意（重複排除・追加計算必要）。
  - 同一 GPU テンソル基盤上で 2×2 の 4 構成（**M00 / M01 / M10 / M11**）を定義し、まず 3 ペアシードの検証学習で主効果と交互作用を切り分ける設計思想を説明。
- **表（Table 3.1）**：2×2 機構要因設計表（M00, M01, M10, M11 の方向・重複定義）。

### 3.3 提案方式（M10 / M11）の GPU テンソル負サンプリングアルゴリズム ／ 3.3 Tensorized GPU Negative Sampling Design (M10 & M11)
- **JA / EN**：
  - **M10-GPU（主力設計：単方向・重複許容）の具体的処理フロー**（`src/py/experiments/formal_v1/mechanism_sampling.py` に準拠）：
    1. 正サンプルバッチ $(h_i, r_i, t_i)_{i=1}^{B}$ に対し、各正サンプル独立に Bernoulli(0.5) で置換端（頭または尾）を決定。
    2. 全 $B \times k$（$k=150$）の候補エンティティを GPU 上で一様整数生成（`torch.randint`）。
    3. 置換後の候補トリプルに対し、元正サンプルおよび学習セット全真トリプルとの衝突判定をベクトル化検索で実行。
    4. 無効候補のみを再生成する最大 64 ラウンドの拒否再試行ループ（ホスト側収束判定を含む点も実装事実として明記；枯渇時は黙って真サンプルを混ぜず明示失敗）。
  - **M11-GPU（重複排除版：単方向・行内一意）の追加処理**：
    - 各行の有効候補容量チェック（理論上 $k$ 件の一意負サンプルが存在するか事前検証）＋行内重複検出・再試行の追加手順と追加計算コスト要因を解説。
- **図（Figure 3.1）**：M00（75＋75 混合）と M10（単方向 150・重複許容）および M11（単方向 150・一意）のバッチテンソル構造とフィルタ・再試行アルゴリズム比較図（新規作成推奨、または疑似コード Algorithm 1）。

### 3.4 効率帰属と品質比較のための 6 経路統制フレームワーク ／ 3.4 Six-Path Controlled Comparison Matrix
- **JA / EN**：
  - 全体高速化・方向組織化効果・GPU 実行経路寄与・重複排除コストを混同せず切り分けるため、以下の 6 経路を統一学習ループ上に配置（全経路でモデル計算は GPU 実行）：
    - `A`（歴史 CPU） ↔ `M10-GPU`：全体スキームとしての品質回復と完全エポック加速。
    - `M00` ↔ `M10-GPU`：同一 GPU 経路・同一フィルタ下での**方向組織化介入**の純粋な品質比較。
    - `M10-CPU` ↔ `M10-GPU`（および `M11-CPU` ↔ `M11-GPU`）：**同一テンソル規則下**での CPU 実行（＋H2D 転送）と GPU 実行の経路効率比較。
    - `M10-GPU` ↔ `M11-GPU`：**行内重複排除**の品質利得と実行時間コストのトレードオフ。
- **表（Table 3.2）**：6 経路（A, M00, M10-GPU, M11-GPU, M10-CPU, M11-CPU）の規則・実行デバイス・担当検証質問の一覧表。

---

## 第4章 性能評価 ／ Chapter 4: Experimental Evaluation

### 4.1 実験環境・プロトコル・統計設計 ／ 4.1 Experimental Setup, Protocol, and Statistical Design
- **JA / EN**：
  - **データセットとモデル固定条件**：FB15k-237 公式分割（14,541 エンティティ、237 関係、train 272,115 / valid 17,535 / test 20,466）、TransE 250 次元 L1、`logistic_adv`（margin 7, $\alpha=2$）、Adam（`lr=0.0005`）、$k=150$、バッチサイズ 5,000（54 フルバッチ＋1 短バッチ 2,115 件；CUDA 事前検査ピーク reserved 37.2%、OOM なし）。
  - **ハードウェア・ソフトウェア環境**：RTX 3070 (8,192 MiB)、CPU 10 スレッド（interop 1）、Python 3.13.12、PyTorch 2.7.1+cu118、CUDA 11.8。
  - **4 段階独立プロセス設計（S / T / Q / E、全 204/204 有効タスク）**：
    - `S`（72 タスク、シード 521–532）：ウォームアップ 1 輪＋連続 5 計測輪の完全エポック時間。
    - `T`（36 タスク、シード 541–546）：独立段階同期によるステップ内訳（フルバッチ・短バッチ分離）。
    - `Q`（48 タスク、シード 501–512）：固定 1,000 輪、10 輪毎全件検証（計 4,800 回）、最高総合検証 MRR でチェックポイント選択。
    - `E`（48 タスク、同 Q）：全 Q 完了・検証選模固定・テストファイル SHA-256 照合後にテストゲートを開放し各 1 回評価。
  - **統計規則とペア設計**：同シード間で初期パラメータ・正サンプル順序を共有。シードを唯一の独立単位とし、対数比 $x_s=\log r_s$ からペア幾何平均 $\exp(\bar{x})$ および自由度 $n-1$ の両側 95% $t$ 信頼区間を算出。
- **表（Table 4.1）**：実験固定パラメータおよびハードウェア環境一覧。
- **表（Table 4.2）**：S / T / Q / E 4 段階のシード・タスク数・計測対象一覧。

### 4.2 予備・機構検証の結果：劣化の再現と方向要因の特定（RQ1・RQ2 前半） ／ 4.2 Preliminary and Mechanism Findings: Quality Drop and Direction Factor
- **JA / EN**：
  - **旧 A/B/C による品質劣化の再現**：3 シード品質対照で `C/A` テスト MRR 比 `0.9226` `[0.9097, 0.9358]`（約 7.74% 低下）、5 シード速度対照で `A/C = 8.453×`、`B/C = 3.493×`。A→B で既に劣化が出現。
  - **3 シード 2×2 機構要因検証（12 検証学習）**：
    - 総合検証 MRR 平均：`M00 = 0.265991`、`M01 = 0.266499`、`M10 = 0.290606`、`M11 = 0.290712`。
    - 方向効果：`M10/M00 = 1.0925` `[1.0883, 1.0968]`、`M11/M01 = 1.0909` `[1.0778, 1.1040]`、方向主効果 **`1.0917`** `[1.0847, 1.0987]`。
    - 重複排除効果：一意性主効果 **`1.0011`** `[0.9969, 1.0054]`（交互作用とも不明確）。
  - これにより方向組織化を品質回復の主軸として 12 シード最終確認へ進む根拠を示す（原プロトコルでは検証平均僅差で M11 を主判定、M10 を省時間代替に設定した経緯も簡潔に明記）。
- **図（Figure 4.1）**：`docs/formal_v1/figures/mechanism-validation-by-direction.png`（2×2 機構実験の方向別検証 MRR）。

### 4.3 最終確認における予測品質評価（RQ2 後半） ／ 4.3 Link Prediction Quality Results in Confirmation Experiments
- **JA / EN**：
  - 12 ペアシード公式テスト（E 段階 48 タスク）の総合・頭・尾 MRR および Hits@1 / 3 / 10 の完全報告：
    - `A`：総合 MRR `0.319469`（頭 `0.226296` / 尾 `0.412643`）、Hits@10 `0.516393`。
    - `M00`：総合 MRR `0.293104`（頭 `0.213595` / 尾 `0.372613`）、Hits@10 `0.501474`。
    - `M10-GPU`：総合 MRR **`0.319066`**（頭 `0.226418` / 尾 `0.411715`）、Hits@10 `0.515972`。
    - `M11-GPU`：総合 MRR `0.319577`（頭 `0.227184` / 尾 `0.411969`）、Hits@10 `0.516711`。
  - ペア比と 95% 信頼区間：
    - **`M10-GPU / A` ＝ `0.9987` `[0.9958, 1.0017]`**：第 2 世代（`M00`）の約 7.74% 劣化をほぼ完全に解消し、既存 CPU ベースライン A と同等の精度を回復（事前設定副次比較；完全数学的等価は主張しない）。
    - **`M10-GPU / M00` ＝ `1.0886` `[1.0853, 1.0918]`**：同一 GPU 経路・同期テストで方向組織化のみにより約 **+8.86%** の MRR 改善を確認。
    - **`M11-GPU / A` ＝ `1.0003` `[0.9980, 1.0027]`**（原凍結プロトコル主判定；品質維持を支持）。
  - 頭・尾別の観察：M00 では特に尾クエリの低下が大きく（`0.4126 → 0.3726`）、M10 / M11 では頭・尾双方とも A とほぼ同水準まで回復。
- **表（Table 4.3）**：12 シード最終テスト品質表（総合・頭・尾の MRR, Hits@1/3/10）。
- **表（Table 4.4）**：最終品質ペア比・95% CI・統計的役割一覧。
- **図（Figure 4.2）**：`output/results/confirmation_v1/analysis-01/head-tail-metrics.png`（4 経路の頭・尾別テスト指標比較）。

### 4.4 実行効率の階層評価と段階別時間内訳（RQ3 前半） ／ 4.4 Layered Efficiency Evaluation and Stage-Level Time Breakdown
- **JA / EN**：
  - **S 段階（12 シード完全学習エポック速度）**：
    - 平均エポック時間：`A = 25.242 s`、`M00 = 3.002 s`、`M10-GPU = 2.992 s`、`M11-GPU = 3.649 s`、`M10-CPU = 10.630 s`、`M11-CPU = 13.320 s`。
    - 全体スキーム高速化 **`A / M10-GPU` ＝ `8.4368×`** `[8.3489, 8.5255]`（事後補足比較；原主判定 `A / M11-GPU = 6.9167×` `[6.8513, 6.9827]`）。
    - 同一規則 GPU 実行経路寄与 **`M10-CPU / M10-GPU` ＝ `3.5532×`** `[3.5312, 3.5753]`（`M11-CPU / M11-GPU = 3.6499×` `[3.6174, 3.6828]`）。
    - *重要解釈*：8.44 倍の全体高速化をすべて GPU ハードウェア単体の効果と混同せず、アルゴリズム・テンソル実装刷新（A→M10-CPU）と GPU 実行＋転送削減（M10-CPU→M10-GPU）に階層分離する。
  - **T 段階（6 シード段階別同期内訳、ms/step）**：
    - フルバッチ負サンプル生成：`A = 414.730 ms` → `M10-CPU = 143.512 ms` → `M10-GPU = 7.074 ms`（`M11-GPU = 19.158 ms`）。
    - フルバッチ全体ステップ：`A = 465.882 ms` → `M10-CPU = 194.557 ms` → `M10-GPU = 54.470 ms`。
    - 順伝播・損失・逆伝播は経路間でほぼ一定であり、**高速化の主源泉が負サンプル生成の大幅圧縮にある**ことを実証（短バッチも別表で併記、T の同期計測は S の代替としない）。
  - **Q 段階（学習＋検証を含む実運用コストと 3 横軸学習曲線）**：
    - 完了ワーカー壁時計平均：`A = 8.070 h` → `M10-GPU = 1.659 h`（記述平均比 **`4.8644×`**、`M11-GPU = 1.846 h`）。
    - 検証時間（10 輪毎・計 100 回）は全経路共通で約 `0.767 h` のため、M10 では**検証が全壁時計時間の約 46.2%** を占める新たな支配要因となる。
- **表（Table 4.5）**：S 段階エポック時間・階層速度比（95% CI 付き）および T 段階フルバッチ・短バッチ時間内訳表。
- **表（Table 4.6）**：Q 段階学習時間・検証時間・総壁時計時間および E テスト時間表。
- **図（Figure 4.3）**：`output/results/confirmation_v1/analysis-01/step-stages.png`（ステップ段階別時間内訳）。
- **図（Figure 4.4）**：`docs/formal_v1/figures/confirmation-validation-2026-11-17.png`（同一 4,800 検証記録の 3 横軸：エポック数／累計学習時間／学習ループ壁時計時間）。

### 4.5 行内重複排除（M11）のトレードオフと実行完全性（RQ3 後半） ／ 4.5 Deduplication Trade-off (M11 vs. M10) and Execution Integrity
- **JA / EN**：
  - **M11 vs M10 の定量比較**：
    - 品質比：`M11-GPU / M10-GPU = 1.0016` `[0.9987, 1.0045]`（95% CI が 1 を跨ぎ、追加品質利得は不確定）。
    - 速度比：`M11-GPU / M10-GPU = 1.2198` `[1.2179, 1.2216]`（1 エポックあたり約 **+21.98%** の時間増；T 段階のサンプリングは `7.074 ms → 19.158 ms`）。
    - 結論：追加品質利得が不明確なままエポック時間を約 22% 増加させるため、**実用的な高速化・品質両立設計としては M10 が合理的選択**（ただし重複排除の無効性や厳密等価を断定するものではない）。
  - **実行完全性と実験運用記録**：204/204 有効タスク完了（成功ワーカー累計 161.20 時間、失敗 5.03 時間、暦スパン 175.84 時間）、`Q-A-504` の外部 GPU 干渉による 2 回失敗と承認済み同シード再実行、独立検証スクリプトによる 204 タスク・7,202 ファイル照合済みを簡潔に報告。

---

## 第5章 考察と妥当性の脅威 ／ Chapter 5: Discussion and Threats to Validity

### 5.1 なぜ方向組織化が品質を左右するのか：自己敵対的重み競合の手掛かり ／ 5.1 Why Direction Organization Matters: Self-Adversarial Weight-Competition Clue
- **JA / EN**：
  - 学習済み固定パラメータの 2 アンカー（異なる学習軌跡）における追加診断結果を提示：
    - `M00` では負サンプル**件数**は頭 75・尾 75（50/50）であるにもかかわらず、自己敵対的 softmax の**重み総量**では頭負サンプルが約 **60%–61%** を占有し、尾側の相対重みが圧縮されていた。
    - 方向別に正規化した場合、即時勾配が明確に変化することを確認。
  - **解釈の限界（厳密な境界）**：方向組織化の変更は softmax 競合だけでなく「1 行の候補構成」や「サンプル間の勾配相関」も同時に変化させ、またアンカーは単一モデルの縦断追跡ではない。したがって「重み競合仮説と整合する局所的機構手掛かり」として位置づけ、**完全な因果証明とは主張しない**。
- **図（Figure 5.1）**：`docs/formal_v1/figures/mechanism-weight-mass.png`（固定パラメータアンカーにおける頭・尾の自己敵対的重み分布）。

### 5.2 関連研究との再対照と本研究の貢献境界 ／ 5.2 Re-positioning Against Related Work and Contribution Boundaries
- **JA / EN**：
  - RotatE（バッチ交互単方向 vs M10 正サンプル毎ランダム単方向）、DGL-KE / PyTorch-BigGraph（バッチ共有・テンソル化）、Marius / MariusGNN（品質・効率同時評価）との異同を実験結果と結びつけて再整理。
  - 「新規サンプリングアルゴリズムの発明」ではなく、**GPU 高速化時に見落とされやすい方向組織化の品質影響を統制実験で解明し、品質維持と 8.44× 高速化を両立する具体的実装・階層帰属を示した実証的・工学的貢献**であることを明快に定義。
  - 初期に並行探索したコスト予測・CBP/FFD 路線については、監査により証拠不十分と判断し本研究の貢献から除外した旨を 1 段落で透明に整理（研究の誠実性）。

### 5.3 統計的役割・テスト履歴・選択バイアスに関する透明開示 ／ 5.3 Statistical Roles, Test-Set History, and Selection Transparency
- **JA / EN**：
  - **原プロトコル主判定（M11）と論文主結果（M10）の区別**：原凍結設計は M11 を主判定（品質・速度とも支持）、M10 を事前宣言の省時間代替としていた。結果確認後に効率優位な M10 を中心に記述する選択を透明に開示し、全副次区間が多重比較未補正であることを明記。
  - **テストセットの歴史的可視性**：FB15k-237 公式テストは旧 A/B/C 段階でも使用されており、確認段階のテストゲートと検証選模は本段階の選択自由度を厳しく制約するものの、研究全体としての歴史的可視性を消去するものではない。

### 5.4 適用範囲と妥当性の脅威（Threats to Validity） ／ 5.4 Scope Limitations and Threats to Validity
- **JA / EN**：
  - **外的妥当性**：単一データセット（FB15k-237）、単一モデル・損失（TransE 250d L1, `logistic_adv`）、固定 1,000 エポック予算（漸近最適や完全収束は主張しない）、単一 GPU（RTX 3070）・10 CPU スレッドに限定。
  - **内的・構成概念妥当性**：CPU 適合経路（`M10-CPU`, `M11-CPU`）は速度 S/T のみ計測し 1,000 輪品質学習は未実施（同一確率分布だが乱数軌跡一致は前提としない）；歴史基線 A は `muKG` 歴史アルゴリズムであり全 CPU 最適化実装の上限ではない；GPU 実装内部には収束判定の `.item()` ホスト同期が存在；`Q-A-504` の外部 GPU 干渉と境界リソース監視の限界。
  - **システム視点の示唆**：サンプリング高速化後に浮上した検証比率 46.2% は、本プロトコルの 10 輪毎全件検証設定に依存する現象であり、実運用での評価頻度・検証高速化設計への重要な示唆となる。

---

## 第6章 結論と今後の課題 ／ Chapter 6: Conclusion and Future Work

### 6.1 本研究のまとめ（RQ1–RQ3 への最終回答） ／ 6.1 Summary of Findings (Closing RQ1–RQ3)
- **JA / EN**：第 1 章で立てた 3 つの段階的 RQ に対し、1 対 1 で簡潔に閉結：
  - **RQ1 への回答**：GPU テンソル負サンプリングにより完全エポック約 8.45 倍級の高速化が可能だが、速度優先の単純構成では第 1 世代（尾置換のみ）で頭予測低下、第 2 世代（75＋75 混合）でテスト MRR 約 7.74% 低下が生じ、後者は CPU 経路でも再現される規則由来の劣化であった。
  - **RQ2 への回答**：2×2 機構分解により「行内頭尾混合 vs 単方向組織化」が主要因であることを特定（方向主効果 `+9.17%`）。正サンプル毎単方向構成 **M10** により、12 シード公式テストで `M10/A = 0.9987`（`M10/M00 = 1.0886`）を達成し、品質劣化をほぼ完全に解消した。
  - **RQ3 への回答**：品質を回復した **M10-GPU** は従来法 A 比で完全エポック **8.44 倍**、同一規則 GPU/CPU 経路で **3.55 倍**高速化し（サンプリング時間 `414.7 ms → 7.1 ms`）、検証込み全体壁時計でも **4.86 倍**短縮。重複排除 **M11** は毎輪 **+21.98%** の時間増に対し品質利得が不確定（`1.0016`, CI 跨 1）であり、M10 が優れた品質・効率トレードオフであることを示した。

### 6.2 今後の課題 ／ 6.2 Future Work
- **JA / EN**（最小かつ根拠のある 3 つの拡張方向）：
  1. **機構因果の厳密検証**：方向組織化を維持したまま損失正規化のみを独立制御する学習実験により、自己敵対的重み競合と候補構成・勾配相関の寄与を完全分離する。
  2. **外的適用範囲の拡張**：RotatE・DistMult・ComplEx 等の他スコア関数／損失、WN18RR や大規模知識グラフ（OGB 等）、および異なる GPU アーキテクチャでの再現・外挿検証。
  3. **次期ボトルネック（検証工程）の最適化**：負サンプリング高速化後に全学習時間の 46.2% を占めるに至った全件検証の頻度設計・候補ランキング高速化によるエンドツーエンド最適化。

---

## Back Matter / 後付（謝辞・参考文献・付録）

- **謝辞 / Acknowledgments**
- **参考文献 / References**（KG/KGE サーベイ [Ji et al. 2021; Pan et al. 2024], TransE, FB15k-237, RotatE, DGL-KE, PyTorch-BigGraph, NSCaching, SMORE, Marius, MariusGNN, Fast KGC, `muKG` 原典等）
- **付録 A / Appendix A**：凍結実験設定・ソフトウェアバージョン・主要ファイル SHA-256 再現性一覧（`docs/formal_v1/HANDOVER.md` §2–§4 準拠）
- **付録 B / Appendix B**：12 ペアシード全 48 件の個別テスト MRR・ベストエポック一覧（`docs/formal_v1/CONFIRMATION_RESULTS_2026-11-17.md` 準拠）
- **付録 C / Appendix C**：`Q-A-504` 外部 GPU 干渉障害・承認済み回復記録および初期探索（C1・コストモデル・CBP）の履歴境界一覧
