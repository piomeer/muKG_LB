# 修士論文草稿（要旨・第1章）／ Master's Thesis Draft (Abstract & Chapter 1) [v6]

> **Document Scope**: Standalone review manuscript containing the **Title**, **Abstract (JA & EN)**, and **Chapter 1: Introduction (JA & EN)**, 1-to-1 synchronized with `overleaf/chapters/ch01_ja.tex` and `overleaf/chapters/ch01_en.tex`.
> **Version**: v6 (2026-12-09 — Added explicit contrast against `従来手法` in Section 1.4 items 2 & 3 per advisor follow-up, after advisor approved research objective and 3 features).
> **Parallel Chinese Reference**: [`thesis_abstract_and_ch01_zh.md`](thesis_abstract_and_ch01_zh.md)
> **Revision Plan & Review Supplement**: [`revision_plan_and_story_v3_zh.md`](revision_plan_and_story_v3_zh.md)

---

# Part 1: 日本語版（要旨・第1章 序論）

## 論文題目（仮題）
**知識グラフ埋め込み学習の高速化に向けた GPU 並列負例サンプリングの設計と精度・効率トレードオフの評価**
*— µKG における TransE 学習を対象とした要因分析と比較評価 —*

---

## 要旨

知識グラフ埋め込み（KGE）は、不完全な知識グラフ（KG）のリンク予測や、現代の AI システムにおける外部知識活用を支える中核技術である。しかし、多数の負例を用いる自己敵対的負例サンプリング（正例 1 件あたり $k = 150$ 件）を用いた KGE 学習では、負例候補の生成・既知の正しいトリプルとの衝突除外・再試行に伴う計算負荷が極めて大きい。比較対象となる µKG の既存の CPU 実装（従来手法）では、FB15k-237 上の TransE 学習（バッチサイズ 5,000）において 1 フルバッチあたり 414.730 ms（ステップ全体 465.882 ms、1 エポック 25.242 秒）が負例生成に費やされており、学習全体の主要ボトルネックとなっている。

負例サンプリングの GPU 並列化は学習時間を大幅に短縮しうる一方、速度優先の単純な並列設計は深刻なリンク予測精度の低下を招いた。初期の尾エンティティのみを置換する GPU 実装（C1）では頭エンティティの予測精度が大きく低下し、頭尾を均等配分して厳格フィルタを導入した頭尾混在型の実装（各正例に頭 75 件＋尾 75 件を混在）でも、1 エポック全体の学習を約 8.45 倍高速化した反面、テストデータに対する MRR が従来手法比 0.9226（約 **7.74% 低下**）となり、同一規則の CPU 実装でも同様に低下した。そこで頭・尾エンティティの置換方針と重複排除を分離する要因分析実験（アブレーション実験、3 組のペアシード）を実施した結果、精度低下の主因は GPU 計算ではなく**同一正例内での頭・尾負例の混在**にあることを特定した。これに基づき、正例ごとに頭または尾の一方のみをランダムに選択し、同方向 150 件を重複許容・厳格除外で一括生成する単方向 GPU 並列手法（M10）、および重複排除を加えた手法（M11）と 6 経路の比較評価枠組みを構築した。

FB15k-237 上の自己敵対的損失を用いる TransE 学習および単一 RTX 3070 環境で全 204 タスク（12 組のペアランダムシード）の評価実験を実施した結果、提案手法 M10 は従来手法に対するテスト MRR ペア幾何平均比 **0.9987** を達成し、頭尾混在構成で見られた約 7.74% の精度低下をほぼ完全に解消した（同一 GPU 経路上で混在構成から単方向へ切り替えるのみでテスト MRR が約 **+8.86%** 改善）。速度面では、1 エポック全体の学習で従来手法比 **8.44 倍**（25.242 秒 → 2.992 秒）、同一サンプリング規則下の GPU／CPU 比較で **3.55 倍**の高速化を実現し、フルバッチ負例生成を 414.730 ms から 7.074 ms へ圧縮した。一方、重複排除を加えた M11 は 1 エポックあたり **+21.98%** の時間増に対して明確な追加精度利得が認められず（M10 比テスト MRR 1.0016）、M10 が優れた実用トレードオフを示した。さらに、定期検証を含む総学習時間も **4.86 倍**（8.070 時間 → 1.659 時間）短縮され、負例サンプリング高速化後は固定頻度の検証処理（総学習時間の約 **46.2%**）が次期ボトルネックとなることも明らかになった。学習済みモデルを用いた重み分布の分析では、頭尾混在行において件数が 50/50 でも頭負例が自己敵対的 softmax 重みの約 60%–61% を占有する現象が観測され、尾側予測の低下と整合する手掛かりを得た。以上の結果は、KGE の負例サンプリングの GPU 並列化において実行経路だけでなく頭・尾エンティティの置換方針の設計が不可欠であることを示している。

**キーワード**：知識グラフ埋め込み，負例サンプリング，GPU 並列化，置換方針，精度・効率トレードオフ

---

# 第 1 章 序論

## 1.1 研究背景

知識グラフ（Knowledge Graph: KG）は、実世界における人物・場所・概念などの対象（エンティティ）とそれらの関係を、「（頭エンティティ、関係、尾エンティティ）」からなるトリプル $(h, r, t)$ の集合として表現する知識基盤であり、検索エンジン、推薦システム、質問応答、生命科学など幅広い AI 分野の応用を支えてきた `[Ji2021]`。生成 AI が広く普及した現在においても、知識グラフは検証・更新可能な事実知識を明示的に管理できる外部知識基盤として重要な役割を担っている `[Pan2024]`。

一方で、実世界で構築される大規模な知識グラフは、本来存在する正しい事実の多くが欠落した不完全な状態にある。この欠落を補完し、グラフ構造のデータを機械学習モデルで扱うための中核技術が、知識グラフ埋め込み（Knowledge Graph Embedding: KGE）である `[Ji2021]`。KGE は、エンティティと関係を低次元の連続ベクトル空間へ写像し、ベクトル間の計算によってトリプルの正しさの度合い（予測スコア）を数値化することで、欠損したエンティティを予測する「リンク予測（知識グラフ補完）」などのタスクを実現する。

実社会の知識は絶えず更新され、知識グラフの規模も拡大し続けるため、KGE モデルには定期的な再学習やハイパーパラメータ調整に耐えうる高い学習効率が求められる。しかし、知識グラフには観測された正しい事実（正例）のみが記録されており、誤った事実（負例）は明示的に与えられない。そのため学習時には、各正例の頭エンティティまたは尾エンティティを別のエンティティに置換し、誤った事実とみなす例（負例）を人工的に生成する**負例サンプリング**が不可欠となる。ここで、置換によって生成された候補は、偶然にも学習データ内に既に存在する正しいトリプル（**既知の正しいトリプル**）と衝突する場合があるため、衝突した候補を除外して作り直す処理（以下、**再試行**）が必要となる。さらに、モデルの予測スコアが高く見分けにくい負例ほど大きな重みを与えて学習する自己敵対的負例サンプリング `[Sun2019]` のように、正例1件あたり多数の負例を生成する手法では、この衝突判定と再試行に伴う計算負荷が極めて大きくなる。

本研究が対象とする知識グラフ埋め込みフレームワーク µKG `[Luo2022muKG]` の既存の CPU 実装（以下、**従来手法**）では、モデル本体の計算自体は GPU 上で実行される一方、負例候補の生成、既知の正しいトリプルとの衝突判定および再試行処理が CPU 側で逐次実行されている。第 2 章で分析する通り、この負例サンプリング工程が1エポックあたりの学習時間の大半を占める主要なボトルネックとなっている。

## 1.2 問題提起

CPU 側における負例サンプリングのボトルネックを解消する最も直接的なアプローチは、候補生成・衝突判定・再試行の一連の処理を GPU 上の並列テンソル演算（行列や多次元配列に対する一括並列計算）へ移行し、GPU 並列化することである。しかし、従来手法の CPU 実装では、正例を1件ずつ順に処理し、各正例の候補をまとめて衝突判定した上で、衝突して不足した分のみ個別に再試行しているため、正例ごとに再試行の回数や分岐が異なり、そのままの形では GPU 上で効率よく一括並列処理することが難しい。そのため、負例サンプリングを GPU 並列化する際には、並列実行を容易にする目的で「尾エンティティのみを置換する」、あるいは処理の分岐を避けつつ頭側と尾側の件数を均等に保つ目的で「1つの正例に対して頭側と尾側の負例を同数ずつ混ぜて生成する」といった具合に、従来手法とは異なるサンプリング規則が採られやすい。

ところが、負例サンプリングは単なるデータ前処理ではなく、モデルが受け取る負例の分布や損失関数における勾配更新を直接左右する学習アルゴリズムの中核要素である。そのため、GPU 並列化を優先して頭・尾エンティティの置換方針や衝突除外の規則が変化すると、学習速度は向上してもリンク予測精度が大きく低下する恐れがある。したがって、本研究が取り組むべき課題は、単に負例サンプリングを GPU へ移植して計算を速めることではなく、GPU 並列化に伴う精度低下の原因を明らかにした上で、高い学習効率とリンク予測精度を両立できる負例サンプリング手法を確立することにある。

## 1.3 研究目的と研究課題

本研究の目的は、µKG における知識グラフ埋め込み学習の負例サンプリング処理を対象として、従来手法と同等のリンク予測精度を維持しつつ学習を大幅に高速化できる GPU 並列型の負例サンプリング手法を設計・実装することである。この目的を達成するため、本研究では以下の2つの研究課題を設定する。

- **課題 1（GPU 並列化に伴う精度低下の原因解明）**
  µKG の負例サンプリングを GPU 並列化する際にサンプリング規則を変更すると、なぜリンク予測精度が低下するのかを、同一規則下での CPU／GPU 比較および要因分析実験を通じて明らかにし、主要因が GPU 計算自体にあるのか頭・尾エンティティの置換方針にあるのかを特定する。
- **課題 2（精度維持と高速化を両立する GPU 負例サンプリング手法の設計と実装）**
  課題 1 で特定した原因に基づき、従来手法と同等のリンク予測精度を維持しつつ学習時間を大幅に短縮できる GPU 並列型の負例サンプリング手法を設計・実装し、リンク予測精度ならびに1エポックあたりの学習時間および総学習時間によって定量的に評価する。

## 1.4 提案手法の概要

本研究で提案する手法は、従来手法で CPU 上に逐次実装されていた負例サンプリング工程を、リンク予測精度を損なわない条件を保ったまま GPU 上の並列演算として再設計・実装するものである。主な特徴は以下の3点である。

1. **処理全体の GPU 並列テンソル演算化**：
   従来手法では CPU 側で逐次実行されていた負例サンプリング工程全体を GPU 上の並列テンソル演算として再構成し、CPU 側の逐次処理によるボトルネックを解消する。
2. **置換方向の統一と GPU 並列処理への組み込み**：
   従来手法では再試行のたびに頭側・尾側の置換方向が再抽選されうる。これに対し本手法では、課題 1 の分析（第 3 章）に基づき、各正例ごとに頭エンティティまたは尾エンティティの一方のみをランダムに選択し、再試行を含めて全負例を同一方向で一括生成する仕組みを GPU 並列処理に適合する形で組み込む。
3. **全学習データに対する厳密な衝突除外と並列再試行**：
   従来手法では CPU 上で逐次的に集合判定を行い、最終試行時には衝突除外を省略している。これに対し本手法では、学習データ内のすべての既知の正しいトリプルを対象として GPU 上で一括して衝突判定を行い、衝突した候補のみを並列に再試行することで、既知の正しいトリプルを負例に含めない条件を保ちながら高い計算効率を実現する。

## 1.5 本論文の構成

本論文は以下の6章から構成される。

- **第 1 章（序論）**では、研究背景、問題提起、研究目的と研究課題、提案手法の概要、および本論文の構成について述べる。
- **第 2 章（基礎知識と関連研究）**では、知識グラフ、リンク予測と評価指標、および負例サンプリングの基礎を説明した上で、関連研究との位置づけを整理し、µKG の従来手法における計算ボトルネックを分析する。
- **第 3 章（予備実験と提案手法）**では、予備実験および要因分析実験を通じて GPU 並列化に伴う精度低下の要因を分析し、提案手法の設計と実装を詳述する。
- **第 4 章（性能評価）**では、統一した実験条件の下で提案手法と従来手法および他の GPU 化設計を対照評価し、リンク予測精度、1エポックあたりの学習時間および総学習時間、ならびに各設計要素のトレードオフを定量的に検証する。
- **第 5 章（考察）**では、損失関数における重み分布の分析を通じて精度低下が生じる仕組みを考察するとともに、関連研究との比較および実験設計上の制約（妥当性への脅威）について議論する。
- **第 6 章（結論と今後の課題）**では、第 1.3 節で設定した研究課題に対する結論をまとめ、他モデルや大規模データへの拡張などの今後の課題を述べる。

---

# Part 2: English Version (Abstract & Chapter 1: Introduction)

## Working Title
**Design and Accuracy--Efficiency Trade-off Evaluation of GPU-Parallel Negative Sampling for Accelerating Knowledge Graph Embedding Training**
*--- A Factor Analysis and Comparative Study on TransE Training in µKG ---*

---

## Abstract

Knowledge Graph Embedding (KGE) is essential for completing incomplete Knowledge Graphs (KGs) and supporting external factual knowledge in modern AI systems. However, KGE training with self-adversarial negative sampling ($k = 150$ negative examples per positive example) incurs heavy overhead from candidate generation, collision filtering against known true triples, and retry loops. In the existing CPU implementation of µKG (the **conventional method**), TransE training on FB15k-237 (batch size 5,000) spends 414.730 ms per full batch on negative-example generation out of 465.882 ms total step time (25.242 s per epoch), making negative sampling the dominant training bottleneck.

While GPU parallelization of negative sampling can markedly accelerate training, naive speed-first designs caused severe drops in link prediction accuracy: an initial tail-only GPU prototype (**C1**) degraded head-entity prediction, and a mixed-direction design (fixed 75 head + 75 tail negative examples per positive example with strict filtering) sped up per-epoch training by $\sim$8.45$\times$ while dropping test MRR to 0.9226 of the conventional method ($\sim$**7.74% loss**)—a drop replicated on the rule-matched CPU implementation. Through an ablation study (3 paired seeds) decoupling head/tail replacement policy from within-row deduplication, we identify mixed head/tail negative examples within the same positive example—not GPU execution—as the primary cause of accuracy loss. We then design a single-direction GPU-parallel method (**M10**, randomly selecting head or tail per positive example to generate 150 same-direction negative examples in parallel with duplicates allowed and strict filtering), its deduplicated counterpart (**M11**), and a six-path comparative evaluation framework.

Across 204 independent evaluation jobs (12 paired random seeds) for TransE with self-adversarial loss on FB15k-237 and a single RTX 3070, **M10** attains a paired test MRR geometric mean ratio of **0.9987** relative to the conventional method, effectively eliminating the $\sim$7.74% degradation, while switching from mixed to single-direction rows on the identical GPU path improves test MRR by $\sim$**+8.86%** (1.0886). In efficiency, **M10** achieves **8.44$\times$** per-epoch speedup over the conventional method (25.242 s $\rightarrow$ 2.992 s) and **3.55$\times$** matched-rule GPU-over-CPU execution speedup, compressing full-batch sampling from 414.730 ms to 7.074 ms. Enforcing within-row deduplication (**M11**) adds **+21.98%** epoch runtime without establishing clear additional accuracy gain (test MRR ratio 1.0016 over M10), confirming **M10** as the stronger practical trade-off. Total training time including periodic validation also drops **4.86$\times$** (8.070 h $\rightarrow$ 1.659 h), revealing fixed-frequency validation ($\sim$**46.2%** of M10 total training time) as the next system bottleneck. Weight-distribution analysis on trained models further shows that head negative examples in mixed rows absorb $\sim$60%–61% of self-adversarial softmax weight despite equal 50/50 counts, providing a clue consistent with the observed tail-prediction drop. Overall, these findings demonstrate that the head/tail replacement policy is as critical as execution hardware when parallelizing KGE negative sampling on GPUs.

**Keywords**: Knowledge Graph Embedding, Negative Sampling, GPU Parallelization, Replacement Policy, Accuracy--Efficiency Trade-off

---

# Chapter 1: Introduction

## 1.1 Background

A Knowledge Graph (KG) is a structured knowledge base that represents real-world objects (entities) and their relationships as a collection of triples $(h, r, t)$ consisting of a head entity, a relation, and a tail entity `[Ji2021]`. KGs have long supported diverse AI applications, including search engines, recommender systems, question answering, and life sciences. Even as generative AI has become widespread, KGs continue to play an essential role as an external knowledge foundation that explicitly manages verifiable and updatable factual knowledge `[Pan2024]`.

However, large-scale real-world KGs are inherently incomplete, missing many valid facts. To complete such missing links and handle graph-structured data in machine learning models, Knowledge Graph Embedding (KGE) has been widely studied `[Ji2021]`. KGE maps entities and relations into low-dimensional continuous vector spaces and computes a prediction score indicating the plausibility of each triple via vector operations, enabling tasks such as link prediction (knowledge graph completion) for predicting missing entities.

Because real-world knowledge continuously evolves and KGs keep growing, KGE models require high training efficiency to support periodic retraining and hyperparameter tuning. However, KGs record only observed positive examples and do not explicitly provide negative examples. Consequently, training relies on **negative sampling**, which replaces either the head entity or the tail entity of each positive example to artificially construct examples treated as false facts (negative examples). Because randomly generated candidates may happen to collide with **known true triples** already present in the training data, colliding candidates must be filtered out and redrawn (hereafter referred to as **retries**). Furthermore, in methods that generate a large number of negative examples per positive example—such as self-adversarial negative sampling `[Sun2019]`, which assigns larger weights to harder negative examples with higher model prediction scores—the computational overhead of collision checking and retries becomes extremely large.

This thesis focuses on the existing CPU implementation (hereafter referred to as the **conventional method**) of the KGE framework µKG `[Luo2022muKG]`. In the conventional method, model computation executes on the GPU, whereas negative-candidate generation, collision checks against known true triples, and retry processing are executed sequentially on the CPU. As analyzed in Chapter 2, this negative sampling stage accounts for the majority of per-epoch training time and constitutes the primary bottleneck.

## 1.2 Problem Statement

The most direct approach to eliminating the CPU negative-sampling bottleneck is to migrate candidate generation, collision checks, and retry processing onto the GPU using parallel tensor operations (batch parallel computation over matrices and multi-dimensional arrays), achieving GPU parallelization. However, in the conventional CPU implementation, positive examples are processed one by one, candidates for each positive example are checked in bulk for collisions, and only the colliding shortfall is retried individually; thus, retry counts and control branches differ across positive examples, making it difficult to parallelize efficiently on a GPU as-is. Consequently, when parallelizing negative sampling on GPUs, sampling rules different from the conventional method are often adopted—such as replacing only tail entities to facilitate parallel execution, or generating equal numbers of mixed head and tail negative examples per positive example to avoid branching while keeping head and tail counts balanced.

Yet negative sampling is not a mere data preprocessing step; it directly shapes the distribution of negative examples and the gradient updates in the loss function. Therefore, if the head/tail replacement policy or collision-filtering rules change in pursuit of GPU parallelization, link prediction accuracy may degrade substantially even as training speed increases. Thus, the challenge addressed by this thesis is not merely porting negative sampling to the GPU for faster computation, but identifying the cause of accuracy degradation induced by GPU parallelization and establishing a negative sampling method that achieves both high training efficiency and high link prediction accuracy.

## 1.3 Research Objective and Research Questions

The objective of this thesis is to design and implement a GPU-parallel negative sampling method for KGE training in µKG that significantly accelerates training while maintaining link prediction accuracy comparable to the conventional method. To achieve this objective, this thesis addresses two research questions:

- **Question 1 (Identifying the cause of accuracy degradation under GPU parallelization)**:
  Clarify why modifying sampling rules during GPU parallelization of µKG negative sampling degrades link prediction accuracy, and determine through matched-rule CPU/GPU comparisons and ablation experiments whether the primary factor lies in GPU execution itself or in the head/tail replacement policy.
- **Question 2 (Designing and implementing an accuracy-preserving and fast GPU negative sampling method)**:
  Based on the cause identified in Question 1, design and implement a GPU-parallel negative sampling method that substantially reduces training time while maintaining link prediction accuracy comparable to the conventional method, and evaluate it quantitatively in terms of link prediction accuracy as well as per-epoch training time and total training time.

## 1.4 Overview of the Proposed Method

The proposed method redesigns and implements the negative sampling pipeline—which was executed sequentially on the CPU in the conventional method—as parallel tensor operations on the GPU while preserving the conditions required to maintain link prediction accuracy. Its three key features are as follows:

1. **End-to-end GPU-parallel tensorization**:
   Restructures the entire negative sampling pipeline—executed sequentially on the CPU in the conventional method—as GPU-parallel tensor operations, eliminating the sequential CPU processing bottleneck.
2. **Unification of replacement direction integrated into GPU parallelization**:
   In the conventional method, the head/tail replacement direction may be re-drawn on each retry. In contrast, based on the analysis of Question 1 (Chapter 3), the proposed method randomly selects either the head or tail entity once per positive example and generates all negative examples (including retries) in the same direction in a GPU-parallel-friendly manner.
3. **Strict collision filtering over the entire training set and parallel retries**:
   In the conventional method, collision checks are performed sequentially via set operations on the CPU, and filtering is omitted on the final attempt. In contrast, the proposed method performs bulk collision checks on the GPU against all known true triples in the training data and retries only colliding candidates in parallel, achieving high computational efficiency while ensuring that known true triples are excluded from negative examples.

## 1.5 Thesis Organization

This thesis consists of six chapters:

- **Chapter 1 (Introduction)** presents the research background, problem statement, research objective and questions, overview of the proposed method, and thesis organization.
- **Chapter 2 (Preliminaries and Related Work)** introduces knowledge graphs, link prediction and evaluation metrics, and negative sampling, positions this work relative to related studies, and analyzes the computational bottleneck in the conventional µKG method.
- **Chapter 3 (Preliminary Experiments and Proposed Method)** analyzes the factors behind accuracy degradation under GPU parallelization via preliminary and ablation experiments, and details the design and implementation of the proposed method.
- **Chapter 4 (Performance Evaluation)** evaluates the proposed method against the conventional method and other GPU parallelization designs under unified experimental conditions, quantitatively assessing link prediction accuracy, per-epoch training time and total training time, and design trade-offs.
- **Chapter 5 (Discussion)** examines the mechanism behind accuracy degradation through loss-weight distribution analysis, compares the findings with related work, and discusses limitations and threats to validity.
- **Chapter 6 (Conclusion and Future Work)** summarizes the conclusions for the research questions set in Section 1.3 and outlines future directions such as extension to other models and larger datasets.
