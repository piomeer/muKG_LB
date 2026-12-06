# 修士論文草稿（要旨・第1章）／ Master's Thesis Draft (Abstract & Chapter 1) [v3]

> **Document Scope**: Standalone review manuscript containing the **Title**, **Abstract (JA & EN)**, and **Chapter 1: Introduction (JA & EN)**, strictly aligned with [`terminology_glossary_zh_ja_en.md`](terminology_glossary_zh_ja_en.md).
> **Version**: v3 (2026-12-06 — Revised per advisor feedback: removed Ch.1 results/contributions, Fig. 1.1, concrete hyperparameters, and `開世界仮定`; unified locked terms `トリプル`, `AI`, `正例`, `負例`, `既知の正しいトリプル`, `負例サンプリング`, `従来手法`, `総学習時間`, `リンク予測精度`).
> **Parallel Chinese Reference**: [`thesis_abstract_and_ch01_zh.md`](thesis_abstract_and_ch01_zh.md)
> **Revision Plan**: [`revision_plan_and_story_v3_zh.md`](revision_plan_and_story_v3_zh.md)

---

# Part 1: 日本語版（要旨・第1章 序論）

## 論文題目（仮題）
**知識グラフ埋め込み学習の高速化に向けた GPU 並列負例サンプリングの設計と精度・効率トレードオフの評価**
*— muKG における TransE 学習を対象とした要因分析と比較評価 —*

---

## 要旨

知識グラフ埋め込み（KGE）は、不完全な知識グラフ（KG）のリンク予測や、現代の AI システムにおける外部知識活用を支える中核技術である。しかし、多数の負例を用いる自己敵対的負例サンプリング（正例 1 件あたり $k = 150$ 件）を用いた KGE 学習では、負例候補の生成・既知の正しいトリプルとの衝突除外・再試行に伴う計算負荷が極めて大きい。比較対象となる `muKG` の既存の CPU 実装（従来手法）では、FB15k-237 上の TransE 学習（バッチサイズ 5,000）において 1 フルバッチあたり 414.730 ms（ステップ全体 465.882 ms、1 エポック 25.242 秒）が負例生成に費やされており、学習全体の主要ボトルネックとなっている。

負例サンプリングの GPU 並列化は学習時間を大幅に短縮しうる一方、速度優先の単純な並列設計は深刻なリンク予測精度の低下を招いた。初期の尾エンティティのみを置換する GPU 実装（C1）では頭エンティティの予測精度が大きく低下し、頭尾を均等配分して厳格フィルタを導入した頭尾混在型の実装（各正例に頭 75 件＋尾 75 件を混在）でも、1 エポック全体の学習を約 8.45 倍高速化した反面、テストデータに対する MRR が従来手法比 0.9226（約 **7.74% 低下**）となり、同一規則の CPU 実装でも同様に低下した。そこで頭・尾エンティティの置換方針と重複排除を分離する要因分析実験（アブレーション実験、3 組のペアシード）を実施した結果、精度低下の主因は GPU 計算ではなく**同一正例内での頭・尾負例の混在**にあることを特定した。これに基づき、正例ごとに頭または尾の一方のみをランダムに選択し、同方向 150 件を重複許容・厳格除外で一括生成する単方向 GPU 並列手法（M10）、および重複排除を加えた手法（M11）と 6 経路の比較評価枠組みを構築した。

FB15k-237 上の自己敵対的損失を用いる TransE 学習および単一 RTX 3070 環境で全 204 タスク（12 組のペアランダムシード）の評価実験を実施した結果、提案手法 M10 は従来手法に対するテスト MRR ペア幾何平均比 **0.9987** を達成し、頭尾混在構成で見られた約 7.74% の精度低下をほぼ完全に解消した（同一 GPU 経路上で混在構成から単方向へ切り替えるのみでテスト MRR が約 **+8.86%** 改善）。速度面では、1 エポック全体の学習で従来手法比 **8.44 倍**（25.242 秒 → 2.992 秒）、同一サンプリング規則下の GPU／CPU 比較で **3.55 倍**の高速化を実現し、フルバッチ負例生成を 414.730 ms から 7.074 ms へ圧縮した。一方、重複排除を加えた M11 は 1 エポックあたり **+21.98%** の時間増に対して明確な追加精度利得が認められず（M10 比テスト MRR 1.0016）、M10 が優れた実用トレードオフを示した。さらに、定期検証を含む総学習時間も **4.86 倍**（8.070 時間 → 1.659 時間）短縮され、負例サンプリング高速化後は固定頻度の検証処理（総学習時間の約 **46.2%**）が次期ボトルネックとなることも明らかになった。学習済みモデルを用いた重み分布の分析では、頭尾混在行において件数が 50/50 でも頭負例が自己敵対的 softmax 重みの約 60%–61% を占有する現象が観測され、尾側予測の低下と整合する手掛かりを得た。以上の結果は、KGE の負例サンプリングの GPU 並列化において実行経路だけでなく頭・尾エンティティの置換方針の設計が不可欠であることを示している。

**キーワード**：知識グラフ埋め込み，負例サンプリング，GPU 並列化，置換方針，精度・効率トレードオフ

---

# 第 1 章 序論

## 1.1 研究背景

知識グラフ（Knowledge Graph: KG）は、実世界における人物・場所・概念などの対象（エンティティ）とそれらの関係を、「（頭エンティティ，関係，尾エンティティ）」からなるトリプル $(h, r, t)$ の集合として表現する知識基盤であり、検索エンジン、推薦システム、質問応答、生命科学など幅広い AI 分野の応用を支えてきた `[Ji2021]`。大規模言語モデル（Large Language Model: LLM）を中心とする生成 AI が広く普及した現在においても、知識グラフの重要性は一層高まっている。LLM が統計的な知識をパラメータ内部に暗黙的に保持するのに対し、知識グラフは検証・更新可能な事実知識を明示的に管理できるため、誤った回答（ハルシネーション）の抑制や外部知識に基づく推論の基盤として重要な役割を担っている `[Pan2024]`。

一方で、実世界で構築される大規模な知識グラフは、本来存在する正しい事実の多くが欠落した不完全な状態にある。この欠落を補完し、グラフ構造のデータを機械学習モデルで扱うための中核技術が、知識グラフ埋め込み（Knowledge Graph Embedding: KGE）である `[Ji2021]`。KGE は、エンティティと関係を低次元の連続ベクトル空間へ写像し、スコア関数によって未知トリプルの妥当性を評価することで、欠損したエンティティを予測する「リンク予測（知識グラフ補完）」などのタスクを実現する。たとえば、代表的な KGE モデルである TransE `[Bordes2013]` は、関係をベクトル空間上の平行移動として表現する簡潔な枠組みにより広く利用されている。

実社会の知識は絶えず更新され、知識グラフの規模も拡大し続けるため、KGE モデルには定期的な再学習やハイパーパラメータ調整に耐えうる高い学習効率が求められる。しかし、知識グラフには観測された正しい事実（正例）のみが記録されており、誤った事実（負例）は明示的に与えられない。そのため学習時には、各正例の頭エンティティまたは尾エンティティを別のエンティティに置換して負例を人工的に生成する**負例サンプリング**が不可欠となる。とりわけ自己敵対的負例サンプリング `[Sun2019]` のように、モデルのスコアが高く見分けにくい負例ほど大きな重みを与えて学習するために多数の負例を生成する手法では、生成した候補の中から学習データ内に既に存在する正しいトリプル（**既知の正しいトリプル**）と衝突した候補を除外して再生成する処理が必要となり、負例サンプリングの計算負荷は極めて大きくなる。

本研究が対象とする既存の知識グラフ埋め込みフレームワーク `muKG` `[Luo2022muKG]` の既存の CPU 実装（以下、**従来手法**）では、モデル本体の計算自体は GPU 上で実行される一方、負例候補の生成、既知の正しいトリプルとの衝突判定および再試行処理が CPU 側で逐次実行されている。このため、負例サンプリング工程が学習時間の大半を占める主要なボトルネックとなっている。

## 1.2 問題提起

CPU 側における負例サンプリングのボトルネックを解消する最も直接的なアプローチは、候補生成・衝突判定・再試行の一連の処理を GPU 上の並列テンソル演算（行列や多次元配列に対する一括並列計算）へ移行し、GPU 並列化することである。しかし、負例サンプリングは単なるデータ前処理ではなく、モデルが受け取る負例の分布や損失関数における勾配更新を直接左右する学習アルゴリズムの中核要素である。そのため、高速化を優先して実装を GPU へ移行する過程で、頭・尾エンティティの置換方針や衝突除外の規則が意図せず変化すると、学習速度は向上してもリンク予測精度が大きく低下する恐れがある。

実際、第 3 章の予備実験で詳述する通り、`muKG` の負例サンプリングを GPU 並列化する試みにおいて、「尾エンティティのみを置換する方式」や「1つの正例に対して頭側と尾側の負例を同数ずつ混在させる方式」といった速度や形式的な均等性を優先した設計では、学習時間は大幅に短縮されるものの、リンク予測精度が顕著に低下する現象が確認された。以上より、本研究が取り組むべき課題は、単に負例サンプリングを GPU へ移植して計算を速めることではなく、GPU 並列化に伴う精度低下の原因を明らかにした上で、高い学習効率とリンク予測精度を両立できる負例サンプリング手法を確立することにある。

## 1.3 研究目的と研究課題

本研究の目的は、`muKG` における知識グラフ埋め込み学習の負例サンプリング処理を対象として、従来手法と同等のリンク予測精度を維持しつつ学習を大幅に高速化できる GPU 並列型の負例サンプリング手法を設計・実装することである。この目的を達成するため、本研究では以下の3つの研究課題を設定する。

- **課題 1（GPU 並列化に伴う精度低下の把握と原因特定）**
  `muKG` の負例サンプリングを GPU 並列化する際の代表的な設計（尾エンティティのみを置換する方式や頭・尾負例を混在させる方式）におけるリンク予測精度の変化を確認し、同一規則下での CPU／GPU 比較および要因分析実験を通じて、精度低下の主要因が GPU 計算自体にあるのか、頭・尾エンティティの置換方針などのサンプリング規則にあるのかを明らかにする。
- **課題 2（予測精度を維持する GPU 負例サンプリング手法の設計と実装）**
  特定した原因に基づき、既知の正しいトリプルの厳密な除外と再試行を GPU 上で並列実行しつつ、従来手法と同等のリンク予測精度を維持できる負例サンプリング手法を設計・実装する。
- **課題 3（高速化効果と重複排除コストの定量的評価）**
  提案手法の高速化効果を、1エポック全体の学習時間、同一規則下における CPU／GPU 実行時間の比較、および定期検証を含む総学習時間の観点から定量的に評価するとともに、負例の重複排除処理の有無による予測精度と実行時間のトレードオフを明らかにする。

## 1.4 本論文の構成

本論文は以下の6章から構成される。

- **第 1 章（序論）**では、本研究の背景、問題提起、研究目的と研究課題、および本論文の構成について述べる。
- **第 2 章（基礎知識と関連研究）**では、知識グラフ、リンク予測と評価指標（MRR、Hits@k）、代表的な埋め込みモデルである TransE、および自己敵対的負例サンプリングの概要を説明した上で、学習高速化に関する関連研究を整理し、`muKG` の従来手法における負例サンプリングの計算ボトルネックを分析する。
- **第 3 章（予備実験と提案手法）**では、まず予備実験および要因分析実験（アブレーション実験）を通じて、単純な GPU 並列化で生じるリンク予測精度の低下とその主要因（同一正例内での頭・尾負例の混在）を明らかにする。その上で、各正例に対して頭エンティティまたは尾エンティティの一方のみをランダムに選んで同一方向の負例を一括生成し、既知の正しいトリプルの厳密な除外と再試行を GPU 上で並列実行する提案手法の設計と実装を詳述する。
- **第 4 章（性能評価）**では、統一した実験環境と評価条件の下で、提案手法と従来手法および比較対象手法の対照実験を行い、リンク予測精度、1エポック全体の学習時間、同一規則下での CPU／GPU 比較、総学習時間、ならびに重複排除の有無によるトレードオフを定量的に評価する。
- **第 5 章（考察）**では、損失関数における重み分布の分析を通じて頭・尾混在による精度低下の要因を考察するとともに、関連研究との位置づけの整理、および本研究の適用範囲と実験設計上の制約（妥当性への脅威）について議論する。
- **第 6 章（結論と今後の課題）**では、第 1.3 節で設定した各研究課題に対する結論をまとめ、他の埋め込みモデルやより大規模な知識グラフへの拡張、および負例サンプリング高速化後に新たなボトルネックとなる検証処理の最適化といった今後の課題を述べる。

---

# Part 2: English Version (Abstract & Chapter 1: Introduction)

## Working Title
**Design and Accuracy--Efficiency Trade-off Evaluation of GPU-Parallel Negative Sampling for Accelerating Knowledge Graph Embedding Training**
*--- A Factor Analysis and Comparative Study on TransE Training in muKG ---*

---

## Abstract

Knowledge Graph Embedding (KGE) is essential for completing incomplete Knowledge Graphs (KGs) and supporting external factual knowledge in modern AI systems. However, KGE training with self-adversarial negative sampling ($k = 150$ negative examples per positive example) incurs heavy overhead from candidate generation, collision filtering against known true triples, and retry loops. In the existing CPU implementation of `muKG` (the **conventional method**), TransE training on FB15k-237 (batch size 5,000) spends 414.730 ms per full batch on negative-example generation out of 465.882 ms total step time (25.242 s per epoch), making negative sampling the dominant training bottleneck.

While GPU parallelization of negative sampling can markedly accelerate training, naive speed-first designs caused severe drops in link prediction accuracy: an initial tail-only GPU prototype (**C1**) degraded head-entity prediction, and a mixed-direction design (fixed 75 head + 75 tail negative examples per positive example with strict filtering) sped up per-epoch training by $\sim$8.45$\times$ while dropping test MRR to 0.9226 of the conventional method ($\sim$**7.74% loss**)—a drop replicated on the rule-matched CPU implementation. Through an ablation study (3 paired seeds) decoupling head/tail replacement policy from within-row deduplication, we identify mixed head/tail negative examples within the same positive example—not GPU execution—as the primary cause of accuracy loss. We then design a single-direction GPU-parallel method (**M10**, randomly selecting head or tail per positive example to generate 150 same-direction negative examples in parallel with duplicates allowed and strict filtering), its deduplicated counterpart (**M11**), and a six-path comparative evaluation framework.

Across 204 independent evaluation jobs (12 paired random seeds) for TransE with self-adversarial loss on FB15k-237 and a single RTX 3070, **M10** attains a paired test MRR geometric mean ratio of **0.9987** relative to the conventional method, effectively eliminating the $\sim$7.74% degradation, while switching from mixed to single-direction rows on the identical GPU path improves test MRR by $\sim$**+8.86%** (1.0886). In efficiency, **M10** achieves **8.44$\times$** per-epoch speedup over the conventional method (25.242 s $\rightarrow$ 2.992 s) and **3.55$\times$** matched-rule GPU-over-CPU execution speedup, compressing full-batch sampling from 414.730 ms to 7.074 ms. Enforcing within-row deduplication (**M11**) adds **+21.98%** epoch runtime without establishing clear additional accuracy gain (test MRR ratio 1.0016 over M10), confirming **M10** as the stronger practical trade-off. Total training time including periodic validation also drops **4.86$\times$** (8.070 h $\rightarrow$ 1.659 h), revealing fixed-frequency validation ($\sim$**46.2%** of M10 total training time) as the next system bottleneck. Weight-distribution analysis on trained models further shows that head negative examples in mixed rows absorb $\sim$60%–61% of self-adversarial softmax weight despite equal 50/50 counts, providing a clue consistent with the observed tail-prediction drop. Overall, these findings demonstrate that the head/tail replacement policy is as critical as execution hardware when parallelizing KGE negative sampling on GPUs.

**Keywords**: Knowledge Graph Embedding, Negative Sampling, GPU Parallelization, Replacement Policy, Accuracy--Efficiency Trade-off

---

# Chapter 1: Introduction

## 1.1 Background

A Knowledge Graph (KG) is a structured knowledge base that represents real-world objects (entities) and their relationships as a collection of triples $(h, r, t)$ consisting of a head entity, a relation, and a tail entity `[Ji2021]`. KGs have long supported diverse AI applications, including search engines, recommender systems, question answering, and life sciences. Even as generative AI centered on Large Language Models (LLMs) has become widespread, the importance of KGs has grown: whereas LLMs store statistical knowledge implicitly in model parameters, KGs explicitly manage verifiable and updatable factual knowledge, serving as an essential foundation for external-knowledge reasoning and mitigating hallucinations `[Pan2024]`.

However, large-scale real-world KGs are inherently incomplete, missing many valid facts. To complete such missing links and connect graph-structured data with machine learning models, Knowledge Graph Embedding (KGE) has been widely studied `[Ji2021]`. KGE maps entities and relations into low-dimensional continuous vector spaces and scores candidate triples to perform tasks such as link prediction (knowledge graph completion). For example, TransE `[Bordes2013]`, a representative KGE model, represents relations as translations in vector space and is widely used for its simplicity and effectiveness.

Because real-world knowledge continuously evolves and KGs keep growing, KGE models require high training efficiency to support periodic retraining and hyperparameter tuning. However, KGs record only observed positive examples and do not explicitly provide negative examples. Consequently, training relies on **negative sampling**, which artificially constructs negative examples by replacing either the head entity or the tail entity of each positive example. In particular, self-adversarial negative sampling `[Sun2019]` assigns larger weights to harder negative examples with higher model scores and requires generating many negative examples per positive example. When candidate filtering and retry loops are further applied to exclude candidates that collide with **known true triples** already present in the training data, negative sampling incurs substantial computational overhead.

This thesis focuses on the existing KGE framework `muKG` `[Luo2022muKG]`. In the existing CPU implementation of `muKG` (hereafter referred to as the **conventional method**), model computation executes on the GPU, whereas negative-candidate generation, collision checks against known true triples, and retry loops are executed sequentially on the CPU. As a result, negative sampling accounts for the majority of training time and constitutes the primary performance bottleneck.

## 1.2 Problem Statement

The most direct approach to eliminating the CPU negative-sampling bottleneck is to migrate candidate generation, collision checks, and retry loops onto the GPU using parallel tensor operations (batch parallel computation over matrices and multi-dimensional arrays), achieving GPU parallelization. However, negative sampling is not a mere data preprocessing step; it directly shapes the distribution of negative examples and the gradient updates in the loss function. If the head/tail replacement policy or collision-filtering rules change unintentionally during GPU parallelization in pursuit of speed, link prediction accuracy can degrade substantially even as training speed increases.

Indeed, as detailed in the preliminary experiments in Chapter 3, attempts to parallelize `muKG` negative sampling on the GPU using designs that prioritize speed or superficial balance—such as replacing only tail entities or mixing equal numbers of head and tail negative examples within each positive example—significantly shorten training time but cause noticeable drops in link prediction accuracy. Therefore, the central challenge of this thesis is not merely porting negative sampling to the GPU for faster computation, but identifying the cause of accuracy degradation induced by GPU parallelization and establishing a GPU-parallel negative sampling method that achieves both high training efficiency and high link prediction accuracy.

## 1.3 Research Objective and Research Questions

The objective of this thesis is to design and implement a GPU-parallel negative sampling method for KGE training in `muKG` that significantly accelerates training while maintaining link prediction accuracy comparable to the conventional method. To achieve this objective, this thesis addresses three research questions:

- **Question 1 (Identifying accuracy degradation and its root cause under GPU parallelization)**:
  Investigate how link prediction accuracy changes under representative GPU-parallel designs for `muKG` negative sampling (such as tail-only replacement or mixed head/tail replacement), and clarify through matched-rule CPU/GPU comparisons and ablation experiments whether the primary cause of degradation lies in GPU execution itself or in sampling rules such as the head/tail replacement policy.
- **Question 2 (Designing and implementing an accuracy-preserving GPU negative sampling method)**:
  Based on the identified cause, design and implement a GPU-parallel negative sampling method that executes strict filtering against known true triples and parallel retries on the GPU while preserving link prediction accuracy comparable to the conventional method.
- **Question 3 (Quantitatively evaluating speedup and the deduplication trade-off)**:
  Quantitatively evaluate the speedup of the proposed method in terms of per-epoch training time, matched-rule CPU/GPU execution time, and total training time including periodic validation, while clarifying the accuracy--runtime trade-off of negative-example deduplication.

## 1.4 Thesis Organization

This thesis consists of six chapters:

- **Chapter 1 (Introduction)** presents the research background, problem statement, research objective and questions, and thesis organization.
- **Chapter 2 (Preliminaries and Related Work)** introduces knowledge graphs, link prediction and evaluation metrics (MRR and Hits@k), TransE, and self-adversarial negative sampling, reviews related work on accelerating KGE training, and analyzes the negative-sampling bottleneck in the conventional `muKG` method.
- **Chapter 3 (Preliminary Experiments and Proposed Method)** first demonstrates via preliminary and ablation experiments how naive GPU parallelization degrades link prediction accuracy and identifies mixing head and tail negative examples within the same positive example as the primary factor. It then details the design and implementation of the proposed GPU-parallel negative sampling method, which randomly selects either the head or tail entity per positive example to generate same-direction negative examples in parallel while performing strict filtering against known true triples and retries on the GPU.
- **Chapter 4 (Performance Evaluation)** evaluates the proposed method against the conventional and comparison methods under unified experimental conditions in terms of link prediction accuracy, per-epoch training time, matched-rule CPU/GPU execution time, total training time, and the trade-off of deduplication.
- **Chapter 5 (Discussion)** examines the mechanism behind accuracy degradation under mixed head/tail examples through loss-weight distribution analysis, clarifies positioning against related work, and discusses applicability boundaries and threats to validity.
- **Chapter 6 (Conclusion and Future Work)** summarizes the conclusions for each research question in Section 1.3 and outlines future directions, including extension to other KGE models and larger knowledge graphs, as well as optimizing the validation bottleneck that emerges after accelerating negative sampling.
