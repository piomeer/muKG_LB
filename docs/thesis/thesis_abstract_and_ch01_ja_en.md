# 修士論文草稿（概要・第1章）／ Master's Thesis Draft (Abstract & Chapter 1) [v9]

> **Document Scope**: Standalone review manuscript containing the **Title**, **Abstract (JA & EN)**, and **Chapter 1: Introduction (JA & EN)**, 1-to-1 synchronized with `overleaf/chapters/ch01_ja.tex` and `overleaf/chapters/ch01_en.tex`.
> **Version**: v9 (2026-12-13 — Rebuilt Chapter 1 logical continuity per advisor feedback: removed specific naive GPU designs and unintroduced concepts, aligned Section 1.2 proposed-method paragraph to preserve accuracy-critical single-side rule while batching multiple positives on GPU).
> **Parallel Chinese Reference**: [`thesis_abstract_and_ch01_zh.md`](thesis_abstract_and_ch01_zh.md)
> **Revision Plan & Review Supplement**: [`revision_plan_and_story_v3_zh.md`](revision_plan_and_story_v3_zh.md)

---

# Part 1: 日本語版（概要・第 1 章 緒言）

## 論文題目（仮題）
**知識グラフ埋め込み学習の高速化に向けた GPU 並列負例サンプリングの設計と精度・効率トレードオフの評価**
*— µKG における TransE 学習を対象とした要因分析と比較評価 —*

---

## 概要

知識グラフ埋め込み（KGE）は，不完全な知識グラフ（KG）のリンク予測や，現代の AI システムにおける外部知識活用を支える中核技術である．しかし，多数の負例を用いる自己敵対的負例サンプリング（正例 1 件あたり $K=150$ 件）を用いた KGE 学習では，負例候補の生成・訓練データ内の正例との衝突除外・再試行に伴う計算負荷が極めて大きい．比較対象となる µKG の既存の CPU 負例生成アルゴリズムを同期実行した基準実装（従来手法）では，FB15k-237 上の TransE 学習（バッチサイズ 5,000）において 1 フルバッチあたり 414.730 ms（ステップ全体 465.882 ms，1 エポック 25.242 秒）が負例生成に費やされており，学習全体の主要ボトルネックとなっている．

この CPU 側のボトルネックを解消するには負例サンプリングの GPU 並列化が有効であるが，逐次再試行を含む従来手法の処理手順はそのままでは GPU 上で一括並列実行するのに適さず，処理手順の再設計に伴いサンプリング規則が変化しうる．そこで本研究では，まず実行環境（CPU から GPU）の変更とサンプリング規則の変更がリンク予測精度に与える影響を切り分ける予備実験として，頭尾の件数を均等（各正例に頭 75 件＋尾 75 件）かつ方向分岐のない規則を CPU・GPU の双方に実装して比較した．その結果，GPU 化により 1 エポックの学習は約 8.45 倍高速化された一方，テストデータに対する MRR が従来手法比 0.9226（約 **7.74% 低下**）となり，同一規則の CPU 実装でも同等の低下が生じた．さらに，頭・尾エンティティの置換方針と同一正例内の重複排除を分離する要因分析実験（アブレーション実験，3 組のペアシード）を実施し，精度低下の主因は GPU 計算ではなく**同一正例内での頭・尾負例の混在**にあることを明らかにした．この分析に基づき，各正例について頭側または尾側の一方のみを選び同方向 150 件を一括生成する性質（従来手法で再試行が生じない場合と同じ置換側の扱い）を保ちつつ，候補生成・訓練データ内の正例に対する厳密な衝突除外・再試行を GPU 上で一括並列実行する提案手法（重複許容型）と，重複排除を加えた比較手法を設計・実装した．

FB15k-237 上の自己敵対的損失を用いる TransE 学習および単一 RTX 3070 環境で計 204 回の独立した学習・評価実行（12 組のペアランダムシード）を実施した結果，提案手法は従来手法に対するテスト MRR ペア幾何平均比 **0.9987** を達成し，頭尾混在規則で見られた約 7.74% の精度低下をほぼ完全に解消した（同一 GPU 経路上で混在規則から単方向へ切り替えるのみでテスト MRR が約 **+8.86%** 改善）．速度面では，1 エポック全体の学習で従来手法比 **8.44 倍**（25.242 秒 → 2.992 秒），同一サンプリング規則下の GPU／CPU 比較で **3.55 倍**の高速化を実現し，フルバッチ負例生成を 414.730 ms から 7.074 ms へ圧縮した．一方，重複排除を加えた手法は 1 エポックあたり **+21.98%** の時間増に対して明確な追加精度利得が認められず（提案手法比テスト MRR 1.0016），重複許容型の提案手法が優れた実用トレードオフを示した．さらに，定期検証を含む総学習時間も **4.86 倍**（8.070 時間 → 1.659 時間）短縮され，負例サンプリング高速化後は固定頻度の検証処理（総学習時間の約 **46.2%**）が次期ボトルネックとなることも明らかになった．学習済みモデルを用いた重み分布の分析では，頭尾混在行において件数が 50/50 でも頭負例が自己敵対的 softmax 重みの約 60%–61% を占有する現象が観測され，尾側予測の低下と整合する手掛かりを得た．以上の結果は，KGE の負例サンプリングの GPU 並列化において，計算の並列化だけでなく精度を左右する頭・尾エンティティの置換方針を保つ設計が不可欠であることを示している．
---

# 第 1 章 緒言

## 1.1 本論文の背景

知識グラフ（Knowledge Graph: KG）は，実世界における人物・場所・概念などの対象（エンティティ）とそれらの関係を，「（頭エンティティ，関係，尾エンティティ）」からなるトリプル $(h, r, t)$ の集合として表現する知識基盤であり，検索エンジン，推薦システム，質問応答，生命科学など幅広い AI 分野の応用を支えてきた `[Ji2021]`．生成 AI が広く普及した現在においても，知識グラフは生成 AI モデルの外部から検証・更新可能な事実知識を供給・管理できる知識基盤として重要な役割を担っている `[Pan2024]`．

一方で，実世界で構築される大規模な知識グラフは，本来存在する正しい事実の多くが欠落した不完全な状態にある．この欠落を補完し，グラフ構造のデータを機械学習で扱うための中核技術が，知識グラフ埋め込み（Knowledge Graph Embedding: KGE）である `[Ji2021]`．KGE とは，知識グラフを構成するエンティティと関係を低次元の連続ベクトルとして表現する手法であり，そのベクトル表現を学習する機械学習モデルを KGE モデルと呼ぶ．KGE モデルは，学習したベクトル間の計算によってトリプルの正しさの度合い（予測スコア）を数値化でき，これにより欠損したエンティティを予測する「リンク予測（知識グラフ補完）」などのタスクに利用される．

KGE モデルは，正しい事実（正例）と誤ったトリプルを予測スコアによって明確に区別できるようモデルのパラメータを更新することで学習される．しかし，知識グラフには観測された正例のみが記録されており，誤ったトリプル（負例）は明示的に与えられない．そのため学習時には，正例の頭エンティティまたは尾エンティティを別のエンティティに置換して負例を人工的に生成する．これを負例サンプリングと呼ぶ．置換によって生成した候補は，偶然にも学習データ内に既に存在する正例と一致（衝突）する場合があるため，衝突した候補を除外して負例を生成し直す処理（以下，再試行）も必要となる．このように負例サンプリングでは，頭側と尾側のどちらを置換するか，衝突した候補をどう扱うかといった生成の規則（以下，サンプリング規則）によって，KGE モデルが学習に用いる負例が決まる．したがって，サンプリング規則が変わると，学習される KGE モデルのリンク予測精度も変わりうる．

さらに，高いリンク予測精度を得るためには，正例 1 件あたり多数の負例を生成する手法が広く用いられる．例えば自己敵対的負例サンプリング `[Sun2019]` では，正例 1 件に対して多数の負例を生成した上で，予測スコアから見て正例と区別しにくい負例ほど学習時の重みを大きくしてパラメータを更新する．このように生成する負例数が増えるほど，候補の生成，学習データ内の正例との衝突判定および再試行に要する計算負荷は大きくなる．一方で，実社会の知識は絶えず更新され，知識グラフの規模も拡大し続けるため，KGE モデルには繰り返し再学習できる高い学習効率が求められる．

本研究が対象とする，KGE モデルの学習・評価を行うオープンソースのライブラリである µKG `[Luo2022muKG]` では，予測スコアの計算やパラメータ更新といったモデル本体の計算は GPU 上で実行される一方，負例候補の生成，学習データ内の正例との衝突判定および再試行は CPU 側で逐次実行される．第 2 章で詳述する通り，この既存の CPU 負例サンプリングアルゴリズムに基づく処理工程（以下，従来手法）は，1 エポック（学習データ全体を 1 周する学習）あたりの学習時間において大きな計算負荷を占める主要なボトルネックとなりやすい．

この CPU 側のボトルネックを解消する最も直接的な方法は，負例サンプリングの処理を GPU 上で並列に実行することである．しかし，従来手法は正例を 1 件ずつ順に処理し，衝突して不足した分だけ再試行するため，正例ごとに再試行の回数や処理の流れが異なる．GPU は多数のデータに対して同じ計算を一括で並列実行することを得意とするため，従来手法の処理手順のままでは，複数の正例を GPU 上でまとめて処理するのに適さない．したがって GPU 化にあたっては処理手順を設計し直す必要があり，その過程でサンプリング規則が従来手法と異なるものになりうる．前述の通りサンプリング規則はリンク予測精度に影響するため，GPU 化によって学習が速くなっても，リンク予測精度が低下する恐れがある．さらに，GPU 化では実行環境（CPU から GPU）とサンプリング規則が同時に変わるため，精度が変化した場合に，その原因がどちらにあるのかを区別できない．このため，負例サンプリングを GPU 化する上では，実行環境の変更とサンプリング規則の変更を切り分けてリンク予測精度への影響を明らかにした上で，精度を維持しつつ高速化できる処理手順を設計する必要がある．

## 1.2 本論文の目的

本研究の目的は，µKG における知識グラフ埋め込み学習の負例サンプリング処理を対象として，従来手法と同等のリンク予測精度を維持しつつ学習を大幅に高速化できる GPU 並列型の負例サンプリング手法を設計・実装することである．この目的を達成するため，本研究では以下の2つの研究課題を設定する．

- 課題 1：（GPU 並列化におけるサンプリング規則の変更が精度に与える影響の解明）µKG の負例サンプリングを GPU 並列化する際にサンプリング規則を変更した場合，リンク予測精度がどのように変化し，その主要因が実行環境（CPU から GPU）の変更にあるのか，それともサンプリング規則のどの要素にあるのかを，同一規則下での CPU／GPU 比較およびサンプリング規則の要素を個別に変えた比較実験（要因分析実験）を通じて明らかにする．
- 課題 2：（精度維持と高速化を両立する GPU 負例サンプリング手法の設計と実装）課題 1 の分析に基づき，従来手法と同等のリンク予測精度を維持しつつ学習時間を大幅に短縮できる GPU 並列型の負例サンプリング手法を設計・実装し，リンク予測精度ならびに 1 エポックあたりの学習時間および学習開始から終了までの総学習時間によって定量的に評価する．

本研究で提案する手法は，課題 1 の分析によってリンク予測精度への影響が確認されたサンプリング規則の要素を従来手法と同じ性質のまま保ち，それ以外の処理手順を GPU 上で複数の正例に対して一括して実行できる形に設計し直したものである．具体的には，各正例について頭側または尾側のいずれか一方を選び，その正例の負例はすべて同じ側の置換で生成する．この置換側の扱いは，従来手法において再試行が生じない場合の生成の仕方（第 2 章で詳述）と同じ性質を保つものである．一方，候補の生成，衝突判定および再試行は，正例を 1 件ずつ処理するのではなく，複数の正例について GPU 上で同時に実行する（設計の詳細および従来手法との差異は第 3 章で述べる）．

## 1.3 本論文の構成

本論文の構成は以下の通りである．

第 1 章では，緒言として本論文の背景，目的，および構成について述べた．

第 2 章では，知識グラフ埋め込み学習と負例サンプリング手法として，知識グラフ，リンク予測と評価指標，および負例サンプリングの基礎を説明した上で，関連研究との位置づけを整理し，µKG の従来手法における計算ボトルネックを分析する．

第 3 章では，予備実験および要因分析実験を通じて GPU 並列化におけるサンプリング規則の変更がリンク予測精度に与える影響を分析し，提案手法の設計と実装を詳述する．

第 4 章では，統一した実験条件の下で提案手法と従来手法および他の GPU 化設計を比較評価し，リンク予測精度，1 エポックあたりの学習時間および総学習時間，ならびに各設計要素が精度と計算時間に与える影響を定量的に検証する．

第 5 章では，学習時の負例に対する重み付けの分析を通じてサンプリング規則の違いが精度に影響する仕組みを考察するとともに，関連研究との比較および本研究の適用範囲や実験条件上の制約について議論する．

第 6 章では，第 1.2 節で設定した研究課題に対する結論をまとめ，他モデルや大規模データへの拡張などの今後の課題を述べる．
---

# Part 2: English Version (Abstract & Chapter 1: Introduction)

## Working Title
**Design and Accuracy--Efficiency Trade-off Evaluation of GPU-Parallel Negative Sampling for Accelerating Knowledge Graph Embedding Training**
*--- A Factor Analysis and Comparative Study on TransE Training in µKG ---*

---

## Abstract

Knowledge Graph Embedding (KGE) is essential for completing incomplete Knowledge Graphs (KGs) and supporting external factual knowledge in modern AI systems. However, KGE training with self-adversarial negative sampling ($K = 150$ negative examples per positive example) incurs heavy overhead from candidate generation, collision filtering against positive examples in the training data, and retry loops. In a synchronous reference implementation of the existing CPU negative-sampling algorithm of µKG (the conventional method), TransE training on FB15k-237 (batch size 5,000) spends 414.730 ms per full batch on negative-example generation out of 465.882 ms total step time (25.242 s/epoch), making negative sampling the dominant training bottleneck.

Although GPU parallelization is an effective way to eliminate this CPU bottleneck, the sequential per-positive retry procedure of the conventional method is not suited for bulk parallel execution on a GPU as-is, and redesigning the procedure may alter the sampling rules. To separate the effects of changing the execution environment (CPU to GPU) and altering the sampling rules on link prediction accuracy, we first conducted a preliminary comparison implementing a branch-free rule with equal head and tail counts (75 head + 75 tail negative examples per positive example) identically on both CPU and GPU. While GPU execution accelerated per-epoch training by ~8.45x, test MRR dropped to 0.9226 of the conventional method (~**7.74% loss**), and an equivalent drop occurred on the rule-matched CPU implementation. Through an ablation study (3 paired seeds) decoupling head/tail replacement policy from within-positive deduplication, we identified **mixed head/tail negative examples within the same positive example**—not GPU computation—as the primary cause of accuracy degradation. Based on this analysis, we designed and implemented a GPU-parallel proposed method (allowing duplicates) that preserves the single-side generation property for each positive example (randomly selecting head or tail to generate 150 same-direction negative examples, matching the conventional method's behavior when no retries occur) while executing candidate generation, strict collision filtering against positive examples in the training data, and retries in bulk on the GPU, together with a deduplicated variant for comparison.

Across 204 independent training and evaluation runs (12 paired random seeds) for TransE with self-adversarial loss on FB15k-237 and a single RTX 3070, the proposed method attains a paired test MRR geometric mean ratio of **0.9987** relative to the conventional method, effectively eliminating the ~7.74% degradation, while switching from the mixed rule to single-direction generation on the identical GPU path improves test MRR by ~**+8.86%** (1.0886). In efficiency, the proposed method achieves **8.44x** per-epoch speedup over the conventional method (25.242 s -> 2.992 s) and **3.55x** matched-rule GPU-over-CPU execution speedup, compressing full-batch sampling from 414.730 ms to 7.074 ms. Enforcing within-positive deduplication adds **+21.98%** epoch runtime without establishing clear additional accuracy gain (test MRR ratio 1.0016 over the duplicates-allowed proposed method), confirming the duplicates-allowed proposed method as the stronger practical trade-off. Total training time including periodic validation also drops **4.86x** (8.070 h -> 1.659 h), revealing fixed-frequency validation (~**46.2%** of total training time) as the next system bottleneck. Weight-distribution analysis on trained models further shows that head negative examples in mixed rows absorb ~60%–61% of self-adversarial softmax weight despite equal 50/50 counts, providing a clue consistent with the observed tail-prediction drop. Overall, these findings demonstrate that preserving accuracy-critical head/tail replacement properties is as essential as GPU parallelization itself when accelerating KGE negative sampling.
---

# Chapter 1: Introduction

## 1.1 Background of This Thesis

A Knowledge Graph (KG) is a structured knowledge base that represents real-world objects (entities) and their relationships as a collection of triples $(h, r, t)$ consisting of a head entity, a relation, and a tail entity `[Ji2021]`. KGs have long supported diverse AI applications, including search engines, recommender systems, question answering, and life sciences. Even as generative AI has become widespread, KGs continue to play an essential role as a knowledge foundation that can supply and manage verifiable and updatable factual knowledge externally to generative AI models `[Pan2024]`.

However, large-scale real-world KGs are inherently incomplete, missing many valid facts. To complete such missing links and handle graph-structured data in machine learning, Knowledge Graph Embedding (KGE) has been widely studied `[Ji2021]`. KGE is a method that represents entities and relations in a KG as low-dimensional continuous vectors, and a machine learning model that learns these vector representations is called a KGE model. A KGE model quantifies the plausibility of each triple (prediction score) through operations between learned vectors, enabling tasks such as link prediction (knowledge graph completion) for predicting missing entities.

A KGE model is trained by updating its parameters so that valid facts (positive examples) and false triples are clearly separated by their prediction scores. However, KGs record only observed positive examples and do not explicitly provide false triples (negative examples). Consequently, training relies on negative sampling, which replaces either the head entity or the tail entity of each positive example with another entity to artificially construct negative examples. Because generated negative candidates may happen to collide with positive examples already present in the training data, colliding candidates must be filtered out and negative examples must be regenerated (hereafter referred to as retries). Thus, in negative sampling, the generation rules (hereafter referred to as sampling rules)—such as whether the head side or tail side is replaced and how colliding candidates are handled—determine the negative examples used by the KGE model for training. Therefore, altering sampling rules can change the link prediction accuracy of the trained KGE model.

Furthermore, to achieve high link prediction accuracy, methods that generate a large number of negative examples per positive example are widely used. For example, in self-adversarial negative sampling `[Sun2019]`, a large number of negative examples are generated for each positive example, and negative examples that are harder to distinguish from positive examples according to their prediction scores are assigned larger training weights when updating parameters. As the number of generated negative examples increases, the computational overhead of candidate generation, collision checking against positive examples in the training data, and retries becomes large. Meanwhile, because real-world knowledge continuously evolves and KGs keep growing, KGE models require high training efficiency so that they can be retrained repeatedly.

In µKG `[Luo2022muKG]`, an open-source library for training and evaluating KGE models targeted in this thesis, model computation such as prediction-score calculation and parameter updates executes on the GPU, whereas negative-candidate generation, collision checks against positive examples in the training data, and retry processing are executed sequentially on the CPU. As detailed in Chapter 2, this existing CPU negative-sampling procedure (hereafter referred to as the conventional method) readily becomes a major computational bottleneck in per-epoch training time (one complete pass through the training data).

The most direct approach to eliminating this CPU-side bottleneck is to execute negative sampling in parallel on the GPU. However, the conventional method processes positive examples one by one and retries only the shortfall caused by collisions, so the number of retries and the processing flow differ for each positive example. Because GPUs excel at executing the same computation in bulk across many data items in parallel, the processing procedure of the conventional method is not suited for handling multiple positive examples together on the GPU as-is. Therefore, GPU parallelization requires redesigning the processing procedure, during which the sampling rules may diverge from those of the conventional method. As noted above, sampling rules affect link prediction accuracy, so even if GPU parallelization speeds up training, link prediction accuracy may degrade. Moreover, because GPU parallelization simultaneously changes both the execution environment (from CPU to GPU) and the sampling rules, when accuracy changes it is impossible to distinguish which factor caused it. Hence, in parallelizing negative sampling on the GPU, it is necessary to separate the effects of changing the execution environment and changing the sampling rules on link prediction accuracy, and then design a processing procedure that accelerates training while preserving accuracy.

## 1.2 Objective of This Thesis

The objective of this thesis is to design and implement a GPU-parallel negative sampling method for KGE training in µKG that significantly accelerates training while maintaining link prediction accuracy comparable to the conventional method. To achieve this objective, this thesis addresses two research questions:

- **Question 1 (Clarifying the impact of altering sampling rules under GPU parallelization on accuracy)**:
  Clarify how link prediction accuracy changes when sampling rules are altered during GPU parallelization of µKG negative sampling, and determine through matched-rule CPU/GPU comparisons and ablation experiments that vary individual sampling-rule components whether the primary factor lies in changing the execution environment (from CPU to GPU) or in a specific component of the sampling rules.
- **Question 2 (Designing and implementing an accuracy-preserving and fast GPU negative sampling method)**:
  Based on the analysis of Question 1, design and implement a GPU-parallel negative sampling method that substantially reduces training time while maintaining link prediction accuracy comparable to the conventional method, and evaluate it quantitatively in terms of link prediction accuracy as well as per-epoch training time and total training time from the start to the end of training.

The method proposed in this thesis preserves the sampling-rule components confirmed by the analysis of Question 1 to affect link prediction accuracy with the same properties as the conventional method, while redesigning the remaining processing steps so that they can be executed in bulk across multiple positive examples on the GPU. Specifically, for each positive example, either the head side or the tail side is selected, and all negative examples for that positive example are generated by replacing only that selected side. This treatment of the replacement side preserves the same property as the generation behavior of the conventional method when no retries occur (detailed in Chapter 2). Meanwhile, candidate generation, collision checking, and retries are executed simultaneously across multiple positive examples on the GPU rather than processing positive examples one by one (design details and differences from the conventional method are described in Chapter 3).

## 1.3 Organization of This Thesis

The remainder of this thesis is organized as follows.

Chapter 1 presents the background, objective, and organization of this thesis.

Chapter 2 covers Knowledge Graph Embedding training and negative sampling methods: it defines knowledge graphs, link prediction and evaluation metrics, and negative sampling fundamentals, positions this work relative to related studies, and analyzes the computational bottleneck in the conventional µKG method.

Chapter 3 analyzes how altering sampling rules during GPU parallelization affects link prediction accuracy via preliminary and ablation experiments, and details the design and implementation of the proposed method.

Chapter 4 evaluates the proposed method against the conventional method and other GPU parallelization designs under unified experimental conditions, quantitatively assessing link prediction accuracy, per-epoch training time, total training time, and how each design element affects accuracy and runtime.

Chapter 5 examines how differences in sampling rules affect accuracy through an analysis of training weights assigned to negative examples, compares the findings with related work, and discusses the applicability scope and experimental-condition constraints of this study.

Chapter 6 summarizes the conclusions for the research questions set in Section 1.2 and outlines future directions such as extension to other models and larger datasets.
