# 修士論文草稿（要旨・第1章）／ Master's Thesis Draft (Abstract & Chapter 1)

> **Document Scope**: Standalone review manuscript containing the **Title**, **Abstract (JA & EN)**, and **Chapter 1: Introduction (JA & EN)**.
> **Version**: v1 (2026-12-03)
> **Parallel Chinese Reference**: [`thesis_abstract_and_ch01_zh.md`](thesis_abstract_and_ch01_zh.md)
> **Aligned Outline**: [`thesis_outline_ja_en.md`](thesis_outline_ja_en.md)

---

# Part 1: 日本語版（要旨・第1章 序論）

## 論文題目（仮題）
**知識グラフ埋め込み学習の高速化に向けた GPU 負サンプリングの方向組織化と品質・効率トレードオフの実証研究**
*— muKG における TransE 学習を対象とした段階的設計と統制実験 —*

---

## 要旨

知識グラフ埋め込み（KGE）は、不完全な知識グラフ（KG）のリンク予測や現代 AI における外部知識基盤の構築を支える中核技術である。しかし、開世界仮定の下で自己敵対的負サンプリング（$k=150$）を用いる学習では、候補生成・真トリプル除外・再試行の計算負荷が極めて大きい。対象フレームワーク `muKG` の従来 CPU 実装（経路 **A**）では、FB15k-237 上の TransE 学習（バッチサイズ 5,000）において 1 フルバッチあたり `414.730 ms`（ステップ全体 `465.882 ms`、1 エポック `25.242 秒`）が負サンプル生成に費やされ、学習全体の支配的ボトルネックとなっている。

負サンプリングの GPU テンソル化は大幅な高速化をもたらす一方、速度優先の単純移行は深刻な品質劣化を招いた。初期の尾置換のみ試作（**C1**）は頭予測精度を損ない、頭尾を均等配分して厳格フィルタを導入した第 2 世代設計（行内 75 頭＋75 尾混合、旧 A/B/C）でも、完全エポックを約 `8.45 倍` 高速化した反面、公式テスト MRR が経路 **A** 比 `0.9226`（約 **`7.74%` 低下**）となり、同一新規則の CPU 経路でも同様に低下した。そこで方向組織化と行内重複排除を直交分離する 2×2 機構実験（3 シード）を行った結果、劣化の主因が GPU 実行ではなく**行内の頭尾混合**にあることを特定した。これに基づき、正トリプル提示ごとに頭または尾の一端をランダム選択し、同方向 150 件を重複許容・厳格除外で一括生成する **M10-GPU**、および行内一意制約を加えた **M11-GPU** と 6 経路統制評価枠組みを設計した。

FB15k-237・TransE（250 次元 L1・`logistic_adv`）・RTX 3070 上の 204/204 独立タスク確認実験（12 ペアシード）の結果、**M10-GPU** は経路 **A** 比で公式テスト MRR ペア幾何平均 `0.9987`（95% CI `[0.9958, 1.0017]`）を達成して約 7.74% の劣化をほぼ解消し、同一 GPU 経路上の方向介入（**M10-GPU / M00**）でも `1.0886`（約 `+8.86%`）の改善を確認した。速度面では完全エポック全体で **`8.44 倍`**（`8.4368×`, `25.242 s → 2.992 s`）、同一規則 GPU/CPU 経路で **`3.55 倍`**（`3.5532×`）高速化し、フルバッチ負サンプル生成を `414.730 ms → 7.074 ms` へ圧縮した。一方、重複排除版 **M11-GPU** は毎輪 **`+21.98%`** の時間増に対し追加品質利得が不確定（`1.0016`, CI 跨 1）であり、**M10** が優れた実用トレードオフを示した。検証込み壁時計時間は **`4.86 倍`**（`8.070 h → 1.659 h`）短縮され、固定頻度検証（約 **`46.2%`**）が次期ボトルネックとなることも判明した。また固定パラメータ観測では M00 の頭負サンプルが自己敵対的 softmax 重みの約 `60%–61%` を占める局所的手掛かりを得た。本研究の結論は所測条件内の統制実証に限定し、新規アルゴリズムの発明は主張しない。

**キーワード**：知識グラフ埋め込み，負サンプリング，GPU 高速化，方向組織化，品質・効率トレードオフ

---

# 第1章 序論

## 1.1 研究背景

知識グラフ（Knowledge Graph: KG）は、実世界のエンティティとそれらの関係を「（頭エンティティ，関係，尾エンティティ）」から成る構造化トリプル $(h, r, t)$ の集合として表現する知識基盤であり、検索エンジン、推薦システム、質問応答、創薬・生命科学、産業知識管理など幅広い人工知能（AI）応用を支えてきた `[Ji2021]`。大規模言語モデル（Large Language Model: LLM）を中心とする生成 AI が急速に普及した現在においても、KG の重要性は低下するどころか一層高まっている。LLM が暗黙的なパラメータ内部に統計的知識を保持するのに対し、KG は検証可能・更新可能・解釈可能な事実知識を明示的に管理できるため、知識強化推論、GraphRAG、事実検証、ハルシネーション抑制を支える外部事実基盤として不可欠な役割を担っている `[Pan2024]`。

一方で、実世界で構築される大規模 KG は本質的に疎であり、多くの妥当な事実が欠落した不完全な状態にある。この欠落を補完し、離散的な記号グラフを機械学習・深層学習モデルと接続するための中核技術が知識グラフ埋め込み（Knowledge Graph Embedding: KGE）である `[Ji2021]`。KGE は、エンティティおよび関係を低次元の連続ベクトル空間へ写像し、スコア関数によって未知トリプルの妥当性を評価することで、リンク予測（知識グラフ補完）、エンティティ整列、意味検索などの基盤タスクを実現する。代表的な距離ベースモデルである TransE `[Bordes2013]` をはじめ、多様な埋め込み手法が広く研究・運用されている。

実社会の知識は絶えず更新され、KG の規模も拡大し続けるため、KGE モデルには定期的な再学習やハイパーパラメータ反復に耐えうる高い学習効率が求められる。しかしながら、KG には真の事実（正例）のみが観測され、明示的な偽の事実（負例）が与えられない開世界仮定（Open-World Assumption）の下で学習を行うため、学習時には各正トリプル $(h, r, t)$ の頭または尾を置換して多数の負サンプルを生成する**負サンプリング（Negative Sampling）**が不可欠となる。とりわけ自己敵対的負サンプリング `[Sun2019]` のように、正トリプル 1 件あたり多数の負サンプル（本研究の対象設定では $k = 150$ 件）を生成し、さらに既知の真トリプルと衝突する偽負例を除外（フィルタリング）して再試行を繰り返す場合、負サンプル準備の計算負荷は極めて大きくなる。

本研究が対象とする知識グラフ埋め込みフレームワーク `muKG` の従来実装（以下、歴史的 CPU 経路 **A**）では、モデル計算自体は GPU 上で実行される一方、負サンプルの候補生成・真トリプル除外フィルタ・再試行・テンソル構築が CPU 側で行われている。後述の段階別計測（第 4 章 4.4 節）が示す通り、FB15k-237 上での TransE 学習（バッチサイズ 5,000、負サンプル数 150）において、経路 **A** は 1 フルバッチのステップ全体 `465.882 ms` のうち `414.730 ms` を負サンプル生成に費やしており、1 学習エポックあたり平均 `25.242 秒` を要する。すなわち、負サンプリング工程が KGE 学習全体の支配的ボトルネックとなっており、この工程を GPU 上のテンソル演算へ移行して高速化することが、実用的な学習時間短縮に向けた直接的な課題である。

## 1.2 問題提起：GPU 高速化と予測品質劣化の衝突

負サンプリングの CPU ボトルネックを解消する最も直接的な方針は、候補生成・真トリプルフィルタリング・再試行ループを一括テンソル化し、GPU 上で並列実行することである。しかし、負サンプリングは単なるデータ前処理ではなく、モデルが受け取る負例分布や損失関数内の勾配信号を直接規定する学習アルゴリズムの中核要素である。そのため、ハードウェア移行や並列化を優先して実装を書き換える過程で、置換方向の配分、フィルタリングの厳密さ、同一行内の重複制約といったサンプリング規則が暗黙に変化すると、学習速度は向上してもリンク予測品質が大きく損なわれる危険がある。

実際、本研究における `muKG` 負サンプリングの GPU 高速化は、段階的な試作の中で二つの深刻な品質劣化の壁に直面した。第 1 に、最小限のテンソル操作で高速化可能性を検証した**第 1 世代試作（C1：尾エンティティ置換のみ＋バッチ内正尾集合フィルタ）**では、初期の独立計測プロトコルにおいて約 `6.01 倍` のエポック高速化という有望な速度見通しを得たものの、予備的な品質診断において**尾置換のみでは頭エンティティ予測精度が大きく低下する**こと、およびバッチ単位フィルタでは学習セット全体の真トリプルを厳格に除外できないことが露呈した（詳細は第 3 章 3.1 節で整理する；なお C1 は別プロトコルの探索試作であり、第 4 章の最終確認統計には合算しない）。

第 2 に、この教訓を踏まえて頭尾の偏りとフィルタ不備を解消すべく構築した**第 2 世代設計（旧 A/B/C 実験：各正サンプルに対し頭 75 件＋尾 75 件を均等混合し、学習セット全体の真トリプルを厳格除外）**において、より反直感的な現象が発生した。統一された TransE モデルと公式データ分割の下で、この GPU テンソル負サンプリング（経路 **C**）は従来 CPU 経路 **A** に対して完全学習エポックを約 `8.45 倍` 短縮したにもかかわらず、図 1.1 に示す通り、公式テスト MRR は経路 **A** 比 `0.9226`（95% 信頼区間 `[0.9097, 0.9358]`、相対的に約 **`7.74%` 低下**）と大きく劣化した。さらに重要な点として、同じ「頭 75＋尾 75」規則を CPU 上で実行した対照経路 **B** でも同等の品質低下が生じていた。この事実は、**品質劣化の主因が GPU ハードウェア実行自体ではなく、GPU 化に伴って導入されたサンプリング規則の組織化方式にある**ことを強く示唆している。

![旧 A/B/C 実験における方向別テスト MRR（動機図）](../formal_v1/figures/abc-test-mrr-by-direction.png)
*図 1.1：第 2 世代設計（旧 A/B/C 実験、3 ペアシード）における総合・頭・尾テスト MRR の比較。GPU 経路 C は完全エポックを約 8.45 倍高速化した一方、歴史的 CPU 経路 A に対しテスト MRR が約 7.74% 低下し、同一新規則の CPU 経路 B でも同様の劣化が生じている（各パネルの縦軸スケールは異なる；本図は問題提起の動機であり、第 4 章の 12 シード最終確認統計とは分離して扱う）。*

以上より、本研究が解決すべき本質的課題は、単に負サンプリングを GPU へ移植して計算を速めることではない。**GPU テンソル負サンプリングによる大幅な学習高速化を実現しつつ、その過程で生じる予測品質の劣化要因を統制実験によって特定・解消し、既存 CPU ベースラインと同等のリンク予測精度を維持できる実用的な設計と、その速度・品質トレードオフの厳密な定量化を確立すること**が求められる。

## 1.3 研究目的と研究課題

本研究の目的は、`muKG` における TransE 学習の負サンプリングボトルネックを GPU テンソル実行によって解消し、リンク予測品質の劣化を最小限に抑えながら高い学習効率を実現する負サンプリング設計を確立・検証することである。この目的を達成するため、実際の研究開発における「高速化への挑戦 → 品質劣化の発見と原因究明 → 品質回復後の総合的な効率・コスト評価」という段階的プロセスに沿って、以下の 3 つの研究課題（Research Questions: RQ）を設定する。

- **RQ1（GPU 負サンプリングによる高速化と品質劣化の顕在化）**：
  `muKG` における負サンプリングを GPU テンソル実行へ移行することで、KGE 学習をどの程度高速化できるか。また、速度を優先した単純な GPU サンプリング設計（尾置換のみ、あるいは行内 75 頭＋75 尾混合）は、リンク予測品質にどのような劣化をもたらすか。
- **RQ2（品質劣化要因の特定と品質回復のための再設計）**：
  高速化構成で生じた大幅な予測品質低下を引き起こす主要サンプリング規則要因は何か。品質劣化を抑え、既存 CPU ベースラインと同等のリンク予測精度を回復するためには、負サンプルの組織化規則をどのように再設計すべきか。
- **RQ3（品質回復後の階層的速度帰属と設計トレードオフ）**：
  予測品質を回復した GPU 負サンプリング設計において、完全学習エポック全体・同一規則下の GPU/CPU 実行経路・検証工程を含む学習タスク全体でそれぞれどの程度の高速化が得られるか。また、同一行内の重複排除（**M11**）と重複許容（**M10**）の間にはどのような精度・実行時間のトレードオフが存在するか。

## 1.4 本研究の貢献

本研究は、FB15k-237 公式分割・TransE（250 次元 L1・自己敵対的損失 `logistic_adv`）・単一 RTX 3070 環境における 2×2 機構要因検証（3 ペアシード）および 4 段階・全 204 タスク（12 ペアシード、欠損ペアなし）の独立プロセス統制確認実験を通じて、以下の 3 点の具体的貢献を提供する。

1. **段階的試作から導かれた方向組織化の統制介入証拠**：
   第 1 世代（C1 尾置換のみ）および第 2 世代（75＋75 混合での 7.74% 低下）の失敗を起点に、方向組織化と行内重複排除を直交分離する 2×2 機構実験を実施し、品質劣化の主要因が「同一行内での頭尾混合」にあることを突き止めた。12 ペアシードの最終確認において、同一 GPU 経路上で単方向組織化へ切り替える介入（**M00 → M10-GPU**）のみで、公式テスト MRR がペア幾何平均比 `1.0886`（95% 信頼区間 `[1.0853, 1.0918]`、約 `+8.86%`）改善することを実証した。さらに、固定パラメータアンカー観測により、頭尾件数が 50/50 でも自己敵対的 softmax 重みの約 `60%–61%` が頭側に偏る局所的手掛かりを示した（完全な因果証明とは位置づけない）。
2. **品質劣化を解消しつつ大幅な高速化を達成する GPU テンソル負サンプリング設計（M10）**：
   正トリプル提示ごとに頭・尾の一端をランダム選択し、同方向 150 件を重複許容・厳格真トリプル除外で一括生成する **M10-GPU** を設計・実装した。12 ペアシードの公式テストにおいて、**M10-GPU** は従来 CPU ベースライン **A** に対しテスト MRR ペア比 `0.9987`（95% 信頼区間 `[0.9958, 1.0017]`、平均 MRR `0.319066` vs `0.319469`）を達成し、第 2 世代で見られた約 7.74% の品質劣化をほぼ完全に解消するとともに、完全学習エポックを **`8.4368 倍`**（`[8.3489, 8.5255]`、`25.242 s → 2.992 s`）高速化した。
3. **階層的な効率要因分解と重複排除トレードオフの定量化**：
   6 経路統制マトリクス（**A, M00, M10-GPU, M11-GPU, M10-CPU, M11-CPU**）と独立段階計測により、全体高速化（`8.44 倍`）と同一規則下での GPU 実行経路寄与（`M10-CPU / M10-GPU = 3.5532 倍`、`[3.5312, 3.5753]`）を明確に分離し、フルバッチ負サンプル生成が `414.730 ms → 7.074 ms` へ圧縮されたことを裏付けた。また、行内重複排除を加えた **M11-GPU** は 1 エポックあたり約 **`+21.98%`** の時間増（`1.2198 倍`）を伴う一方で追加品質利得が不明確（テスト MRR 比 `1.0016`、`[0.9987, 1.0045]`）であることを示し、**M10** の実用的優位性を明らかにした。さらに検証込み学習全体の壁時計時間では **`4.8644 倍`**（`8.070 時間 → 1.659 時間`）短縮され、固定頻度検証が M10 全体時間の約 **`46.2%`** を占める次期ボトルネックとなることも定量化した。

なお、本研究は単方向負サンプリングや自己敵対的重み付け、バッチテンソル化そのものを新規アルゴリズムとして主張するものではなく、既存の知見 `[Sun2019, Zheng2020, Lerer2019, Mohoney2021]` との境界を明示した上で、指定された `muKG` 構成における統制介入証拠・品質維持実装・階層的効率帰属を成果の範囲とする。

## 1.5 本論文の構成

本論文は全 6 章および付録から構成される。

- **第 2 章（基礎知識と関連研究）**では、知識グラフ・リンク予測・Filtered 評価指標（MRR, Hits@k）、TransE および自己敵対的負サンプリング損失の数式定義を整理した上で、RotatE、DGL-KE、PyTorch-BigGraph、Marius 等の関連研究と本研究の境界を明確化し、既存 `muKG` 負サンプリングの構造的課題をまとめる。
- **第 3 章（提案手法）**では、第 1 世代（C1 尾置換のみ）から第 2 世代（75＋75 混合）に至る設計経緯を整理した上で、2×2 機構要因分解、単方向 GPU テンソル負サンプリング（**M10 / M11**）のアルゴリズム詳細、および品質・速度を切り分ける 6 経路統制フレームワークを述べる。
- **第 4 章（性能評価）**では、固定実験環境と 4 段階独立プロセスプロトコル（S/T/Q/E）および統計設計を定義し、予備・機構実験、12 ペアシード最終テスト品質、階層的実行効率・段階別時間内訳、および重複排除トレードオフ（M11 vs M10）の評価結果を詳細に報告する。
- **第 5 章（考察と妥当性の脅威）**では、自己敵対的重み競合に関する局所的機構手掛かりを考察するとともに、関連研究との再対照、原確認プロトコル（M11 主判定）と本論文記述（M10 主結果）の統計的役割開示、テストセットの歴史的可視性や単一構成・固定予算等の妥当性の脅威を論じる。
- **第 6 章（結論と今後の課題）**では、RQ1–RQ3 に対する最終回答を総括し、独立損失制御による機構因果検証、他モデル・大規模グラフへの拡張、および検証工程ボトルネック最適化に向けた今後の課題を提示する。

---

# Part 2: English Version (Abstract & Chapter 1: Introduction)

## Working Title
**Accelerating Knowledge Graph Embedding Training via Direction-Organized GPU Negative Sampling: A Controlled Study on Quality–Efficiency Trade-offs in muKG**

---

## Abstract

Knowledge Graph Embedding (KGE) is essential for completing sparse Knowledge Graphs (KGs) and supporting external factual knowledge in modern AI systems. However, open-world training with self-adversarial negative sampling ($k = 150$) incurs heavy overhead from candidate generation, true-triple filtering, and retries. In historical `muKG` CPU sampling (**path A**), TransE training on FB15k-237 (batch size 5,000) spends `414.730 ms` per full batch on negative sampling out of `465.882 ms` total step time (`25.242 s/epoch`), creating the dominant training bottleneck.

Migrating negative sampling to GPU tensors accelerates training markedly, yet naive speed-first designs degraded link prediction accuracy: an initial tail-only prototype (**C1**) impaired head prediction, and a second-generation 75-head/75-tail mixed design with strict filtering (legacy `A/B/C`) sped up epochs by ~`8.45×` while dropping test MRR to `0.9226` of **A** (~**`7.74%`** loss)—a drop replicated on the rule-matched CPU path. Through a 2×2 mechanism study (3 paired seeds), we isolate mixed head/tail rows—not GPU execution—as the primary cause, and design **M10-GPU** (randomly selecting head or tail per positive triple to generate 150 same-direction negatives with duplicates allowed and strict filtering), its deduplicated counterpart **M11-GPU**, and a six-path controlled evaluation matrix.

Across 204/204 independent confirmation jobs (12 paired seeds) on FB15k-237, TransE (250d L1, `logistic_adv`), and RTX 3070, **M10-GPU** attains a paired test MRR ratio of `0.9987` over **A** (95% CI `[0.9958, 1.0017]`), eliminating the ~7.74% drop, while concurrent direction intervention (**M10-GPU / M00**) yields `1.0886` (~`+8.86%`). **M10-GPU** achieves **`8.44×`** full-epoch speedup over **A** (`8.4368×`, `25.242 s → 2.992 s`) and **`3.55×`** matched-rule GPU speedup over **M10-CPU** (`3.5532×`), reducing full-batch sampling from `414.730 ms` to `7.074 ms`. Deduplication (**M11-GPU**) adds **`+21.98%`** runtime without clear quality gain (`1.0016`, CI spanning 1), establishing **M10** as the preferred trade-off. End-to-end validation-included wall-clock time drops **`4.86×`** (`8.070 h → 1.659 h`), exposing fixed-frequency validation (~**`46.2%`**) as the next bottleneck. Fixed-parameter anchors further show M00 head negatives absorbing ~`60%–61%` of softmax weight as a local clue. Claims remain bounded to the tested setup without claiming a novel sampling algorithm.

**Keywords**: Knowledge Graph Embedding, Negative Sampling, GPU Acceleration, Direction Organization, Quality–Efficiency Trade-off

---

# Chapter 1: Introduction

## 1.1 Research Background

Knowledge Graphs (KGs) represent real-world entities and their semantic relationships as structured triples $(h, r, t)$ denoting *(head entity, relation, tail entity)*, serving as foundational infrastructure across search engines, recommender systems, question answering, biomedicine, and enterprise knowledge management `[Ji2021]`. Even as generative artificial intelligence and Large Language Models (LLMs) have become central to modern AI systems, the role of KGs has grown rather than diminished. Whereas LLMs encode statistical knowledge implicitly within model parameters, KGs store verifiable, updatable, and interpretable factual knowledge explicitly—making them indispensable external factual backbones for knowledge-enhanced reasoning, GraphRAG, fact verification, and hallucination mitigation `[Pan2024]`.

In practice, however, large-scale KGs are inherently sparse and incomplete, missing many valid links among known entities. Knowledge Graph Embedding (KGE) bridges discrete symbolic graphs and modern neural systems by mapping entities and relations into low-dimensional continuous vector spaces `[Ji2021]`. Through a scoring function defined over entity and relation embeddings—exemplified by translational models such as TransE `[Bordes2013]`—KGE enables core downstream capabilities including link prediction (KG completion), entity alignment, and semantic retrieval.

Because real-world knowledge evolves continuously and KGs expand in scale, KGE models require frequent retraining and hyperparameter iteration, making training efficiency a critical systems concern. Under the open-world assumption, only positive triples are observed in a KG; consequently, KGE training relies on **negative sampling**—corrupting the head or tail entity of each positive triple $(h, r, t)$ to construct contrastive negative triples. When combined with self-adversarial negative weighting `[Sun2019]` and a large negative-to-positive ratio ($k = 150$ in our target configuration), along with strict filtering to reject collisions against known true triples and iterative retry loops, negative sample preparation imposes substantial computational overhead.

In the historical implementation of the `muKG` KGE framework (hereafter referred to as historical CPU **path A**), model forward and backward passes execute on the GPU, while negative candidate generation, true-triple filtering, retry loops, and tensor assembly remain on the CPU. As our stage-synchronized profiling later confirms (Section 4.4), under TransE training on FB15k-237 (batch size 5,000, $k = 150$), path **A** spends `414.730 ms` on negative sample generation out of a total `465.882 ms` per full batch, resulting in a mean full-epoch runtime of `25.242 s`. Negative sampling therefore constitutes the dominant runtime bottleneck, making its migration to tensorized GPU execution a direct path toward accelerating KGE training.

## 1.2 Problem Statement: The Conflict Between GPU Speedup and Prediction Quality

At first glance, eliminating the CPU negative sampling bottleneck appears straightforward: vectorize candidate proposal, true-triple filtering, and retry loops into batch tensor operations on the GPU. However, negative sampling is not merely an interchangeable I/O preprocessing stage; it directly defines the distribution of negative training signals and the gradient competition inside the loss function. When hardware migration alters underlying sampling rules—such as corruption direction allocation, filtering scope, or within-row uniqueness—execution speed may increase dramatically at the expense of severe link prediction degradation.

Indeed, our iterative effort to accelerate `muKG` negative sampling on the GPU encountered two distinct quality barriers. First, in a **first-generation exploratory GPU prototype (`C1`: tail-only corruption with batch-level positive tail-set filtering)**, an earlier separate runtime protocol confirmed strong acceleration potential (~`6.01×` epoch speedup), yet preliminary quality diagnostics revealed that **corrupting only tail entities markedly harmed head-entity link prediction** and that batch-level filtering failed to enforce strict training-set true-triple exclusion (detailed in Section 3.1; because `C1` used an earlier protocol, it serves strictly as design motivation and is never merged into the confirmation statistics in Chapter 4).

Second, when we addressed both shortcomings in a **second-generation design (legacy `A/B/C`: fixed 75 head + 75 tail negatives per positive triple with strict full-triple training-set filtering)**, a more counter-intuitive conflict emerged. Under a unified TransE model and official FB15k-237 split, this tensorized GPU sampler (**path C**) accelerated full epochs by approximately `8.45×` over historical CPU **path A**, yet—as illustrated in Figure 1.1—its official test MRR fell to `0.9226` of path **A** (95% CI `[0.9097, 0.9358]`, a relative drop of approximately **`7.74%`**). Crucially, the matching CPU control (**path B**) executing the identical 75+75 rule suffered a comparable drop. This diagnostic split indicated that **the accuracy loss was driven not by GPU hardware execution itself, but by how negative sampling directions were organized under the new rule**.

![Directional test MRR in legacy A/B/C experiments (motivation figure)](../formal_v1/figures/abc-test-mrr-by-direction.png)
*Figure 1.1: Overall, head, and tail test MRR in the second-generation legacy `A/B/C` experiments (3 paired seeds). While GPU path `C` accelerated full epochs by ~8.45× over historical CPU path `A`, test MRR dropped by ~7.74%, and the rule-matched CPU path `B` exhibited the same degradation. Vertical scales differ across panels; this figure motivates the redesign and is kept separate from the 12-seed confirmation statistics in Chapter 4.*

Consequently, the core challenge of this thesis goes beyond porting negative sampling to the GPU. We must **uncover why accelerated sampling designs degrade prediction quality, reorganize GPU negative sampling to suppress quality loss and recover accuracy comparable to the historical CPU baseline, and rigorously decompose both the speedups and the design trade-offs**.

## 1.3 Research Objectives and Progressive Research Questions

The objective of this thesis is to accelerate TransE training in `muKG` through tensorized GPU negative sampling while suppressing prediction quality degradation to maintain link prediction accuracy comparable to the historical CPU baseline. Mirroring the progressive trajectory of our investigation—from pursuing speedup, to confronting and diagnosing quality loss, to validating a quality-preserving accelerated design and its engineering trade-offs—we formulate three sequential Research Questions (RQs):

- **RQ1 (GPU Acceleration Feasibility and Emerging Quality Degradation)**:
  To what extent can migrating `muKG` negative sampling to tensorized GPU execution accelerate KGE training, and what link prediction quality degradation arises under naive speed-first GPU sampling designs (tail-only corruption or mixed 75-head/75-tail rows)?
- **RQ2 (Root-Cause Localization and Quality-Preserving Redesign)**:
  Which sampling-rule factor drives the sharp quality degradation observed in the accelerated design, and how should negative sampling be reorganized to suppress accuracy loss and recover link prediction quality comparable to the historical CPU baseline?
- **RQ3 (Post-Recovery Efficiency Attribution and Design Trade-offs)**:
  Once prediction quality is recovered, how much speedup does the redesigned scheme achieve across full training epochs, matched-rule GPU vs. CPU execution paths, and end-to-end training jobs (including periodic validation)? Furthermore, what is the accuracy–runtime trade-off between enforcing within-row deduplication (**M11**) and allowing duplicates (**M10**)?

## 1.4 Contributions and Scope

Through a 2×2 factorial mechanism study (3 paired seeds) and a four-stage, independent-process confirmation suite comprising 204/204 valid jobs across 12 paired seeds on FB15k-237, TransE (250d L1, `logistic_adv`), and a single RTX 3070, this thesis makes three bounded empirical and engineering contributions:

1. **Controlled Intervention Evidence Identifying Direction Organization as the Primary Quality Factor**:
   Building from the Gen-1 (`C1` tail-only) and Gen-2 (75+75 mixed, `-7.74%` MRR) failures, our 2×2 mechanism decomposition orthogonalizes direction organization against within-row deduplication, showing that mixed head/tail rows drive the accuracy drop. In 12-seed confirmation, switching exclusively from mixed to single-direction rows on the identical GPU path (**M00 → M10-GPU**) raises official test MRR by a paired geometric mean ratio of `1.0886` (95% CI `[1.0853, 1.0918]`, ~`+8.86%`). Fixed-parameter anchor diagnostics further reveal that even with 50/50 head/tail counts, head negatives absorb ~`60%–61%` of total self-adversarial softmax weight—offering a local clue consistent with weight competition without claiming complete causal proof.
2. **Quality-Preserving Tensorized GPU Negative Sampling Design (`M10-GPU`)**:
   We design and evaluate **M10-GPU**, which randomly selects either head or tail per positive triple presentation and generates 150 same-direction negatives in GPU tensors with duplicates allowed and strict full-triple filtering (up to 64 retries with explicit failure). Across 12 paired seeds, **M10-GPU** achieves a paired test MRR ratio of `0.9987` relative to historical CPU baseline **A** (95% CI `[0.9958, 1.0017]`; mean MRR `0.319066` vs. `0.319469`), effectively eliminating the ~7.74% quality degradation while accelerating full training epochs by **`8.4368×`** (`[8.3489, 8.5255]`, reducing mean epoch time from `25.242 s` to `2.992 s`).
3. **Layered Efficiency Attribution and Deduplication Trade-off Quantification**:
   Using a six-path controlled matrix (**A, M00, M10-GPU, M11-GPU, M10-CPU, M11-CPU**) and stage-synchronized timing, we separate overall scheme speedup (`8.44×`) from matched-rule GPU execution speedup (`M10-CPU / M10-GPU = 3.5532×`, `[3.5312, 3.5753]`) and verify that full-batch sampling drops from `414.730 ms` to `7.074 ms`. Comparing **M11-GPU** against **M10-GPU** shows that within-row deduplication increases epoch runtime by **`+21.98%`** (`1.2198×`) without establishing clear additional quality gain (test MRR ratio `1.0016`, `[0.9987, 1.0045]`), establishing **M10** as the preferred practical trade-off. End-to-end job wall-clock time drops by **`4.8644×`** (`8.070 h → 1.659 h`), exposing fixed-frequency validation (~**`46.2%`** of M10 wall-clock time) as the next system bottleneck.

In keeping with strict empirical scoping, this thesis does not claim single-direction sampling, self-adversarial weighting, or batched tensorization as novel algorithms `[Sun2019, Zheng2020, Lerer2019, Mohoney2021]`, nor does it extrapolate results unconditionally beyond the tested dataset, model, budget, and GPU hardware.

## 1.5 Thesis Organization

The remainder of this thesis is organized into five chapters and accompanying appendices:

- **Chapter 2 (Background and Related Work)** formally defines KGs, link prediction, filtered ranking metrics (MRR and Hits@k), TransE, and self-adversarial loss; positions this work relative to RotatE, DGL-KE, PyTorch-BigGraph, NSCaching, SMORE, and Marius/MariusGNN; and analyzes the negative sampling bottleneck in existing `muKG`.
- **Chapter 3 (Proposed Methodology)** traces the iterative progression from Gen-1 (`C1` tail-only) and Gen-2 (75+75 mixed) designs to the 2×2 mechanism decomposition, details the tensorized GPU sampling algorithms (**M10** and **M11**), and specifies the six-path controlled comparison matrix.
- **Chapter 4 (Experimental Evaluation)** presents the fixed experimental setup, four-stage independent-process confirmation protocol (`S/T/Q/E`), and statistical methodology, followed by results from preliminary/mechanism studies, 12-seed confirmation quality, layered runtime/stage breakdowns, and the **M11 vs. M10** deduplication trade-off.
- **Chapter 5 (Discussion and Threats to Validity)** examines the self-adversarial weight-competition clue, revisits positioning against related work, transparently discloses statistical roles (original primary `M11` vs. post-result narrative focus `M10`), and discusses historical test visibility, scope boundaries, and operational threats to validity.
- **Chapter 6 (Conclusion and Future Work)** closes RQ1–RQ3 directly and outlines targeted next steps in causal loss control, cross-model/large-graph generalization, and validation-stage acceleration.

---

## Citation Keys Used in Abstract & Chapter 1 (For BibTeX Assembly)
- `[Ji2021]`: S. Ji et al., *A Survey on Knowledge Graphs: Representation, Acquisition, and Applications*, IEEE TNNLS, 2021.
- `[Pan2024]`: S. Pan et al., *Unifying Large Language Models and Knowledge Graphs: A Roadmap*, IEEE TKDE, 2024.
- `[Bordes2013]`: A. Bordes et al., *Translating Embeddings for Modeling Multi-relational Data (TransE)*, NeurIPS, 2013.
- `[Sun2019]`: Z. Sun et al., *RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space*, ICLR, 2019.
- `[Zheng2020]`: D. Zheng et al., *DGL-KE: Training Knowledge Graph Embeddings at Scale*, SIGIR, 2020.
- `[Lerer2019]`: A. Lerer et al., *PyTorch-BigGraph: A Large Scale Graph Embedding System*, MLSys, 2019.
- `[Mohoney2021]`: J. Mohoney et al., *Marius: Learning Massive Graph Embeddings on a Single Machine*, OSDI, 2021.
