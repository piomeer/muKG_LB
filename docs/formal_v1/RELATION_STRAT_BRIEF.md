# 按关系类型分层分析（正式模型，只读）执行说明

交给反重力在远程服务器上执行。2026-12-21 立项。

## 目的

论文第 5 章用「FB15k-237 多对一关系多，头负例更难」解释头尾混在时头负例抢走约 61% 权重、尾侧 MRR 降得更多。这个解释此前没有验证。本机 60 epoch 模型的分层结果支持它（N-1 头权重 91.91%，1-N 11.19%，见 `scripts/thesis_review_q4/README.md`），但写进论文需要在正式模型上重测。

## 输入（全部只读）

- `confirmation_v1/analysis-01/recomputed_tasks.json` 中每个 Q 任务 `selection.checkpoint` 指定的 `best.pt`（组 A、M00、M10-GPU，种子 501–512，共 36 个）。
- 每个 E 任务的 `test_metrics.json`（含 20,466 条测试查询的头、尾逐条排名，顺序与 `test2id.txt` 一致）。
- 脚本对每个文件核对 `analysis-01/artifacts.json` 中的 SHA-256，不一致即停止。

脚本不写 `confirmation_v1/` 下的任何文件，也不改 `src/py/experiments/formal_v1/`，所以封存哈希不受影响。

## 预先声明的判读规则（在看结果前写定）

在组 A 的 12 个 checkpoint、混在规则（M00）下：

1. 若 N-1 关系的头负例权重占比均值 > 50% 且 1-N 关系 < 50%，则支持「头权重倾斜来自多对一关系」。
2. 若 `M00/A` 的尾侧 MRR 比值在 N-1 关系上最低、头侧 MRR 比值在 1-N 关系上最低，则支持「混在对两侧都有伤害，N-1 关系多故尾侧更重」。
3. 两条都不满足，则第 5 章维持现有措辞，不写入分层结果。

## 命令

在远程仓库根目录执行。`confirmation_v1` 若不在当前 checkout，用 `--confirmation` 指向含 `analysis-01/archive/jobs/` 的目录（run-01 卡片记录的位置是 `/home/hma/.codex/worktrees/formal-v1/muKG_LB/output/results/confirmation_v1`）。

```bash
git fetch origin && git checkout -b exp/relation-strat origin/main
```

第 1 部分（只用 CPU，几十秒，可以在 M10-CPU 补实验运行期间执行）：

```bash
python3 -I scripts/thesis_review_q4/formal_strat.py --skip-weights --out output/results/thesis_relation_strat_v1/part1
```

第 2 部分（用 GPU，36 个 checkpoint，预计十几分钟）。**等 M10-CPU 补实验（`exp/m10cpu-quality`）全部 24 张卡跑完后再执行**，避免占用唯一的 RTX 3070 干扰其计时：

```bash
python3 -I scripts/thesis_review_q4/formal_strat.py --out output/results/thesis_relation_strat_v1/full
```

提交并推送（不合并到 main，不改 `docs/thesis/`）：

```bash
git add output/results/thesis_relation_strat_v1 && git commit -m "results(relation-strat): stratified head-weight share and per-side test MRR on frozen confirmation-v1 checkpoints" && git push origin exp/relation-strat
```

## 回报内容

把 `summary.json` 推到 `exp/relation-strat` 分支即可。主会话读取后按上面的判读规则决定是否写进第 5 章。
