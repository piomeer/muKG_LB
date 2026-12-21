# 审稿人视角第 4 问的本机实测（2026-12-21）

在真实 FB15k-237 训练集上运行仓库原始采样器（`formal_v1/core.py` 的 `CPUSampler`，`formal_v1/mechanism_sampling.py` 的 `PolicySampler`），用于讲解方法与核对论文数字。**这些不是正式实验**，结果不进 `confirmation_v1`，写入论文前须在正式 checkpoint 上重测。

运行方法：在一个空的工作目录里依次执行（`train.py` 把 `model.pt` 写到当前目录，`weights.py` 与 `strat.py` 从当前目录读它）：

```bash
python3 -I scripts/thesis_review_q4/trace.py      # 单批 B=5000, K=150 两种采样器统计
python3 -I scripts/thesis_review_q4/one.py        # 单个 gender 三元组, K=6 的执行轨迹
python3 -I scripts/thesis_review_q4/train.py 60   # 提案手法② 短训 60 epoch（RTX 3070 约 258 s）
python3 -I scripts/thesis_review_q4/weights.py    # 混在 vs 单方向的头权重占比与 ESS
python3 -I scripts/thesis_review_q4/strat.py      # 按关系类型（1-1/1-N/N-1/N-N）分层
```

## 结果

| 项目 | 本机 | 论文 |
|:--|--:|--:|
| 从来手法混在行比例（单批 / 全 55 批） | 14.44% | 14.24% |
| 提案手法② 重试轮数 | 7 | 6～10，中位数 7 |
| 提案手法② 重复槽位 | 0.52% | 0.518% |
| 混在行头负例权重占比 | 61.21% | 60.82% |
| 平均 ESS（混在 / 单方向） | 10.16 / 16.20 | 9.10 / 13.65 |

按关系类型分层的混在行头负例权重占比（20,000 个正例，tph/hpt 阈值 1.5）：1-1 50.63%（316 行），1-N 11.19%（925 行），N-1 91.91%（3,699 行），N-N 56.45%（15,060 行）。关系数：1-1 17，1-N 26，N-1 86，N-N 108。

单例轨迹（`one.py`、`train.py` 开头）中的 seed 是为展示「重试时方向翻转」与「GPU 碰撞后重抽」而依次尝试挑选的，不代表典型情况；典型情况看单批统计。
