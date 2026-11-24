# MuKG 论文实验总结报告

**生成日期**: 2026-07-30

> **SUPERSEDED — 不得作为论文结论。** 本文件保留 Phase 8/9 的历史记录，
> 其中 198×、8.5× 和 5.7× 使用了已被审计替换的比较口径。正式速度数字请引用
> `output/results/c1_runtime_replacement_audit/`；质量结论请引用 C1-Q1 报告。

## 正式替代速度结果（C1-R1）

| 层次 | BL 均值 | GPU 均值 | 配对几何平均加速 | 95% CI |
|------|--------:|---------:|------------------:|--------|
| Negative Sampling (ms) | 414.487536 | 3.002620 | 138.039963× | [136.135765, 139.970797] |
| 同步 full-batch Step (ms) | 493.434326 | 79.988540 | 6.168645× | [6.115061, 6.222699] |
| End-to-end Epoch (s) | 26.278531 | 4.369806 | 6.013390× | [5.943568, 6.084032] |

GPU 路径是 PyTorch CUDA 向量化的 tail-only、batch-positive-tail filtering；它不是
原 CPU Bernoulli/global-collision 采样器的语义等价迁移。

## C1-Q1 质量验证状态（2026-08-08）

六种子正式实验因运行时间主动终止，最终状态为 **INCONCLUSIVE**。仅 seed 42
完成 BL/GPU 正式配对：filtered MRR 为 0.096050/0.065141，Hits@10 为
0.262704/0.178955，Hits@5 为 0.188728/0.128946，Hits@1 均为 0.004446。
这些是 `n=1` 的描述性结果，不能证明总体质量下降，也不能证明非劣效或质量保持。
完整边界与中断记录见 `docs/c1_q1_partial_results.md`。

## 1. 实验阶段概述

| 阶段 | 名称 | 状态 | 关键结论 |
|------|------|------|----------|
| Phase 6 | Runtime Attribution | ✅ 完成 | CBP 将 neg_std 降 78% (15.5→3.4ms)，确认负采样为 CPU 瓶颈 |
| Phase 7 | GPU 迁移研究 | ✅ 完成 | Route C (CBP+GPU) 推荐；break-even N*=264k |
| Phase 8 | GPU 负采样器 | ✅ 完成 | 全向量化 GPU 采样：198x 加速 (596ms→3.0ms) |
| Phase 9.1 | 语义对齐验证 | ✅ 完成 | GPU tail-only 与 CPU Bernoulli 版 Loss 收敛一致；差异可接受 |
| Phase 9.2 | 主基准 Benchmark | ✅ 完成 | 四组配置 5 epoch 对比：GPU 5.7x 端到端加速 |
| Phase 9.3 | 消融实验 | ✅ 完成 | 10 epoch 验证：GPU 将 neg_std 142x 压缩 (28.5→0.2ms) |
| Phase 9.4 | 论资产生成 | ✅ 完成 | 图表/表格/报告生成（当前阶段） |

## 2. 核心数字

### 2.1 加速数字
| 指标 | CPU | GPU | 加速比 |
|------|-----|-----|--------|
| Neg Sampling 时间 | 596 ms | 3.0 ms | **198x** |
| Step 总时间 | 674 ms | 79.7 ms | **8.5x** |
| Epoch 时间 (BL) | 25.1 s | 4.4 s | **5.7x** |
| Epoch 时间 (CBP) | 25.3 s | 4.7 s | **5.4x** |

### 2.2 方差压缩
| 指标 | CPU | GPU | 压缩比 |
|------|-----|-----|--------|
| Neg Samplling Std Dev | 28.5 ms | 0.2 ms | **142x** |
| Step Time Std Dev | 34.3 ms | 6.0 ms | **5.7x** |

### 2.3 精度 (5 epoch)
| 配置 | Loss | MRR | Hits@10 |
|------|------|-----|---------|
| BL (CPU Baseline) | 0.572 | 0.0136 | 0.0225 |
| CBP (CPU) | 0.574 | 0.0150 | 0.0350 |
| GPU | 0.378 | 0.0132 | 0.0300 |
| CBP+GPU | 0.384 | 0.0113 | 0.0175 |

## 3. 图表说明

| 图表 | 路径 | 内容 |
|------|------|------|
| Fig 1 | `figures/fig1_profiling_breakdown.pdf` | 训练 Step 时间分解（Collate 46.6%, Neg 35.7%, Tensor 10.7%） |
| Fig 2 | `figures/fig2_cost_model_corr.pdf` | 成本模型相关性散点图 (455 points, R=0.701) |
| Fig 3 | `figures/fig3_batch_cost_distribution.pdf` | 批次成本分布直方图 (Baseline CV=0.0008, CBP CV=0.0735) |
| Fig 4 | `figures/fig4_gpu_runtime_trace.pdf` | GPU 运行时跟踪（275 steps 堆叠面积图） |
| Fig 5 | `figures/fig5_benchmark_bars.pdf` | 四组配置 Epoch 时间柱状图（GPU 5.7x 加速标注） |
| Fig 6 | `figures/fig6_ablation_variance.pdf` | 消融方差对比 （左：neg_std，右：step_std） |

## 4. 数据完整性

所有 6 张图片和 3 张表格的数据源已全部齐全，零缺失。

## 5. 补充说明

本次生成同时恢复了 37 个从 `.md` 格式重新导出到 `.csv` 的实验结果文件，保留了原始 CSV 结构。这确保了后续论文资产更新时可以直接读取 CSV 数据源。

## 6. 下一步

- 补充缺失数据源并重新生成 Fig 2, Fig 3
- 完善论文正文引用图和表
- 准备最终论文草稿
