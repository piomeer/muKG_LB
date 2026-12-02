# C1-Q1 GPU 负采样质量验证：中止后结果整理

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: validate
- Origin Date: 2026-08-08
- Verification Status: ANALYZED
- Version Label: c1_q1_partial_results_v1
- Protocol: C1-Q1-v1.0
- Execution Status: STOPPED_BY_USER
- Statistical Verdict: INCONCLUSIVE

## 1. 证据边界

六种子正式质量实验因运行时间过长，由用户于 2026-08-08 主动终止。终止时：

- 正式实验完成 2/12 个 job，即 seed 42 的 BL 和 GPU，构成 1/6 个完整配对；
- 两个已完成 job 均训练到 100 epoch 并各执行一次官方 test，但均未触发预设早停，协议字段 `converged=false`；
- GPU seed 43 完成 83 epoch，最后一次完整 validation 位于 epoch 80；未运行 test，不能进入正式配对统计；
- 其余 9 个 job 未启动；
- 训练进程以 SIGTERM 终止，已有 checkpoint、日志、validation、test ranks 和环境哈希全部保留。

因此，当前结果只能作为描述性诊断，不足以计算六配对 log-ratio 置信区间、Holm 校正后的 Hits 检验或 C1-Q1 非劣效判定。

## 2. 正式速度替代结果

速度结果来自冻结的 C1-R1 六种子未舍入 trace，不受本次质量实验中止影响。

| 层次 | BL 均值 | GPU 均值 | 配对几何平均加速 | 95% CI |
|---|---:|---:|---:|---|
| Negative Sampling | 414.487536 ms | 3.002620 ms | 138.039963× | [136.135765, 139.970797] |
| 同步 full-batch Step | 493.434326 ms | 79.988540 ms | 6.168645× | [6.115061, 6.222699] |
| End-to-end Epoch | 26.278531 s | 4.369806 s | 6.013390× | [5.943568, 6.084032] |

历史 `596→3.0 ms（198×）`、`674→79.7 ms（8.5×）` 和 `25.1→4.4 s（5.7×）` 均为 superseded，不再进入论文结论。

## 3. Smoke 结果

Smoke 使用 seed 42、43，各训练 5 epoch，只执行完整 validation，不访问 test。四个 job 均完成，loss 有限，且同一 seed 的 BL/GPU 初始权重哈希一致。

| Seed | BL validation filtered MRR | GPU validation filtered MRR | GPU−BL |
|---:|---:|---:|---:|
| 42 | 0.014980307 | 0.014890009 | -0.000090298 |
| 43 | 0.017562601 | 0.017312203 | -0.000250398 |

这些是 5-epoch 运行完整性检查，不是质量推断数据。

## 4. 已完成正式配对的描述性质量结果

以下均为官方 test 的双向 filtered link prediction，使用 train+valid+test 全部真三元组过滤。只有 seed 42 一个配对，禁止据此报告总体置信区间或非劣效结论。

| 指标 | BL seed 42 | GPU seed 42 | GPU/BL | GPU−BL |
|---|---:|---:|---:|---:|
| Filtered MRR | 0.096050263 | 0.065140881 | 0.678196 | -0.030909382 |
| Filtered Hits@10 | 0.262703997 | 0.178955341 | 0.681205 | -0.083748656 |
| Filtered Hits@5 | 0.188727646 | 0.128945568 | 0.683236 | -0.059782078 |
| Filtered Hits@1 | 0.004446399 | 0.004446399 | 1.000000 | 0.000000000 |
| Raw MRR | 0.071616440 | 0.056179069 | 0.784444 | -0.015437370 |

单个完成配对中，GPU 的 filtered MRR、Hits@10 和 Hits@5 均低于 BL，且比值低于预设非劣效边界 0.95。这是需要后续复核的方向性信号，但 `n=1` 无法区分 sampler 影响、seed 波动与训练未收敛影响，不能写成“已检测到总体质量下降”。

## 5. 中断 job 与 loss

- GPU seed 43：完成 epoch 83；epoch 80 validation filtered MRR 为 0.063089717；未运行对应 BL job，未运行 test。
- Seed 42 最终训练 loss：BL 0.008702971，GPU 0.006750108，均为有限值。
- 两种 sampler 的负样本分布不同，loss 数值不用于判断链接预测质量优劣。

## 6. 统计判定

- C1-Q1 状态：`INCONCLUSIVE`。
- `NON_INFERIOR` 不成立：缺少 5 个配对且 12 个 job 未全部完成/收敛。
- `QUALITY_LOSS_DETECTED` 也不成立：无法从一个配对计算协议要求的总体置信区间上限。
- Hits@10/5/1 不执行 Holm 推断，因为正式配对样本不足。
- 11/11 统计谬误已扫描；主要风险是 incomplete-execution/survivorship bias，已通过保留缺失 job 和中断记录显式披露。

## 7. 当前可用结论

GPU-native 向量化采样路径具有稳定且显著的运行时收益，但当前证据不能支持“质量保持”“语义等价”“可比”或“非劣效”。论文中可报告 C1-R1 三层速度结果，以及 seed 42 的描述性质量差值和实验中止限制；不得创建 C1.5-R1 质量 Claim。

若后续补实验，应使用全新输出目录重新执行完整六种子协议。当前 smoke、seed 42 完整配对和 GPU seed 43 中断现场保留为诊断历史，不与新正式实验混合统计。
