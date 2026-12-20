# 补充实验指令：提案手法②（CPU 版）的链接预测精度

> 交给远程执行代理（反重力）全权负责。论文作者只看最终结果。
> 起草：2026-12-20。依据：`output/results/confirmation_v1/run-01/`（已封存的正式确认实验，204 张任务卡）。

---

## 1. 目的（为什么补）

正式确认实验 `confirmation-v1` 的精度阶段（Q 训练与选模、E 测试）只包含 `A`、`M00`、`M10-GPU`、`M11-GPU` 四组。`M10-CPU`（论文中的「提案手法②（CPU 版）」）只测了速度（S、T 阶段）。

因此，"同一采样规则下，执行环境（CPU 或 GPU 上采样）不影响链接预测精度"这一结论，目前只在提案手法①（`M00`，预备实验 3 个种子）上有直接证据。本实验在正式协议下补齐提案手法②这一格：

- 主比较：`M10-GPU / M10-CPU` 的测试 MRR 配对几何均值比。
- 副比较：`M10-CPU / A` 的测试 MRR 配对几何均值比。

## 2. 硬性约束（不得违反）

1. **不得修改** `output/results/confirmation_v1/` 下的任何文件，也**不得修改** `src/py/experiments/formal_v1/` 下的任何文件。`confirmation.py` 的 `source()` 会对整个 `formal_v1/` 目录的 `*.py` 计算哈希，任何改动都会破坏 run-01 的封存核验。
2. 补充实验代码放在新的包 `src/py/experiments/formal_v1_suppl/` 中，以 import 方式复用 `formal_v1` 的 `confirmation_jobs.build`、`protocol.Config`、`core.evaluate` 等组件。worker 子进程也必须调用这个新包，不能回落到 `formal_v1` 的 CLI。
3. 科学配置必须与 run-01 的 `freeze.json["config"]` 完全一致：
   - TransE，`dim=250`，L1 距离，`margin=7.0`，`adv=2.0`
   - Adam，`learning_rate=0.0005`
   - `batch_size=5000`，`negatives=150`，`max_rejection_rounds=64`
   - `max_epochs=1000`，`validation_every=10`
   - 训练固定 1000 轮，不提前停止
   - 选模用验证集最高双向 MRR，并列时取最早轮次
   - 验证过滤 train＋valid；测试过滤 train＋valid＋test；采用平均并列排名
   - 数据为官方 FB15k-237，文件 SHA-256 必须与 `confirmation.py` 中的 `OFFICIAL` 一致
4. 只有一处与 `M10-GPU` 不同：采样器放在 CPU 上（`confirmation_jobs.build` 中 group=`M10-CPU` 时会走 `'cpu'` 分支）。模型前向、反向、参数更新和评价仍在 CUDA 上执行。`torch.set_num_threads(10)` 与 run-01 一致。
5. 种子为 **501–512**，与 run-01 的 Q 和 E 阶段相同。这样初始权重与正例批次顺序可以和 `Q-A-*`、`Q-M10-GPU-*` 一一配对。
6. 先单独冻结补充协议（protocol 名称如 `confirmation-v1-suppl-m10cpu`），记录 git HEAD、源码哈希、环境和任务清单，然后才开始运行。运行中如需修改实现或科学配置，必须重新冻结，已跑的卡作废并保留记录。
7. 测试集只在选定最佳 checkpoint 后评价一次（E 阶段），不能用测试集做任何选择。

## 3. 任务与排期

- 任务卡：`Q-M10-CPU-501` … `Q-M10-CPU-512`，以及对应的 `E-M10-CPU-501` … `E-M10-CPU-512`，共 24 张。
- 单张 Q 卡估时：1000 × 约 10.6 s（CPU 采样，每 epoch）＋ 100 × 约 28 s（完整验证）≈ **3.7 h**。12 张串行约 **45 h**，E 阶段每张约 30 s。
- 建议分两段，便于中途汇报：
  1. 先跑种子 501–503（约 11 h），生成中期报告。
  2. 再跑 504–512，生成最终报告。
- 如果有多张 GPU 且物理核 ≥ 20，允许 2 张卡并行。本实验不使用这些卡的计时结果，只要求精度。但每个进程的 `num_threads` 仍保持 10，且需在报告中注明并行情况。
- 中断后可以从任务起点恢复，所有尝试保留。明确的 GPU 干扰允许原配置从头重试一次。

## 4. 分析（预先声明）

配对数据来源：

- `A` 与 `M10-GPU` 的测试结果取自 run-01 的 `E-A-50x` 和 `E-M10-GPU-50x`，先核对归档哈希再读取，只读不改。
- `M10-CPU` 来自本次补充实验。

每个比较 X/Y：对 12 个种子计算 $r_s = \mathrm{MRR}^X_s / \mathrm{MRR}^Y_s$，取 $\bar x = \frac{1}{12}\sum \ln r_s$，报告 $\exp(\bar x)$ 与双侧 95% 对数 t 区间（自由度 11）。与论文第 3、4 章的方法相同。

需要报告的比较：

1. `M10-GPU / M10-CPU`：整体、头侧、尾侧的测试 MRR，以及 Hits@1/3/10。
2. `M10-CPU / A`：整体、头侧、尾侧的测试 MRR。
3. 每个种子的最佳轮次、验证 MRR 曲线（每 10 轮一点）。

预先声明的判读规则：

- 若 `M10-GPU / M10-CPU` 的 95% CI 完全落在 [0.98, 1.02] 内，判为**执行环境对精度无实质影响（支持）**。
- 若 CI 包含 1 但超出 [0.98, 1.02]，判为**证据不足**。
- 若 CI 不包含 1，判为**存在执行环境效应**。此时报告方向与大小，不做事后解释。

中期报告（3 个种子）只给描述统计和点估计，不下判读结论。

## 5. 交付物

- 运行目录：`output/results/confirmation_v1_suppl_m10cpu/run-01/`，内含冻结文件、任务卡、尝试记录和 outcomes。
- 分析目录：`output/results/confirmation_v1_suppl_m10cpu/analysis-01/`，内含：
  - `summary.json`：上述全部比值、区间、每种子原始值和判读结论。
  - `report.md`：一页中文摘要，包括配置核对表、主比较结论、每种子表格、与 run-01 中 `M10-GPU` 的对照，以及任何偏离协议的情况。
- 代码与结果提交到新分支 `exp/m10cpu-quality` 并推送到 `origin`。**不要合并到 `main`**，也不要改动 `docs/thesis/` 下的任何文件。论文作者阅读结果后自行决定如何写进论文。
- 完成时回报：分支名、最后一个 commit 哈希、`analysis-01/report.md` 的主结论一句话。

## 6. 参考命令（原框架的写法，供改写新包时对照）

```bash
python -B -m src.py.experiments.formal_v1 confirmation status --run output/results/confirmation_v1/run-01
python -B -m src.py.experiments.formal_v1 confirmation run-task --run <run> --task Q-M10-GPU-501
```

新包应提供等价的子命令（`check` / `preflight` / `freeze` / `run-queue` / `run-task` / `status` / `analyze`），只是把阶段限定为 Q、E，组别限定为 `M10-CPU`，输出根目录改为 `output/results/confirmation_v1_suppl_m10cpu/`。
