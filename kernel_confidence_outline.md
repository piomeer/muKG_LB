# GPU Kernel 置信度专项汇报大纲（第 1 层静态源码 + 第 2 层动态抓包）

> **汇报唯一目标**：回答导师“怎么证明你真的用到了这个 GPU kernel，并且真的明白它是怎么使用、怎么运行的？”
> **聚焦范围**：只讲 **第 1 层（静态源码逐条拆解 + 具体数字样例演算）** 与 **第 2 层（RTX 3070 动态 CUPTI 硬件抓包逐项对账）**，不做无关延伸。

---

## 第一部分（第 1 层）：静态源码逐条拆解与具体样例演算（约 3 分钟）

> **核心逻辑**：像追踪 C 语言 `main()` 一样，从实验入口一条条点开源码，证明每一处分支选择都**唯一指向** `distribution_elementwise_grid_stride_kernel`，并用具体数字演算出每个线程怎么写。

### 1.1 实验入口锁定 M10-GPU 路径
- **跳转源码**：
  - [confirmation_jobs.py L24-27](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/confirmation_jobs.py#L24)（`build`）
  - [confirmation_jobs.py L53-55](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/confirmation_jobs.py#L53)（`update_epoch`）
  - [runtime.py L48](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/runtime.py#L48)（`step`）
- **逐条说明**：
  1. `build()` 中，M10-GPU 组跳过 `A` 组 CPU 路径，将 `'M10-GPU'` 拆为 `policy='M10'`、`device='cuda'` 构造 `PolicySampler`。
  2. `update_epoch()` 按 `batch_size = 5000` 切出批次后送入 `runtime.step()`。
  3. `runtime.step()` 第 48 行直接调用 `negative = sampler.generate(batch)`。

### 1.2 采样器两处 `torch.randint` 调用与职责边界
- **跳转源码**：[mechanism_sampling.py L76, L89-95](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/mechanism_sampling.py#L76)
- **逐条说明**：
  1. **L76**：`head = torch.randint(2, (len(pos),), device=self.device, ...)` → 为 `5,000` 条正样本随机选头/尾方向（`numel = 5,000`，范围 `[0, 2)`）。
  2. **L89-90**：`candidates = torch.randint(self.n, out.shape[:2], device=self.device, ...)` → 每轮全量生成 `[5000, 150]` 的候选实体 ID 矩阵（`numel = 750,000`，`dtype = int64`，范围 `[0, 14541)`）。
  3. **L91-95**：`torch.where(pending & head, candidates, ...)` 与 `self._contains(keys)` 在它之后执行——证明 `torch.randint` 只负责填满 `candidates`，不做过滤。

### 1.3 PyTorch 范围分支锁定 `uint32_t / unroll = 4`
- **跳转源码**：
  - [DistributionTemplates.h L317-345](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L317)（`random_from_to_kernel`）
  - [DistributionTemplates.h L116](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L116)（`distribution_nullary_kernel`）
- **逐条说明**：
  1. `L318` 判断 `if (range >= 1ULL << 28)`：因为 FB15k-237 实体数 `14,541 < 268,435,456`（方向选择 `2` 更小），排除 64-bit 分支，**唯一进入 `else` 分支**（`L334-344`）。
  2. `else` 分支绑定 `accscalar_t = uint32_t`、`dist_func_return_t = uint4`，以及 `curand4(state)`（一次生成 4 个 32 位随机数）。
  3. `L116` 计算展开因子：`unroll_factor = sizeof(uint4) / sizeof(uint32_t) = 16 / 4 = 4`。

### 1.4 `calc_execution_policy` 算出 `grid = 20` 与 `grid = 276`
- **跳转源码**：[DistributionTemplates.h L34, L50-61](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L50)
- **逐条代入（RTX 3070：`46 SM`，每 SM 最多 `1,536` 线程）**：
  1. `L52`：`block_size = 256`；`L55`：`blocks_per_sm = 1536 / 256 = 6`；全卡启动上限 = `46 × 6 = 276 Blocks`（`S = 70,656` 线程）。
  2. **对应 L76（`numel = 5,000`）**：`ceil(5000 / 256) = 20`，`grid.x = min(276, 20) = 20`。
  3. **对应 L89（`numel = 750,000`）**：`ceil(750000 / 256) = 2930`，`grid.x = min(276, 2930) = 276`。

### 1.5 内核逐行运转：先看极简样例，再看 RTX 3070 真实走查
- **跳转源码**：
  - [DistributionTemplates.h L66-88](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L66)（`distribution_elementwise_grid_stride_kernel`）
  - [DistributionTemplates.h L149-152](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L149)（写入 lambda）
  - [TransformationHelper.h L42-44](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/core/TransformationHelper.h#L42)（`uniform_int_from_to`）

#### ① 先用极简数字样例讲透机理（`S = 3 线程, unroll = 4, numel = 17`）
![极简具体数字样例图](figs/kernel_confidence/01_toy_example_1_4_7.png)
- 设总线程 `S = 3`（`idx = 0, 1, 2`），`unroll = 4`，单轮跨步 `4S = 12`，公式 `li = idx + (4k + ii) × 3`：
  - 看 **线程 `idx = 1`**：
    - `k = 0`（`linear_index = 1`）：`ii = 0..3` 依次写入格子 **`li = 1, 4, 7, 10`**；
    - `k = 1`（`linear_index = 1 + 12 = 13`）：`ii = 0, 1` 写入 **`li = 13, 16`**；`ii = 2, 3` 算出 `19, 22 >= 17`，被 `if (li < 17)` 拦截跳过。
  - **单格值流转示例（`idx = 1, k = 0, ii = 1`）**：位置 `li = 4`；`curand4` 产出第 2 个随机数（如 `100,001`）→ `TransformationHelper.h L43` 计算 `(100,001 % 14,541) + 0 = 12,755` → 写入 `out_data[8 × 4] = 12,755`。**`li` 是不重复的格子下标，`12,755` 才是允许重复的实体 ID。**

#### ② 放大到真实 RTX 3070 规模（`S = 70,656, unroll = 4, numel = 750,000`）
![真实 RTX 3070 源码逐行数值走查图](figs/kernel_confidence/02_rtx3070_concrete_thread_trace.png)
- **样例 A — 线程 `idx = 1`**（位于前 43,440 线程）：
  - `k = 0`：`li = 1, 70,657, 141,313, 211,969`（写 4 次）；
  - `k = 1`：`li = 282,625, 353,281, 423,937, 494,593`（写 4 次；其中 `li = 423,937` 即 `candidates[2826, 37]`）；
  - `k = 2`：`li = 565,249, 635,905, 706,561`（写 3 次），`ii = 3` 算出 `777,217 >= 750,000` 跳过 → **共写 11 次**。
- **样例 B — 线程 `idx = 50,000`**（位于后 27,216 线程）：
  - `k = 0` 写 4 次、`k = 1` 写 4 次、`k = 2` 写 `615,248, 685,904`（2 次），`ii = 2, 3` 算出 `756,560, 827,216 >= 750,000` 跳过 → **共写 10 次**。
- **全卡工作量闭环**：`43,440 × 11 + 27,216 × 10 = 477,840 + 272,160 = 750,000`。

---

## 第二部分（第 2 层）：RTX 3070 动态 CUPTI 硬件抓包对账（约 2 分钟）

### 2.1 为什么只看源码不够
- 回应导师的 C 语言 `main()` 比喻：静态源码只能说明“库里有这个函数、理论上会走到它”；只有从 GPU 驱动层（NVIDIA CUPTI / `torch.profiler`）把实际发射执行的 kernel 符号名和启动参数抓出来，才能 100% 证明硬件确实执行了这段代码。

### 2.2 抓包命令与 RTX 3070 实机原始输出
在 RTX 3070 上直接调用项目原始 `PolicySampler.generate`（M10，5000×150），`torch.profiler` 抓出的实际内核启动记录如下：
```text
grid: [20, 1, 1]  block: [256, 1, 1] | void at::native::(anonymous namespace)::distribution_elementwise_grid_stride_kernel<unsigned int, 4, at::native::templat...
grid: [276, 1, 1] block: [256, 1, 1] | void at::native::(anonymous namespace)::distribution_elementwise_grid_stride_kernel<unsigned int, 4, at::native::templat...
grid: [276, 1, 1] block: [256, 1, 1] | void at::native::(anonymous namespace)::distribution_elementwise_grid_stride_kernel<unsigned int, 4, at::native::templat...
```

### 2.3 第 1 层静态推导 vs 第 2 层硬件实测逐项对账
![第1层静态源码推导 vs 第2层 RTX 3070 CUPTI 抓包逐项对账卡](figs/kernel_confidence/03_static_vs_cupti_scorecard.png)

1. **内核函数名吻合**：驱动返回的内核符号全名就是 `distribution_elementwise_grid_stride_kernel`，且模板内部嵌着 `random_from_to_kernel` 与 `curandStatePhilox4_32_10`。
2. **模板参数 `<unsigned int, 4>` 吻合**：`unsigned int`（`uint32_t`）与 `4`（`unroll_factor`）直接印证了 `14,541 < 2^28` 的 32-bit 展开路径。
3. **三次发射的 `[grid, block]` 与源码行号一一对应**：
   - **Launch #1（`grid=[20, 1, 1], block=[256, 1, 1]`）** ↔ `mechanism_sampling.py L76`（5,000 条正例选头/尾方向，`ceil(5000/256) = 20`）；
   - **Launch #2（`grid=[276, 1, 1], block=[256, 1, 1]`）** ↔ `mechanism_sampling.py L89`（第 0 轮全量生成 75 万个候选 ID，`min(46×6, 2930) = 276`）；
   - **Launch #3（`grid=[276, 1, 1], block=[256, 1, 1]`）** ↔ `mechanism_sampling.py L89`（第 0 轮存在少量 `unchanged` 原样本碰撞或真三元组冲突，触发第 1 轮全量重采样）。

---

## 第三部分：汇报节奏建议（约 5 分钟）

1. **0:00–0:40（第 1 层前半）**：点开 `confirmation_jobs.py` → `runtime.py` → `mechanism_sampling.py`（L76、L89），交代“为什么只看这两处 `torch.randint`”。
2. **0:40–2:00（第 1 层内核机制 + 图 1）**：切到 `DistributionTemplates.h`（L318、L116、L52–58、L66–88），先用 **图 1（`S=3, unroll=4, numel=17`，线程 1 写 `1, 4, 7, 10, 13, 16`）** 让老师秒懂 `li = idx + (4k+ii)×S` 和“位置 vs 实体 ID”的分离。
3. **2:00–3:00（第 1 层真实规模 + 图 2）**：切到 **图 2**，代入真实 `S = 70,656` 讲清 `idx=1`（写 11 次）和 `idx=50,000`（写 10 次）的精确边界。
4. **3:00–5:00（第 2 层实证对账 + 图 3）**：展示 **图 3** 与 RTX 3070 抓包 3 行输出，完成 `<unsigned int, 4>`、`[20, 1, 1]`、`[276, 1, 1]` 5 项对账收尾。

---

## 第四部分：配套图片保存路径

- **图 1（极简数字样例 `1, 4, 7` 图）**：[01_toy_example_1_4_7.png](file:///home/mahe/muKG_LB/figs/kernel_confidence/01_toy_example_1_4_7.png)
- **图 2（RTX 3070 真实线程数值走查图）**：[02_rtx3070_concrete_thread_trace.png](file:///home/mahe/muKG_LB/figs/kernel_confidence/02_rtx3070_concrete_thread_trace.png)
- **图 3（静态推导 vs CUPTI 抓包逐项对账卡）**：[03_static_vs_cupti_scorecard.png](file:///home/mahe/muKG_LB/figs/kernel_confidence/03_static_vs_cupti_scorecard.png)

---

## 第五部分：源码与实跑结果截图套图（PPT 直接可用）

| 序号 | 对应汇报部分 | 截图内容说明 | 文件链接 |
|---|---|---|---|
| 1 | 第 1 层 1.1 | 项目入口调用链（`confirmation_jobs.py` → `runtime.py`） | [01_part1_project_entry_chain.png](file:///home/mahe/muKG_LB/figs/kernel_confidence_screenshots/01_part1_project_entry_chain.png) |
| 2 | 第 1 层 1.2 | `PolicySampler.generate` 两处 `torch.randint` 与职责边界 | [02_part1_mechanism_sampling_randint.png](file:///home/mahe/muKG_LB/figs/kernel_confidence_screenshots/02_part1_mechanism_sampling_randint.png) |
| 3 | 第 1 层 1.3–1.4 | PyTorch 32-bit 4-路分发、`calc_execution_policy` 与 Kernel 发射 | [03_part1_pytorch_dispatch_and_policy.png](file:///home/mahe/muKG_LB/figs/kernel_confidence_screenshots/03_part1_pytorch_dispatch_and_policy.png) |
| 4 | 第 1 层 1.5 | `distribution_elementwise_grid_stride_kernel` 与取模映射源码 | [04_part1_grid_stride_kernel_and_mod.png](file:///home/mahe/muKG_LB/figs/kernel_confidence_screenshots/04_part1_grid_stride_kernel_and_mod.png) |
| 5 | 第 2 层 2.1 | 实验室 RTX 3070 实机 CUPTI 抓包命令与 3 行原始输出 | [05_part2_rtx3070_cupti_terminal.png](file:///home/mahe/muKG_LB/figs/kernel_confidence_screenshots/05_part2_rtx3070_cupti_terminal.png) |
| 6 | 第 2 层 2.2 | 本机完整内核符号与 CPU → CUDA Runtime → GPU 关联链实测输出 | [06_part2_local_full_trace_correlation.png](file:///home/mahe/muKG_LB/figs/kernel_confidence_screenshots/06_part2_local_full_trace_correlation.png) |
