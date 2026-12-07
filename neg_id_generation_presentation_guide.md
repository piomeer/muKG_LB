# M10 负例实体 ID 生成源码讲解与实证留存文档

> **文档用途**：面向导师汇报 **M10（GPU 负例采样）中负例实体 ID 生成部分** 的最终留存材料，包含「完整源码流转路径 + `li` 公式数值走查 + 静态/动态/可控性三层闭环实证 + 1 分钟口播稿与 Q&A + 高清图解」。
> **只读声明**：本文档及配套图片均在严格只读检查下生成，未修改任何 PyTorch 或项目源代码。

---

## 1. 核心结论与关键区分（汇报第一句话）

**负例实体 ID 的生成发生在 GPU 的 `distribution_elementwise_grid_stride_kernel` 中：每个线程调用一次 `curand4` 一次生成 4 个随机数，分别映射为 `[0, 14541)` 内的实体 ID，再写进 `candidates` 张量对应的显存格子中；Python 侧只负责发起调用，并用结果通过 `torch.where` 替换不合格的头或尾。**

汇报时务必先点明下面这个**关键区分**，避免被导师抓住语病：
- **位置下标 `li = idx + (4k + ii) × S`**：算的是**“写进 `candidates` 一维展平显存的第几个格子”**（对应二维坐标 `b = li // 150, j = li % 150`）。所有线程、所有轮次的 `li` 绝不重复，因此无写竞争。
- **负例实体 ID `(val % 14541) + 0`**：算的是**“写进该格子的实体编号”**，由每个位置独立的 32 位随机数 `(&rand.x)[ii]` 取模映射得到，因此不同格子允许抽到相同的实体 ID（有放回）。
- **职责边界**：`torch.randint` 只负责产出一整张 `[5000, 150]` 的 `int64` 矩阵 `candidates`；`pending` 掩码保留、`torch.where` 局部覆盖以及真三元组碰撞检测（`_contains`），全部发生在它返回之后。

---

## 2. 负例 ID 生成全链路（4 步拆解）

![M10 负例实体 ID 生成全链路与职责边界](figs/neg_id_generation/01_call_chain_and_dataflow.png)

| 步骤 | 源码跳转（点击可按 F9 打断点） | 关键代码 / 参数 | 发生了什么 |
|---|---|---|---|
| **① 发起调用** | [confirmation_jobs.py L24-27](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/confirmation_jobs.py#L24)<br>[runtime.py L48](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/runtime.py#L48)<br>[mechanism_sampling.py L89-90](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/mechanism_sampling.py#L89) | `torch.randint(14541, (5000, 150), device='cuda', generator=self.candidate_generator)` | 构造 M10-GPU `PolicySampler`，每个 step 由 `generate()` 请求一张 `[5000, 150]` 的 `int64` 表（750,000 个槽位，范围 `[0, 14541)`）。 |
| **② 路由选择** | [DistributionTemplates.h L317-345](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L317)<br>[DistributionTemplates.h L116](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L116) | `if (range >= 1ULL << 28)` 走 `else`；<br>`unroll_factor = sizeof(uint4) / sizeof(uint32_t) = 4` | 因 `14,541 < 2^28`（268,435,456），唯一进入 32-bit 分支：绑定 `uint32_t`、`uint4` 和 `curand4(state)`，自动算出展开因子 `unroll_factor = 4`。 |
| **③ 内核执行** | [DistributionTemplates.h L50-61](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L50)<br>[DistributionTemplates.h L66-88](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L66) | `block = 256`、`grid = min(46×6, 2930) = 276`；<br>`S = 70,656`；`rand = curand4(&state)` | 每个线程按 `idx` 初始化 `curandStatePhilox4_32_10_t`；外层每轮跨步 `+4S`（`+282,624`）生成 4 个随机数，内层 `ii=0..3` 计算 `li` 并做 `if (li < 750000)` 保护。 |
| **④ 映射落地** | [TransformationHelper.h L42-44](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/core/TransformationHelper.h#L42)<br>[DistributionTemplates.h L149-152](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L149)<br>[mechanism_sampling.py L91-95](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/mechanism_sampling.py#L91) | `(val % 14541) + 0`；<br>`out_data[8 * li] = id`；<br>`torch.where(pending & head, ...)` | 将 32 位随机数取模映射到 `[0, 14541)` 写入 `out_data[8 * li]`；返回 Python 后由 `torch.where` 只覆盖 `pending=True` 的槽位，再经 `_contains` 剔除碰撞。 |

---

## 3. 公式 `li = idx + (4k + ii) × S` 在源码中的流转与数值走查

![Grid-Stride 公式的显存空间映射图](figs/neg_id_generation/02_grid_stride_li_mapping.png)

### 3.1 源码拼接关系（RTX 3070：`B = 5000, K = 150, numel = 750,000`）
1. **`4` 与 `S` 的来源**：`unroll_factor = 4` 来自 `sizeof(uint4) / sizeof(uint32_t)`（[L116](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L116)）；RTX 3070 共 `46` 个 SM、每 SM 最多 `1,536` 线程，在 `block = 256` 下 `blocks_per_sm = 6`，故 `grid.x = min(46 × 6, ceil(750000 / 256)) = 276`，总启动线程 `S = 276 × 256 = 70,656`（[L52–L58](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L52)）。
2. **两层循环拼接**：
   - 线程全局编号 `idx = blockIdx.x * blockDim.x + threadIdx.x`（`0..70,655`，[L71](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L71)）。
   - 外层循环（对应第 $k = 0, 1, 2$ 轮）：`linear_index = idx + 4k × S`，每轮步进 `+4S = +282,624`，上限 `rounded_size = 3 × 282,624 = 847,872`（[L75–L77](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L75)）。
   - 内层 `#pragma unroll`（`ii = 0..3`）：`li = linear_index + S × ii = idx + (4k + ii) × S`（[L80–L81](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L80)）。
3. **具体数值走查（例：`idx = 10, k = 1, ii = 2`）**：
   - `linear_index = 10 + 4 × 1 × 70,656 = 282,634`；
   - `li = 282,634 + 2 × 70,656 = 423,946 < 750,000`；
   - 取出该轮 `curand4` 的第 3 个元素 `rand.z`（`(&rand.x)[2]`），经 `(rand.z % 14541) + 0` 转为实体 ID 写入 `out_data[8 × 423,946]`；
   - 返回 Python 后，`423,946 // 150 = 2826`，`423,946 % 150 = 46`，正好对应 `candidates[2826, 46]`。
4. **总写入量核对**：
   - `k = 2, ii = 2` 起始位置为 `10 × 70,656 = 706,560`，距 `750,000` 还差 `43,440` 个元素；
   - 因此前 `43,440` 个线程（`idx = 0..43,439`）共写 `4 + 4 + 3 = 11` 个元素（合计 `477,840`），其余 `27,216` 个线程（`idx = 43,440..70,655`）共写 `4 + 4 + 2 = 10` 个元素（合计 `272,160`），总计恰好 `750,000` 个元素，无一遗漏、无一越界。

---

## 4. 三层闭环实证（如何向老师证明“真的跑了这段代码”）

![源码关键段与运行时抓包及种子可控性实证对照卡](figs/neg_id_generation/03_code_and_runtime_proof.png)

### 4.1 第一层：静态调用链（现场编辑器 4 站跳转演示）
1. [confirmation_jobs.py L24-27, L53-55](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/confirmation_jobs.py#L24)：`build()` 将 `'M10-GPU'` 拆分为 `policy='M10'`、`device='cuda'` 构造 `PolicySampler`，`update_epoch()` 传入 `runtime.step()`；
2. [runtime.py L48, L55-56](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/runtime.py#L48)：训练步调用 `negative = sampler.generate(batch)` 并送入 `TransE` 计算 `adversarial_loss`；
3. [mechanism_sampling.py L76, L89-95](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/mechanism_sampling.py#L89)：`L76` 给正例选方向，`L89` 调用 `torch.randint` 生成候选矩阵，随后 `L91–95` 做 `torch.where` 与 `_contains` 过滤；
4. [DistributionTemplates.h L66-88](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L66) 与 [TransformationHelper.h L42-44](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/core/TransformationHelper.h#L42)：`14,541 < 2^28` 唯一路由到 `distribution_elementwise_grid_stride_kernel<unsigned int, 4, ...>` 并执行 `(val % 14541) + 0`。

### 4.2 第二层：RTX 3070 动态 CUPTI 内核抓包（3 行铁证）
在 RTX 3070 实验机上对项目 `PolicySampler.generate`（M10，5000×150）运行 `torch.profiler` 抓到的 GPU 驱动实际发射内核记录如下：
```text
grid: [20, 1, 1]  block: [256, 1, 1] | void at::native::(anonymous namespace)::distribution_elementwise_grid_stride_kernel<unsigned int, 4, ...>
grid: [276, 1, 1] block: [256, 1, 1] | void at::native::(anonymous namespace)::distribution_elementwise_grid_stride_kernel<unsigned int, 4, ...>
grid: [276, 1, 1] block: [256, 1, 1] | void at::native::(anonymous namespace)::distribution_elementwise_grid_stride_kernel<unsigned int, 4, ...>
```
- **第 1 行 (`grid=[20, 1, 1]`)**：对应 `L76` 给 5,000 条正例选头/尾方向（`ceil(5000 / 256) = 20 < 276`）。
- **第 2 行 (`grid=[276, 1, 1]`)**：对应 `L89` 第 0 轮生成 `[5000, 150]` 候选矩阵（`min(46 × 6, 2930) = 276`，`276 × 256 = 70,656`）。
- **第 3 行 (`grid=[276, 1, 1]`)**：对应 `L89` 第 1 轮全量重采样（因为第 0 轮总存在约 50 条恰好等于原正样本的 `unchanged` 槽位以及若干训练集真三元组碰撞）。

> 注：在当前 24 SM 的 RTX 4060 Laptop 本机上运行同一抓包命令时，`min(24 × 6, 2930) = 144`，因此会打印 `grid: [144, 1, 1]`（见 [CUDA_RUNTIME_PROOF.md](file:///home/mahe/muKG_LB/CUDA_RUNTIME_PROOF.md#L15-L17)），两张卡执行完全相同的源码公式。

### 4.3 第三层：实测 Seed 可控性与 FB15k-237 真实批次重采样轨迹
在 FB15k-237 训练集前 5,000 条正例（`E = 14,541, R = 237, K = 150`）上实测 `PolicySampler(..., 'M10', observe=True).generate(batch)`：
- **输出张量**：`shape = [5000, 150, 3]`、`dtype = torch.int64`、实体 ID 范围 `[0, 14540]`；
- **Seed 可控性**：同种子 `seed=501` 两次运行 `torch.equal == True`（100% 确定性复现）；换用 `seed=502` 后 `torch.equal == False`（证明负例 ID 确实由 `self.candidate_generator` 驱动该路径生成）；
- **`seed=501` 实测重采样轨迹**（共 8 轮，`proposals_drawn = 6,000,000`）：
  - Round 0：`pending = 750,000` → `original_rejections = 52`，`known_rejections = 8,100`（共 8,152 槽位需重采样）
  - Round 1：`pending = 8,152` → `original_rejections = 0`，`known_rejections = 1,012`
  - Round 2..7：`pending` 依次收敛为 `1,012 → 185 → 41 → 9 → 4 → 1 → 0`（第 7 轮清零结束）。

<details>
<summary>点击展开：可现场一键复现 Seed 可控性与重采样轨迹的只读命令</summary>

```bash
python -c "
import json, torch
from src.py.experiments.formal_v1.mechanism_sampling import PolicySampler
from src.py.experiments.formal_v1.data import load

ds = load('src/py/data/FB15K237')
batch = torch.tensor(ds['train'][:5000], dtype=torch.long)
s501_a = PolicySampler(ds['entities'], ds['relations'], 150, ds['train'], 'M10', seed=501, device='cuda', observe=True)
s501_b = PolicySampler(ds['entities'], ds['relations'], 150, ds['train'], 'M10', seed=501, device='cuda', observe=True)
s502   = PolicySampler(ds['entities'], ds['relations'], 150, ds['train'], 'M10', seed=502, device='cuda', observe=True)
out_a, out_b, out_c = s501_a.generate(batch), s501_b.generate(batch), s502.generate(batch)
print('same_seed_equal:', torch.equal(out_a, out_b), 'diff_seed_equal:', torch.equal(out_a, out_c))
print('rounds_501:', json.dumps(s501_a.last_observation['rounds'], indent=2))
"
```

</details>

---

## 5. 可直接念的 1 分钟口播稿 & 高频追问 Q&A

### 1 分钟口播稿
> “老师，M10 负例实体 ID 的生成一共四步。第一步，我们实验里的 `PolicySampler.generate` 在第 89 行调用 `torch.randint`，向 CUDA 申请一张 `[5000, 150]`、范围在 `0` 到 `14540` 的 `int64` 张量。第二步，因为实体数 `14,541` 远小于 $2^{28}$，PyTorch 唯一进入了 32 位随机数分支，每次调用 `curand4` 一次产出 4 个 32 位随机数，`unroll_factor = 4`。第三步，在 RTX 3070 上启动 `276` 个 Block、每块 `256` 线程，共 `S = 70,656` 个线程，每个线程按位置公式 `li = idx + (4k + ii) × S` 认领自己负责的格子，把随机数通过 `(val % 14541) + 0` 映射成实体 ID 写进去；`750,000` 个格子由前 `43,440` 个线程各写 11 个、其余 `27,216` 个线程各写 10 个，写位置绝不冲突但实体 ID 允许重复。第四步，回到 Python 后再由 `torch.where` 只覆盖 `pending=True` 的不合格位置，并做真三元组碰撞检查。
>
> 为了证明这不只是头文件里的死代码，我们在 RTX 3070 上用 `torch.profiler` 直接从 GPU 驱动抓到了这 3 行执行记录：内核名字精确就是 `distribution_elementwise_grid_stride_kernel<unsigned int, 4, ...>`，维度分别是 `[20, 1, 1]`（第 76 行方向选择）和两次 `[276, 1, 1]`（第 89 行首轮采样与碰撞/原样本触发的第 1 轮重采样），同时用相同/不同 `seed` 也验证了输出张量完全受 `candidate_generator` 控制。”

### 导师高频追问 Q&A
| 导师可能的追问 | 一句话精准回答 |
|---|---|
| **“第 3 行怎么又跑了一次 `grid=[276,1,1]`？”** | 因为第 0 轮生成的 75 万个候选中，必然存在少量 **真三元组碰撞（`known_rejections`）或恰好等于原正样本实体（`unchanged`）** 的槽位（如 `seed=501` 实测首轮共 8,152 个），所以触发第 1 轮重采样；且重采样也是全量生成 `[5000, 150]` 再用 `torch.where` 局部覆盖，以此保持固定张量形状、避免动态稀疏索引开销。 |
| **“`li` 算出来的是实体 ID 吗？”** | 不是。`li` 是写入 `candidates` 显存一维展平数组的位置下标（`candidates[li//150, li%150]`）；真正写进该格子的实体 ID 是 `(&rand.x)[ii]` 经 `(val % 14541) + 0` 算出来的。 |
| **“源码里外层循环好像没写 `k`？”** | 源码里外层变量叫 `linear_index`，每轮步进 `+4S`（`blockDim.x * gridDim.x * unroll_factor`）；PPT 里的 `k = 0, 1, 2` 是为了把 `linear_index = idx + 4kS` 写成更直观的轮次编号。 |

---

## 6. 配套图片保存地址汇总

| 图片序号 | 内容说明 | 保存路径（点击可查看） |
|---|---|---|
| **图 1** | 4 步调用链路、显存写入与职责边界总览 | [01_call_chain_and_dataflow.png](file:///home/mahe/muKG_LB/figs/neg_id_generation/01_call_chain_and_dataflow.png) |
| **图 2** | `li = idx + (4k + ii) × S` 显存空间映射与 `43,440 / 27,216` 边界核算 | [02_grid_stride_li_mapping.png](file:///home/mahe/muKG_LB/figs/neg_id_generation/02_grid_stride_li_mapping.png) |
| **图 3** | 关键源码行号 + RTX 3070 CUPTI 抓包 + Seed 可控性与重采样实测对照卡 | [03_code_and_runtime_proof.png](file:///home/mahe/muKG_LB/figs/neg_id_generation/03_code_and_runtime_proof.png) |
