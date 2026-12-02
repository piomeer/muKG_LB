# `torch.randint` CUDA 源码跳转与 PPT 印证速查文档

> **说明**：本文档基于当前环境只读检索生成，未修改任何 PyTorch 源码与项目源码。所有跳转链接均可直接点击定位到对应文件行号（按 F9 即可打断点/标记）。

---

## 0. 硬件与软件环境佐证

### 本机实测环境（WSL2 / `python -c "torch.cuda.get_device_properties(0)"`）
- **PyTorch 版本**：`2.11.0+cu130`
- **CUDA 运行时版本**：`13.0`
- **本机 GPU**：`NVIDIA GeForce RTX 4060 Laptop GPU`
- **本机 SM 数量 (`multi_processor_count`)**：`24`
- **每 SM 最大线程数 (`max_threads_per_multi_processor`)**：`1536`
- **显存总量**：`8187 MB`

> **与论文/PPT 实验环境对照**：本项目正式实验（`confirmation-v1` / `formal-abc-v2`，见 `output/results/confirmation_v1/run-01/freeze.json`）运行在 **NVIDIA GeForce RTX 3070**（`PyTorch 2.7.1+cu118`、`CUDA 11.8`）上，其硬件规格为 **`46` 个 SM、每 SM 最多 `1,536` 线程**，因此 `calc_execution_policy` 算出的启动上限为 `46 × (1536 / 256) = 276 Blocks`，即 `276 × 256 = 70,656` 个线程（`S = 70,656`）。本机 RTX 4060 Laptop GPU（24 SM）与 RTX 3070（46 SM）共享相同的 `block_size = 256`、`blocks_per_sm = 1536 / 256 = 6` 与 `unroll_factor = 4` 逻辑。

---

## 1. 常量定义：`block_size_bound`、`grid_size_bound` 与 `max_generator_offsets_per_curand_call`

1. **一键跳转打红点链接**：
   [L34-38 - CUDA 分布内核启动边界与 Philox 偏移常量](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L34)

2. **原始关键代码**：
```cpp
const uint32_t block_size_bound = 256;
const uint32_t grid_size_bound = 4;
// At the time of writing, there is no curand_* call that increments the offset by more than 4.
// See: https://docs.nvidia.com/cuda/archive/11.8.0/curand/group__DEVICE.html
const uint32_t max_generator_offsets_per_curand_call = 4;
```

3. **代码是什么意思（通俗白话）**：
   这里写死了三个基础参数：每个线程块（Block）固定 256 个线程；给编译器提示每个 SM 至少尽量能驻留 4 个 Block（用于寄存器分配优化）；每次调用 `curand4` 最多推进 4 个 Philox 计数器偏移量。

4. **能印证我 PPT 的哪部分内容**：
   - 印证 **公式页** 与 **P1（初期状態）**：`block_size_bound = 256` 直接证明了每个 Block 的线程数固定为 `256`。
   - 印证 **P3（ループ k=0）**：`max_generator_offsets_per_curand_call = 4` 对应 `curand4` 一次推进 4 个随机数的设计。

5. **一致性核查（防踩坑）**：
   - `256` 完全一致。
   - **防踩坑提示**：这里的 `grid_size_bound = 4` **不是**最终启动的 `blocks_per_sm`！它只是传给 `C10_LAUNCH_BOUNDS_2(256, 4)` 的编译期提示下界；实际运行时每个 SM 启动多少个 Block，是由下面第 2 条的 `maxThreadsPerMultiProcessor / 256`（即 `1536 / 256 = 6`）决定的。如果导师问起 `grid_size_bound = 4` 和 `6 blocks/SM` 的关系，直接说明前者是编译期寄存器优化提示下界，后者才是运行时实际 Grid 大小计算。

---

## 2. 执行策略计算：`calc_execution_policy` 计算 `grid` 与 `block`

1. **一键跳转打红点链接**：
   [L50-61 - calc_execution_policy 执行策略与 Grid 上限计算](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L50)

2. **原始关键代码**：
```cpp
std::tuple<uint64_t, dim3, dim3> calc_execution_policy(const int64_t total_elements, const uint32_t unroll_factor) {
  const uint64_t numel = static_cast<uint64_t>(total_elements);
  const uint32_t block_size = block_size_bound;
  dim3 dim_block(block_size);
  dim3 grid((numel + block_size - 1) / block_size);
  uint32_t blocks_per_sm = at::cuda::getCurrentDeviceProperties()->maxThreadsPerMultiProcessor / block_size;
  grid.x = std::min(
      static_cast<uint32_t>(at::cuda::getCurrentDeviceProperties()->multiProcessorCount) * blocks_per_sm,
      grid.x);
  //number of times random will be generated per thread, to offset philox counter in thc random state
  uint64_t counter_offset = ((numel - 1) / (block_size * grid.x * unroll_factor) + 1) * max_generator_offsets_per_curand_call;
}
```

3. **代码是什么意思（通俗白话）**：
   先按每块 256 线程算出覆盖 75 万个元素所需的最小块数（2,930 块），再用当前 GPU 的“SM 数量 × 每 SM 最大线程数 / 256”算出全卡理论满载块数上限，两者取最小值作为最终启动的 `grid.x`。最后算出每个线程大约要跑几轮外层循环，用来提前推进 Philox 的 `counter_offset`。

4. **能印证我 PPT 的哪部分内容**：
   - 印证 **P1（初期状態）**：在 RTX 3070 上，`multiProcessorCount = 46`、`maxThreadsPerMultiProcessor = 1536`，算出 `blocks_per_sm = 1536 / 256 = 6`，`grid.x = min(46 × 6, 2930) = 276` Blocks，总启动线程数 `S = 276 × 256 = 70,656`。
   - 同时印证 **P1 备注（仅启动上限，不保证全卡同时常驻）**：`calc_execution_policy` 只是用硬件属性 `multiProcessorCount * blocks_per_sm` 限制启动的 Grid 规模，实际硬件调度是否全部常驻取决于 SM 资源占用。

5. **一致性核查（防踩坑）**：
   - 数值推导（`46`、`1536`、`276`、`256`、`70,656`）与 PPT 100% 一致。
   - **细节提示**：本机 PyTorch 2.11 的该头文件 L60–61 末尾未写出 `return` 语句（属于该版本头文件片段细节），汇报时聚焦 L52–58 的 `grid.x` 与 `block_size` 计算逻辑即可。

---

## 3. 范围判定与 32-bit / `unroll=4` 路径选择：`random_from_to_kernel`

1. **一键跳转打红点链接**：
   [L317-345 - random_from_to_kernel 32-bit 路径选择与整数映射](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L317)

2. **原始关键代码**：
```cpp
  AT_DISPATCH_V2(iter.dtype(), "random_from_to_kernel_cuda", AT_WRAP([&] {
    if (range >= 1ULL << 28) // allow approx 5% skew in uniform int generation using %
    {
      // define lambda to mod with range and add base
      auto random_func = [range, base] __device__ (uint64_t rand) {
        return transformation::uniform_int_from_to<scalar_t>(rand, range, base);
      };
      distribution_nullary_kernel<scalar_t, uint64_t, ulonglong2>(iter,
        gen,
        [] __device__ (curandStatePhilox4_32_10_t* state) -> ulonglong2 {
          ulonglong2 ret;
          uint4 rand_val = curand4(state);
          ret.x = (static_cast<uint64_t>(rand_val.x) << 32) | rand_val.y;
          ret.y = (static_cast<uint64_t>(rand_val.z) << 32) | rand_val.w;
          return ret;
        },
        random_func);
    } else {
      auto random_func = [range, base] __device__ (uint32_t rand) {
        return transformation::uniform_int_from_to<scalar_t>(rand, range, base);
      };
      distribution_nullary_kernel<scalar_t, uint32_t, uint4>(iter,
        gen,
        [] __device__ (curandStatePhilox4_32_10_t* state) -> uint4 {
          return curand4(state);
        },
        random_func);
    }
   }), AT_EXPAND(AT_ALL_TYPES), kBool, kHalf, kBFloat16, AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES));
```

3. **代码是什么意思（通俗白话）**：
   PyTorch 先检查整数范围 `range` 有多大：只要 `range < 2^28`（约 2.68 亿），就认为用 32 位无符号随机数做取模的偏差可以忽略，于是走 `else` 分支——每次调用 `curand4(state)` 直接拿到 4 个 32 位整数（`uint4`），再用 `uniform_int_from_to` 映射到 `[base, base + range)` 写入 `int64_t` 张量。

4. **能印证我 PPT 的哪部分内容**：
   - 印证 **导入页** 与 **P3（ループ k=0）**：FB15k-237 的实体总数 `range = 14,541` 远小于阈值，因此走 32-bit 路径（`accscalar_t = uint32_t`、`dist_func_return_t = uint4`），配合 `distribution_nullary_kernel` L116 的 `sizeof(uint4) / sizeof(uint32_t) = 4`，得到 `unroll_factor = 4`，并直接调用 `curand4(state)` 一次产出 4 个随机数。

5. **一致性核查（防踩坑）**：
   - **细节差异（务必注意）**：在标准 PyTorch 构建（`#else` 分支，L318）中，判断阈值是 `range >= 1ULL << 28`（$2^{28} = 268{,}435{,}456$，注释说明允许约 5% 的取模偏斜），而不是 $2^{32}$（$2^{32}$ 只在 `#ifdef FBCODE_CAFFE2` 分支 L288 出现）。如果导师问起“为什么 14,541 走 32-bit 路径”，准确回答“因为 $14{,}541 < 2^{28}$（标准 PyTorch 阈值），进入 `else` 分支使用 `uint32_t` + `uint4`，从而 `unroll_factor = 4`”。

---

## 4. 内核调度与启动：`distribution_nullary_kernel`

1. **一键跳转打红点链接**：
   [L112-154 - distribution_nullary_kernel 计算 unroll 并启动 CUDA 内核](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L112)

2. **原始关键代码**：
```cpp
  const int unroll_factor = sizeof(dist_func_return_t) / sizeof(accscalar_t);
  TORCH_CHECK(unroll_factor >= 1, "unroll_factor must be >= 1.");
  int64_t numel = iter.numel();
  if (numel == 0) {
    return;
  }

  auto [counter_offset, grid, block] = calc_execution_policy(numel, unroll_factor);
  ...
  if (iter.is_trivial_1d()) {
    auto strides = iter.get_inner_strides();
    int stride0 = strides[0];
    distribution_elementwise_grid_stride_kernel<accscalar_t, unroll_factor><<<grid, block, 0, stream>>>(
      numel,
      rng_engine_inputs,
      dist_func,
      [=]__device__(int idx, accscalar_t rand) {
        scalar_t* out = (scalar_t*)&out_data[stride0 * idx];
        *out = transform_func(rand);
      }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
```

3. **代码是什么意思（通俗白话）**：
   这里根据返回类型和标量类型的字节数比自动算出展开因子 `unroll_factor = 16 / 4 = 4`，调用 `calc_execution_policy` 拿到 `grid` 和 `block`，然后通过 `<<<grid, block, 0, stream>>>` 真正把 Grid-Stride 内核发射到 GPU 上；对于连续的 1D/2D 展平张量（`is_trivial_1d()`），直接按线性偏移 `stride0 * idx` 写入显存。

4. **能印证我 PPT 的哪部分内容**：
   - 印证 **导入页** 与 **公式页**：`numel = 750,000` 是一维线性展开处理的，每次写入直接把 `transform_func(rand)` 存进 `out_data[stride0 * li]`（2D 坐标 `(b, j)` 只是逻辑映射 `b = li // 150, j = li % 150`）。

5. **一致性核查（防踩坑）**：
   - 完全一致。注意 lambda 参数名虽然也叫 `int idx`（L149），但内核传给它的是逻辑位置 `li`（L83）。

---

## 5. Grid-Stride 循环与 `li` 展开：`distribution_elementwise_grid_stride_kernel`

1. **一键跳转打红点链接**：
   [L66-88 - distribution_elementwise_grid_stride_kernel 核心循环与边界保护](file:///home/mahe/miniconda3/lib/python3.13/site-packages/torch/include/ATen/native/cuda/DistributionTemplates.h#L66)

2. **原始关键代码**：
```cpp
__global__ void distribution_elementwise_grid_stride_kernel(int64_t numel,
                                                            PhiloxCudaState philox_args,
                                                            const dist_t dist_func,
                                                            const transform_t transform_func) {
  auto [seed, offset] = at::cuda::philox::unpack(philox_args);
  int64_t idx = ((int64_t) blockIdx.x) * blockDim.x + threadIdx.x;
  curandStatePhilox4_32_10_t state;
  curand_init(seed, idx, offset, &state);

  int64_t rounded_size = ((numel - 1)/(blockDim.x * gridDim.x * unroll_factor)+1) *
      blockDim.x * gridDim.x * unroll_factor;
  for(int64_t linear_index = idx; linear_index < rounded_size; linear_index += blockDim.x * gridDim.x * unroll_factor) {
    auto rand = dist_func(&state);
    #pragma unroll
    for (int ii = 0; ii < unroll_factor; ii++) {
      int64_t li = linear_index + blockDim.x * gridDim.x * ii;
      if (li < numel) {
        transform_func(li, static_cast<accscalar_t>((&rand.x)[ii]));
      }
    }
    __syncthreads();
  }
}
```

3. **代码是什么意思（通俗白话）**：
   每个线程先算出自己的全局编号 `idx`，用它初始化私有的 Philox 随机数状态。外层循环每次跨过 `4 × S`（`282,624`）个位置，先调一次 `dist_func(&state)` 一次性生成 4 个随机数；内层 `#pragma unroll` 展开 4 次，依次把第 `ii` 个随机数写到 `li = linear_index + S * ii`，只有 `li < numel` 时才真正写入，越界部分直接跳过。

4. **能印证我 PPT 的哪部分内容**：
   - 印证 **公式页**：`idx = blockIdx.x * blockDim.x + threadIdx.x`、`li = linear_index + blockDim.x * gridDim.x * ii` 等价于 `li = idx + (4k + ii) × S`。
   - 印证 **P2（担当位置）** 与 **P3（ループ k=0）**：`k = 0` 时 `linear_index = idx`，4 个展开位置为 `idx + 0S`、`idx + 1S`、`idx + 2S`、`idx + 3S`；不同 `(idx, k, ii)` 映射到的 `li` 唯一不重复，而 `(&rand.x)[ii]` 各自独立映射，因此实体 ID 允许重复。
   - 印证 **P4（ループ k=1）**：外层步长 `+= blockDim.x * gridDim.x * unroll_factor` 正是 `+4S`（`+282,624`），而不是 `+S`。
   - 印证 **P5（最終ループ k=2）**：`rounded_size = 3 × 282,624 = 847,872`，`k = 2` 时 `if (li < numel)`（`li < 750,000`）放行前 `43,440` 个线程写第 11 个元素（`li = idx + 10S < 750,000`），拦截其余 `27,216` 个线程，总写入恰好 `43,440 × 11 + 27,216 × 10 = 750,000`。

5. **一致性核查（防踩坑）**：
   - **变量名差异**：源码里外层循环变量叫 `linear_index`（不是 `k`），PPT 里的 `k = 0, 1, 2` 是为了汇报方便把 `linear_index = idx + 4kS` 写成循环轮次编号。
   - **`curand4` 变体**：Philox 状态类型是 `curandStatePhilox4_32_10_t`（L72），通过 `dist_func(&state)` 实际调用的是 `curand4(state)`（L341），一次返回 4 个 32-bit 整数。

---

## 6. 职责边界印证：`mechanism_sampling.py` 中的调用与后续过滤

1. **一键跳转打红点链接**：
   [L88-103 - PolicySampler.generate 采样与碰撞检测分离](file:///home/mahe/muKG_LB/src/py/experiments/formal_v1/mechanism_sampling.py#L88)

2. **原始关键代码**：
```python
        for round_index in range(self.max_rounds):
            candidates = torch.randint(self.n, out.shape[:2], device=self.device,
                                       generator=self.candidate_generator)
            out[:,:,0] = torch.where(pending & head, candidates, out[:,:,0])
            out[:,:,2] = torch.where(pending & ~head, candidates, out[:,:,2])
            keys = (out[:,:,0]*self.r+out[:,:,1])*self.n+out[:,:,2]
            collision = self._contains(keys)
            unchanged = (out == pos[:,None,:]).all(-1)
            duplicates = self._duplicates(keys, pending) if self.unique else torch.zeros_like(pending)
            ...
            pending = collision | unchanged | duplicates
            if not pending.any().item():
```

3. **代码是什么意思（通俗白话）**：
   `torch.randint` 在循环里每次无脑全量生成一张 `[B, 150]` 的随机实体 ID 表 `candidates`，完全不管哪些位置已经合格；真正决定只覆盖哪些位置（`torch.where(pending & head, ...)`）、编码三元组并查表剔除真三元组碰撞（`_contains`），全部是在它返回之后由 `PolicySampler.generate` 完成的。

4. **能印证我 PPT 的哪部分内容**：
   - 印证 **导入页** 与 **P6（完了・責務境界）**：`torch.randint(14541, (5000, 150), device='cuda', ...)` 只负责产出 `candidates [5000, 150]`（`int64`、`[0, 14541)`），不做 `pending` 掩码判断，也不做真三元组过滤。

5. **一致性核查（防踩坑）**：
   - 100% 一致。在 `M10`（`self.unique == False`）下，`duplicates` 恒为全 `False`，后续只做 `collision | unchanged` 过滤，每轮全量生成 `[B, K]` 再用 `torch.where` 局部覆盖。
